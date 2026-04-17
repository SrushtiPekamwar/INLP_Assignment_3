import torch
import torch.nn as nn
import yaml
import os
import math
import random
import sys
import argparse
import wandb
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from src.task2.model_bilstm import ManualBiLSTM
from src.dataset import get_word_vocabs, WordPlaintextDataset
from src.utils.hf_wandb import init_wandb, log_wandb, finish_wandb, push_to_hub
from src.utils.checkpoints import save_checkpoint, load_checkpoint, load_checkpoint_flexible
from dotenv import load_dotenv

load_dotenv()

class Tee:
    def __init__(self, filename):
        self.file = open(filename, 'w')
        self.stdout = sys.stdout
    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)
    def flush(self):
        self.file.flush()
        self.stdout.flush()

def mask_tokens(inputs, vocab_size, mask_prob=0.15):
    # inputs: (Batch, Seq_Len)
    device = inputs.device
    labels = inputs.clone()
    probability_matrix = torch.full(labels.shape, mask_prob, device=device)
    
    # Don't mask PAD, SOS, EOS
    special_tokens_mask = (inputs == 0) | (inputs == 2) | (inputs == 3)
    probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
    
    masked_indices = torch.bernoulli(probability_matrix).bool()
    labels[~masked_indices] = -100 # Only calculate loss on masked tokens
    
    # 80% of time, replace masked input with [MASK]
    indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8, device=device)).bool() & masked_indices
    inputs[indices_replaced] = 4 # [MASK] is ID 4
    
    # 10% of time, replace with random word
    indices_random = torch.bernoulli(torch.full(labels.shape, 0.5, device=device)).bool() & masked_indices & ~indices_replaced
    random_words = torch.randint(5, vocab_size, labels.shape, dtype=torch.long, device=device)
    inputs[indices_random] = random_words[indices_random]
    
    return inputs, labels

def calculate_metrics(preds, targets):
    def levenshtein(s1, s2):
        if len(s1) < len(s2): return levenshtein(s2, s1)
        if not s2: return len(s1)
        prev = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            curr = [i + 1]
            for j, c2 in enumerate(s2):
                curr.append(min(prev[j+1]+1, curr[j]+1, prev[j]+(c1!=c2)))
            prev = curr
        return prev[-1]

    total_chars = 0
    corr_chars = 0
    total_words = 0
    corr_words = 0
    total_lev = 0

    for p, t in zip(preds, targets):
        total_chars += max(len(p), len(t))
        for cp, ct in zip(p, t):
            if cp == ct:
                corr_chars += 1
        
        p_words = p.split()
        t_words = t.split()
        total_words += max(len(p_words), len(t_words))
        for wp, wt in zip(p_words, t_words):
            if wp == wt:
                corr_words += 1
        
        total_lev += levenshtein(p, t)

    char_acc = (corr_chars / max(1, total_chars)) * 100
    word_acc = (corr_words / max(1, total_words)) * 100
    mean_lev = total_lev / max(1, len(preds))
    
    return char_acc, word_acc, mean_lev

def train(config):
    os.makedirs(os.path.dirname(config['train']['checkpoint_path']), exist_ok=True)
    log_dir = os.path.join(os.path.dirname(config['train']['checkpoint_path']), "logs")
    os.makedirs(log_dir, exist_ok=True)
    sys.stdout = Tee(os.path.join(log_dir, f"{config['wandb']['run_name']}_console.txt"))

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    
    # Data
    word2idx, idx2word = get_word_vocabs(config['data']['plain_path'], config['data']['min_word_freq'])
    dataset = WordPlaintextDataset(config['data']['plain_path'], word2idx, config['data']['max_seq_len'])
    
    print(f"\n[1/3] VOCABULARY SUMMARY:")
    print(f"  > Word Vocabulary ({len(word2idx)} tokens): {sorted(list(word2idx.keys()))[:10]} ...")

    train_ratio = config['data'].get('train_split', 0.7)
    val_ratio = config['data'].get('val_split', 0.15)
    test_ratio = config['data'].get('test_split', max(0.0, 1.0 - train_ratio - val_ratio))
    
    train_size = int(train_ratio * len(dataset))
    val_size = int(val_ratio * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_ds, batch_size=config['train']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config['train']['batch_size'])
    test_loader = DataLoader(test_ds, batch_size=config['train']['batch_size'])

    print(f"\n[2/3] DATA SPLIT SUMMARY:")
    print(f"  > Total dataset size: {len(dataset)} samples")
    print(f"  > Training set size:  {len(train_ds)} samples ({len(train_loader)} batches)")
    print(f"  > Validation set size: {len(val_ds)} samples ({len(val_loader)} batches)")
    print(f"  > Testing set size:    {len(test_ds)} samples ({len(test_loader)} batches)")
    print(f"  > Batch Size:         {config['train']['batch_size']}")

    # Model
    model = ManualBiLSTM(
        vocab_size=len(word2idx),
        emb_dim=config['model']['embedding_dim'],
        hid_dim=config['model']['hidden_dim']
    ).to(device)

    print(f"\n[3/3] MODEL ARCHITECTURE (Manual Bi-LSTM):")
    print(f"  > Embedding Dimension: {config['model']['embedding_dim']}")
    print(f"  > Hidden Dimension:    {config['model']['hidden_dim']}")
    print(f"  > Total Parameters:    {sum(p.numel() for p in model.parameters()):,}")
    print("-" * 50)
    print(f"STARTING TRAINING ON DEVICE: {device}\n")

    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=config['train']['learning_rate'],
        weight_decay=config['train'].get('weight_decay', 0.0)
    )
    criterion = nn.CrossEntropyLoss(ignore_index=-100) # Only predict masked

    if config['wandb']['enabled']:
        init_wandb(config['wandb']['project'], config, config['wandb']['run_name'])

    best_val_loss = float('inf')
    patience_counter = 0
    patience = config['train'].get('patience', 5)
    global_step = 0
    
    if config['wandb']['enabled']:
        # Initial validation to initialize charts
        val_loss, val_acc, samples = validate(model, val_loader, criterion, len(word2idx), config['data']['mask_prob'], idx2word, device)
        ppl = math.exp(min(val_loss, 20))
        metrics = {
            "val/loss": val_loss,
            "val/ppl": ppl,
            "val/accuracy": val_acc,
            "epoch": 0
        }
        table = wandb.Table(columns=["Original", "Masked", "Prediction"])
        for orig, msk, pred in samples[:10]:
            table.add_data(orig, msk, pred)
        metrics["val/samples"] = table
        log_wandb(metrics, step=0)
    
    for epoch in range(config['train']['epochs']):
        model.train()
        train_loss = 0
        for x in tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['train']['epochs']}"):
            x = x.to(device)
            masked_inputs, labels = mask_tokens(x, len(word2idx), config['data']['mask_prob'])
            
            logits = model(masked_inputs)
            loss = criterion(logits.reshape(-1, len(word2idx)), labels.reshape(-1))
            
            optimizer.zero_grad()
            loss.backward()
            if "clip_grad_norm" in config['train']:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['train']['clip_grad_norm'])
            optimizer.step()
            
            train_loss += loss.item()
            global_step += 1
            if config['wandb']['enabled']:
                # Calculate grad norm
                total_norm = 0
                for p in model.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.data.norm(2).item() ** 2
                total_norm = total_norm ** 0.5
                
                log_wandb({
                    "train/loss": loss.item(),
                    "train/grad_norm": total_norm,
                    "train/lr": optimizer.param_groups[0]['lr'],
                    "step": global_step
                }, step=global_step)

        # Validation
        val_loss, val_acc, samples = validate(model, val_loader, criterion, len(word2idx), config['data']['mask_prob'], idx2word, device)
        ppl = math.exp(min(val_loss, 20))
        train_loss_avg = train_loss / len(train_loader)
        
        print(f"Epoch {epoch+1}: Train Loss {train_loss_avg:.4f} | Val Loss {val_loss:.4f} | Val PPL {ppl:.2f} | Val Acc {val_acc:.4f}")

        if config['wandb']['enabled']:
            metrics = {
                "val/loss": val_loss,
                "val/ppl": ppl,
                "val/accuracy": val_acc,
                "epoch": epoch+1
            }
            # Log samples table
            table = wandb.Table(columns=["Original", "Masked", "Prediction"])
            for orig, msk, pred in samples[:10]:
                table.add_data(orig, msk, pred)
            metrics["val/samples"] = table
            log_wandb(metrics, step=global_step)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, config['train']['checkpoint_path'])
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if config['wandb']['enabled']:
        # Final evaluation on Test Set
        print("\n--- FINAL EVALUATION ON TEST SET ---")
        test_loss, test_acc, test_samples = validate(model, test_loader, criterion, len(word2idx), config['data']['mask_prob'], idx2word, device)
        test_ppl = math.exp(min(test_loss, 20))
        print(f"Test Loss: {test_loss:.4f} | Test PPL: {test_ppl:.2f} | Test Acc: {test_acc:.4f}")
        
        evaluate(model, test_loader, idx2word, config['data']['mask_prob'], device, config['evaluate']['output_path'])
        
        # # Uploading to HF
        # print(f"Uploading model to Hugging Face: {config['wandb']['hf_repo']}...")
        # try:
        #     push_to_hub(
        #         config['train']['checkpoint_path'],
        #         config['wandb']['hf_repo'],
        #         token=os.getenv("HF_TOKEN")
        #     )
        #     print("Hugging Face upload successful!")
        # except Exception as e:
        #     print(f"Hugging Face upload failed: {e}")
            
        finish_wandb()

def validate(model, loader, criterion, vocab_size, mask_prob, idx2word, device):
    model.eval()
    total_loss = 0
    total_correct = 0
    total_tokens = 0
    samples = []
    
    with torch.no_grad():
        for i, x in enumerate(loader):
            x = x.to(device)
            m_in, lbl = mask_tokens(x, vocab_size, mask_prob)
            logits = model(m_in)
            loss = criterion(logits.reshape(-1, vocab_size), lbl.reshape(-1))
            total_loss += loss.item()
            
            preds = logits.argmax(-1)
            mask = (lbl != -100)
            total_correct += (preds[mask] == lbl[mask]).sum().item()
            total_tokens += mask.sum().item()
            
            if i == 0:
                for b in range(min(10, x.size(0))):
                    orig_str = " ".join([idx2word.get(id.item(), "<UNK>") for id in x[b] if id > 3])
                    masked_str = " ".join([idx2word.get(id.item(), "<UNK>") if id != 4 else "[MASK]" for id in m_in[b] if id > 3])
                    pred_tokens = []
                    for j, word_id in enumerate(lbl[b]):
                        if word_id != -100:
                            pred_tokens.append(idx2word.get(preds[b][j].item(), "<UNK>"))
                    pred_str = " ".join(pred_tokens)
                    samples.append((orig_str, masked_str, pred_str))
                    
    accuracy = total_correct / total_tokens if total_tokens > 0 else 0
    return total_loss / len(loader), accuracy, samples

def evaluate(model, loader, idx2word, mask_prob, device, output_path, loss):
    model.eval()
    res_dir = "outputs/results"
    os.makedirs(res_dir, exist_ok=True)
    
    all_preds_reconstructed = []
    all_refs = []
    total_samples = 0
    
    with torch.no_grad():
        for x in tqdm(loader, desc="Evaluating"):
            x = x.to(device)
            m_in, lbl = mask_tokens(x, len(idx2word), mask_prob)
            logits = model(m_in)
            preds = logits.argmax(-1)
            
            for b in range(x.size(0)):
                # Reconstruct sentence: take m_in and replace [MASK] (ID 4) with predictions
                # However, mask_tokens also does 10% random and 10% same word replacement.
                # lbl contains original word if it was masked, -100 otherwise.
                
                ref_words = [idx2word.get(id.item(), "<UNK>") for id in x[b] if id > 3]
                
                # To reconstruct the prediction: start with m_in words, and for any word that was masked (where lbl != -100), use the prediction
                pred_reconstructed = []
                # labels (lbl) is used to track which positions were masked/masked-candidates
                label_b = lbl[b]
                m_in_b = m_in[b]
                preds_b = preds[b]
                
                for i in range(len(m_in_b)):
                    token_id = m_in_b[i].item()
                    if token_id <= 3: continue # Skip specials for string comparison
                    
                    if label_b[i] != -100:
                        # This was a position chosen for MLM
                        pred_reconstructed.append(idx2word.get(preds_b[i].item(), "<UNK>"))
                    else:
                        # This was not masked, take from input
                        pred_reconstructed.append(idx2word.get(token_id, "<UNK>"))
                
                ref_str = " ".join(ref_words)
                pred_str = " ".join(pred_reconstructed)
                
                all_refs.append(ref_str)
                all_preds_reconstructed.append(pred_str)
                total_samples += 1

    char_acc, word_acc, lev = calculate_metrics(all_preds_reconstructed, all_refs)
    total_chars_gen = sum(len(p) for p in all_preds_reconstructed)
    
    print("\n" + "="*50)
    print("           FINAL DECRYPTION PERFORMANCE")
    print("="*50)
    print(f"  > Samples Tested:       {total_samples}")
    print(f"  > Total Batches:       {len(loader)}")
    print(f"  > Total Characters Gen: {total_chars_gen:,}")
    print("-" * 50)
    print("  [METRICS]")
    print(f"  > Character Accuracy:    {char_acc:6.2f}% (Correct chars / Total chars)")
    print(f"  > Word Accuracy:         {word_acc:6.2f}% (Correct words / Total words)")
    print(f"  > Levenshtein Distance:  {lev:6.2f} (Average edits to reach target)")
    print("-" * 50)
    print(f"  > Predictions saved to: {output_path}")
    print(f"  > Summary saved to:     {os.path.join(res_dir, 'task2_bilstm.txt')}")
    print("="*50 + "\n")

    with open(output_path, "w") as f:
        for p in all_preds_reconstructed:
            f.write(p + "\n")

    # Task-specific requirement: log metrics to global results directory
    res_dir = "outputs/results"
    os.makedirs(res_dir, exist_ok=True)
    ppl = math.exp(min(loss, 20))
    with open(os.path.join(res_dir, "task2_bilstm.txt"), "w") as f:
        f.write("==================================================\n")
        f.write("           FINAL MLM PERFORMANCE (Bi-LSTM)\n")
        f.write("==================================================\n")
        f.write(f"  > Samples Tested:       {total_samples}\n")
        f.write(f"  > Perplexity:           {ppl:6.2f}\n")
        f.write(f"  > Character Accuracy:   {char_acc:6.2f}%\n")
        f.write(f"  > Word Accuracy:        {word_acc:6.2f}%\n")
        f.write(f"  > Levenshtein Distance: {lev:6.2f}\n")
        f.write("==================================================\n")

def main(config_path="config/task2/bilstm.yaml", mode="train"):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    if mode == "train" or mode == "both":
        train(config)
    
    if mode == "evaluate" or mode == "both":
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        word2idx, idx2word = get_word_vocabs(config['data']['plain_path'], config['data']['min_word_freq'])
        
        model = ManualBiLSTM(
            vocab_size=len(word2idx),
            emb_dim=config['model']['embedding_dim'],
            hid_dim=config['model']['hidden_dim']
        ).to(device)
        
        # Load weights
        checkpoint_path = config['evaluate'].get('checkpoint_path', config['train']['checkpoint_path'])
        hf_repo_id = config.get('wandb', {}).get('hf_repo') if config.get('wandb', {}).get('enabled') else None
        
        load_checkpoint_flexible(model, checkpoint_path, hf_repo_id, device)

        dataset = WordPlaintextDataset(config['data']['plain_path'], word2idx, config['data']['max_seq_len'])
        train_ratio = config['data'].get('train_split', 0.7)
        val_ratio = config['data'].get('val_split', 0.15)
        test_ratio = config['data'].get('test_split', max(0.0, 1.0 - train_ratio - val_ratio))
        
        train_size = int(train_ratio * len(dataset))
        val_size = int(val_ratio * len(dataset))
        test_size = len(dataset) - train_size - val_size
        _, _, test_ds = random_split(dataset, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(42))
        loader = DataLoader(test_ds, batch_size=config['train']['batch_size'])
        
        criterion = nn.CrossEntropyLoss(ignore_index=-100)
        test_loss, test_acc, _ = validate(model, loader, criterion, len(word2idx), config['data']['mask_prob'], idx2word, device)
        
        evaluate(model, loader, idx2word, config['data']['mask_prob'], device, config['evaluate']['output_path'], test_loss)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/task2/bilstm.yaml")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "evaluate", "both"])
    args = parser.parse_args()
    
    main(config_path=args.config, mode=args.mode)
