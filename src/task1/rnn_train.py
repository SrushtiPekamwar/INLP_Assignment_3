import os, yaml, torch, sys
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import wandb

# Import our modular components
from src.dataset import get_vocabs, CipherDataset
from src.task1.model_rnn import ManualRNN
from src.utils.hf_wandb import init_wandb, log_wandb, finish_wandb, save_and_push
from src.utils.checkpoints import save_checkpoint, load_checkpoint, load_checkpoint_flexible

# *********************************************************************************************************************
#                                                       Logging Utility
# *********************************************************************************************************************
class Tee:
    def __init__(self, filename):
        self.term = sys.stdout
        self.log = open(filename, "w")
    def write(self, msg): self.term.write(msg); self.log.write(msg)
    def flush(self): self.term.flush(); self.log.flush()

# *********************************************************************************************************************
#                                                       Metrics
# *********************************************************************************************************************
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
        # Character Accuracy: Correct characters at correct positions
        # Using max length ensures we penalize extra characters in prediction
        total_chars += max(len(p), len(t))
        for cp, ct in zip(p, t):
            if cp == ct:
                corr_chars += 1
        
        # Word Accuracy: Correct words at correct index positions
        p_words = p.split()
        t_words = t.split()
        total_words += max(len(p_words), len(t_words))
        for wp, wt in zip(p_words, t_words):
            if wp == wt:
                corr_words += 1
        
        total_lev += levenshtein(p, t)

    char_acc = corr_chars / max(1, total_chars)
    word_acc = corr_words / max(1, total_words)
    mean_lev = total_lev / max(1, len(preds))
    
    return char_acc, word_acc, mean_lev

def validate(model, loader, criterion, i2c, device):
    model.eval()
    val_loss = 0
    preds, tgts = [], []
    
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            val_loss += loss.item()
            
            # For metrics
            out = logits.argmax(-1).cpu()
            for p, t in zip(out, y.cpu()):
                p_str, t_str = "", ""
                for i in p:
                    if i == 3: break # Stop at EOS
                    if i > 3: p_str += i2c[i.item()]
                for i in t:
                    if i == 3: break # Stop at EOS
                    if i > 3: t_str += i2c[i.item()]
                preds.append(p_str)
                tgts.append(t_str)
    
    c_acc, w_acc, lev = calculate_metrics(preds, tgts)
    return val_loss/len(loader), c_acc, w_acc, lev, list(zip(tgts, preds))

# *********************************************************************************************************************
#                                                       Training Logic
# *********************************************************************************************************************
def train(config, device):
    c2i, i2c, t2i = get_vocabs(config["data"]["plain_path"], config["data"]["cipher_path"])
    full_ds = CipherDataset(config["data"]["plain_path"], config["data"]["cipher_path"], c2i, t2i, config["data"]["max_seq_len"])
    
    print(f"  > Cipher Vocabulary ({len(t2i)} tokens): {sorted(list(t2i.keys()))}")
    print(f"  > Character Vocabulary ({len(i2c)} chars): {sorted([v for k,v in i2c.items() if k > 3])} (+ specials)")

    # --- SPLIT DATA ---
    tr_len = int(config["data"]["train_split"] * len(full_ds))
    val_len = (len(full_ds) - tr_len) // 2
    ts_len = len(full_ds) - tr_len - val_len
    
    generator = torch.Generator().manual_seed(42)
    train_ds, val_ds, test_ds = random_split(full_ds, [tr_len, val_len, ts_len], generator=generator)
    
    train_loader = DataLoader(train_ds, batch_size=config["train"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config["train"]["batch_size"])

    print(f"\n[2/3] DATA SPLIT SUMMARY:")
    print(f"  > Total dataset size: {len(full_ds)} samples")
    print(f"  > Training set size:  {len(train_ds)} samples ({len(train_loader)} batches)")
    print(f"  > Validation set size: {len(val_ds)} samples ({len(val_loader)} batches)")
    print(f"  > Test set size:       {len(test_ds)} samples")
    print(f"  > Batch Size:         {config['train']['batch_size']}")

    # --- MODEL INFO ---
    model = ManualRNN(len(t2i), len(i2c), config["model"]["embedding_dim"], config["model"]["hidden_dim"], config["model"].get("dropout", 0.0)).to(device)
    
    print(f"\n[3/3] MODEL ARCHITECTURE (Manual RNN):")
    print(f"  > Embedding Dimension: {config['model']['embedding_dim']}")
    print(f"  > Hidden Dimension:    {config['model']['hidden_dim']}")
    print(f"  > Total Parameters:    {sum(p.numel() for p in model.parameters()):,}")
    print("-" * 50)
    print(f"STARTING TRAINING ON DEVICE: {device}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=config["train"]["learning_rate"], weight_decay=config["train"].get("weight_decay", 0.0))
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    if config["wandb"]["enabled"]:
        init_wandb(config["wandb"]["project"], config, config["wandb"]["run_name"])

    best_val_loss = float('inf')
    global_step = 0
    patience = config["train"].get("patience", 5)
    patience_counter = 0
    
    for epoch in range(1, config["train"]["epochs"]+1):
        model.train()
        epoch_loss = 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.view(-1, len(i2c)), y.view(-1))
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            global_step += 1
            
            # LOG EVERY STEP TO WANDB
            if config["wandb"]["enabled"]:
                # Correctly calculate grad norm manually
                total_norm = 0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5

                log_wandb({
                    "train/loss": loss.item(), 
                    "train/grad_norm": total_norm,
                    "train/lr": optimizer.param_groups[0]['lr'],
                    "step": global_step
                }, step=global_step)
        
        # Validation
        val_loss, val_c_acc, val_w_acc, val_lev, samples = validate(model, val_loader, criterion, i2c, device)
        
        avg_train_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch}: Train Loss {avg_train_loss:.4f} | Val Loss {val_loss:.4f}")
        print(f"         Val Acc: Char {val_c_acc*100:.2f}% | Word {val_w_acc*100:.2f}% | Lev {val_lev:.2f}")
        
        if config["wandb"]["enabled"]:
            # Log epoch-level metrics
            log_metrics = {
                "epoch": epoch,
                "val/loss": val_loss,
                "val/char_acc": val_c_acc,
                "val/word_acc": val_w_acc,
                "val/levenshtein": val_lev,
            }
            # Log a table of samples
            sample_table = wandb.Table(columns=["Target", "Prediction"])
            for t, p in samples[:10]:
                sample_table.add_data(t, p)
            log_metrics["val/samples"] = sample_table
            log_wandb(log_metrics, step=global_step)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(model, optimizer, epoch, val_loss, config["train"]["checkpoint_path"])
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered after {patience} epochs without improvement.")
                break

    if config["hf"]["enabled"]:
        load_checkpoint(config["train"]["checkpoint_path"], model, optimizer, device)
        save_and_push(model, config["hf"]["repo_id"], "best_model.pt", "outputs/task1_rnn/logs")
    
    if config["wandb"]["enabled"]: finish_wandb()

# *********************************************************************************************************************
#                                                       Evaluation
# *********************************************************************************************************************
def evaluate(config, device):
    c2i, i2c, t2i = get_vocabs(config["data"]["plain_path"], config["data"]["cipher_path"])
    full_ds = CipherDataset(config["data"]["plain_path"], config["data"]["cipher_path"], c2i, t2i, config["data"]["max_seq_len"])
    
    tr_len = int(config["data"]["train_split"] * len(full_ds))
    val_len = (len(full_ds) - tr_len) // 2
    ts_len = len(full_ds) - tr_len - val_len
    
    generator = torch.Generator().manual_seed(42)
    _, _, test_ds = random_split(full_ds, [tr_len, val_len, ts_len], generator=generator)
    
    loader = DataLoader(test_ds, batch_size=64)
    
    model = ManualRNN(len(t2i), len(i2c), config["model"]["embedding_dim"], config["model"]["hidden_dim"], config["model"].get("dropout", 0.0)).to(device)
    
    checkpoint_path = config["evaluate"]["checkpoint_path"]
    hf_repo_id = config.get("hf", {}).get("repo_id") if config.get("hf", {}).get("enabled") else None
    
    load_checkpoint_flexible(model, checkpoint_path, hf_repo_id, device)
    model.eval()
    
    preds, tgts = [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Inference"):
            out = model(x.to(device)).argmax(-1).cpu()
            for p, t in zip(out, y):
                p_str, t_str = "", ""
                for i in p:
                    if i == 3: break # Stop at EOS
                    if i > 3: p_str += i2c[i.item()]
                for i in t:
                    if i == 3: break # Stop at EOS
                    if i > 3: t_str += i2c[i.item()]
                preds.append(p_str)
                tgts.append(t_str)
    
    c_acc, w_acc, lev = calculate_metrics(preds, tgts)
    total_tokens_gen = sum(len(p) for p in preds)
    
    print(f"\n" + "=" * 50)
    print(f"           FINAL DECRYPTION PERFORMANCE")
    print(f"=" * 50)
    print(f"  > Samples Tested:       {len(test_ds)}")
    print(f"  > Total Batches:       {len(loader)}")
    print(f"  > Total Characters Gen: {total_tokens_gen:,}")
    print("-" * 50)
    print(f"  [METRICS]")
    print(f"  > Character Accuracy:   {c_acc*100:6.2f}% (Correct chars / Total chars)")
    print(f"  > Word Accuracy:        {w_acc*100:6.2f}% (Correct words / Total words)")
    print(f"  > Levenshtein Distance: {lev:6.2f} (Average edits to reach target)")
    print("-" * 50)
    print(f"  > Results saved to:     {config['evaluate']['output_path']}")
    print("=" * 50 + "\n")
    
    os.makedirs(os.path.dirname(config["evaluate"]["output_path"]), exist_ok=True)
    with open(config["evaluate"]["output_path"], "w") as f:
        f.write("\n".join(preds))

    # Task-specific requirement: log metrics to global results directory
    res_dir = "outputs/results"
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, "task1_rnn.txt"), "w") as f:
        f.write("==================================================\n")
        f.write("           FINAL DECRYPTION PERFORMANCE (RNN)\n")
        f.write("==================================================\n")
        f.write(f"  > Samples Tested:       {len(test_ds)}\n")
        f.write(f"  > Character Accuracy:   {c_acc*100:6.2f}%\n")
        f.write(f"  > Word Accuracy:        {w_acc*100:6.2f}%\n")
        f.write(f"  > Levenshtein Distance: {lev:6.2f}\n")
        f.write("==================================================\n")

# *********************************************************************************************************************
#                                                       Main Entry Point
# *********************************************************************************************************************
def main(config_path, mode):
    with open(config_path) as f: config = yaml.safe_load(f)
    os.makedirs("outputs/task1_rnn/logs", exist_ok=True)
    sys.stdout = Tee("outputs/task1_rnn/logs/task1_rnn_console.txt")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if mode in ("train", "both"): train(config, device)
    if mode in ("evaluate", "both"): evaluate(config, device)
