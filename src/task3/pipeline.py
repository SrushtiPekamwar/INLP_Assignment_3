import os
import yaml
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import re
import argparse
import sys
import math

# Import architectures and helpers
try:
    import Levenshtein
except ImportError:
    Levenshtein = None

from src.dataset import get_vocabs, get_word_vocabs, tokenize_cipher
from src.task1.model_lstm import ManualLSTM
from src.task2.model_ssm import ManualSSM
from src.task2.model_bilstm import ManualBiLSTM
from src.utils.checkpoints import load_checkpoint, load_checkpoint_flexible

# Try to import metrics
try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    import nltk
    # Only try downloading if we are in environment with internet
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    except:
        pass
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False

try:
    from rouge_score import rouge_scorer
    HAS_ROUGE = True
except ImportError:
    HAS_ROUGE = False

from src.utils.hf_wandb import init_wandb, log_wandb, finish_wandb
import wandb

class Evaluator:
    @staticmethod
    def calculate_metrics(ref, hyp):
        metrics = {
            'char_acc': Evaluator.calculate_char_acc(ref, hyp),
            'word_acc': Evaluator.calculate_word_acc(ref, hyp),
            'lev_dist': Evaluator.calculate_lev_dist(ref, hyp),
            'wer': Evaluator.calculate_wer(ref, hyp),
            'bleu': Evaluator.calculate_bleu(ref, hyp),
            'rouge': Evaluator.calculate_rouge(ref, hyp)
        }
        return metrics

    @staticmethod
    def calculate_lev_dist(s1, s2):
        """Character-level Levenshtein distance."""
        if Levenshtein:
            return Levenshtein.distance(s1, s2)
            
        if len(s1) < len(s2): return Evaluator.calculate_lev_dist(s2, s1)
        if len(s2) == 0: return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]

    @staticmethod
    def calculate_char_acc(ref, hyp):
        dist = Evaluator.calculate_lev_dist(ref, hyp)
        max_len = max(len(ref), len(hyp))
        if max_len == 0: return 1.0
        return max(0.0, (max_len - dist) / max_len)

    @staticmethod
    def calculate_word_acc(ref, hyp):
        ref_words = ref.split()
        hyp_words = hyp.split()
        if not ref_words: return 1.0 if not hyp_words else 0.0
        
        matches = 0
        # Positional alignment
        for r, h in zip(ref_words, hyp_words):
            if r == h: matches += 1
        return matches / max(len(ref_words), len(hyp_words))

    @staticmethod
    def calculate_wer(reference, hypothesis):
        ref_words = reference.split()
        hyp_words = hypothesis.split()
        if not ref_words: return 1.0 if hyp_words else 0.0
        
        d = np.zeros((len(ref_words) + 1, len(hyp_words) + 1), dtype=int)
        for i in range(len(ref_words) + 1): d[i, 0] = i
        for j in range(len(hyp_words) + 1): d[0, j] = j
        for i in range(1, len(ref_words) + 1):
            for j in range(1, len(hyp_words) + 1):
                if ref_words[i - 1] == hyp_words[j - 1]:
                    d[i, j] = d[i - 1, j - 1]
                else:
                    d[i, j] = min(d[i - 1, j - 1], d[i, j - 1], d[i - 1, j]) + 1
        return d[len(ref_words), len(hyp_words)] / len(ref_words)

    @staticmethod
    def calculate_bleu(reference, hypothesis):
        if not HAS_NLTK: return 0.0
        return sentence_bleu([reference.split()], hypothesis.split(), smoothing_function=SmoothingFunction().method1)

    @staticmethod
    def calculate_rouge(reference, hypothesis):
        if not HAS_ROUGE: return 0.0
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        return scorer.score(reference, hypothesis)['rougeL'].fmeasure

class Tee:
    def __init__(self, filename):
        self.file = open(filename, 'w')
        self.stdout = sys.stdout
    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)
        self.file.flush()
        self.stdout.flush()
    def flush(self):
        self.file.flush()
        self.stdout.flush()

class CorrectionPipeline:
    def __init__(self, config_path, device):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.device = device
        
        # Load Char Vocabs (Task 1)
        self.c2i, self.i2c, self.t2i = get_vocabs(self.config['task1']['plain_path'], self.config['task1']['cipher_path'])
        
        # Correction settings
        self.sim_weight = self.config['pipeline'].get('sim_weight', 4.0)
        self._lev_cache = {}
        
        # Word Vocabs (Task 2/3)
        self.w2i, self.i2w = get_word_vocabs(self.config['task2']['plain_path'], min_freq=self.config['pipeline'].get('min_word_freq', 5))
        # Full vocab for "Safe Correction" (don't replace rare words that are actually real)
        self.full_w2i, self.full_i2w = get_word_vocabs(self.config['task2']['plain_path'], min_freq=1)
        
        # Load Models
        self.dec_model = self.load_dec_model()
        self.lm_model = self.load_lm_model()

    def load_model_flexible(self, model, config_section):
        checkpoint_path = config_section.get('checkpoint_path')
        hf_repo_id = config_section.get('hf_repo_id')
        load_checkpoint_flexible(model, checkpoint_path, hf_repo_id, self.device)

    def load_dec_model(self):
        model = ManualLSTM(len(self.t2i), len(self.i2c), 128, 512, 0.3).to(self.device)
        self.load_model_flexible(model, self.config['task1'])
        model.eval()
        return model

    def load_lm_model(self):
        m_type = self.config['task2']['model_type']
        if m_type == 'ssm':
            model = ManualSSM(len(self.w2i), 256, 256).to(self.device)
        else: # bilstm
            model = ManualBiLSTM(len(self.w2i), 256, 512).to(self.device)
        
        self.load_model_flexible(model, self.config['task2'])
        model.eval()
        return model

    def decrypt_batch(self, cipher_lines):
        batch_tokens = [tokenize_cipher(line) for line in cipher_lines]
        max_len = min(self.config['task1']['max_seq_len'], max(len(t) for t in batch_tokens) + 2)
        
        batch_ids = []
        for tokens in batch_tokens:
            ids = [2] + [self.t2i.get(t, 1) for t in tokens][:max_len-2] + [3]
            ids = ids + [0] * (max_len - len(ids))
            batch_ids.append(ids)
        
        x = torch.tensor(batch_ids).to(self.device)
        with torch.no_grad():
            logits = self.dec_model(x)
            preds = logits.argmax(-1).cpu().numpy()
        
        results = []
        for i in range(len(cipher_lines)):
            chars = []
            for p in preds[i, 1:]:
                if p == 3: break
                if p > 3: chars.append(self.i2c[p])
            results.append("".join(chars))
        return results

    def correct_batch(self, texts, noise_level='00'):
        m_type = self.config['task2']['model_type']
        if not texts: return []
        
        if m_type == 'ssm':
            return self.correct_ssm_batch(texts)
        else:
            return self.correct_bilstm_batch(texts, noise_level=noise_level)

    def calculate_perplexity(self, text):
        words = text.split()
        if not words: return 0.0
        
        m_type = self.config['task2']['model_type']
        ids = [self.w2i.get(w, 1) for w in words]
        
        total_loss = 0
        count = 0
        
        with torch.no_grad():
            if m_type == 'ssm':
                inp_ids = [2] + ids[:-1]
                inp = torch.tensor(inp_ids).unsqueeze(0).to(self.device)
                logits = self.lm_model(inp)
                target = torch.tensor(ids).to(self.device)
            else:
                inp = torch.tensor(ids).unsqueeze(0).to(self.device)
                logits = self.lm_model(inp)
                target = torch.tensor(ids).to(self.device)
            
            loss_fn = nn.CrossEntropyLoss(reduction='sum')
            total_loss = loss_fn(logits[0], target).item()
            count = len(ids)
        
        return math.exp(total_loss / count) if count > 0 else 1000.0

    def calculate_perplexity_batch(self, texts):
        if not texts: return []
        m_type = self.config['task2']['model_type']
        results = []
        
        # Simple non-batched wrapper for now as PPL is diagnostic
        for t in texts:
            results.append(self.calculate_perplexity(t))
        return results

    def correct_ssm_batch(self, texts):
        batch_words = [t.split() for t in texts]
        batch_size = len(texts)
        if batch_size == 0: return []
        
        # Max steps: account for <SOS> at the start
        max_words = max(len(w) for w in batch_words)
        current_ids = []
        for words in batch_words:
            # Format: <SOS> w1 w2 ... wN
            ids = [self.w2i.get('<SOS>', 2)] + [self.w2i.get(w, 1) for w in words]
            ids = ids + [0] * (max_words + 1 - len(ids))
            current_ids.append(ids)
        current_ids = torch.tensor(current_ids, device=self.device)

        for pass_num in range(1): # Reduced to 1 pass for speed
            with torch.no_grad():
                # For causal SSM, model(input) gives logits for next words
                # context_ids[:, :-1] predicts context_ids[:, 1:]
                logits = self.lm_model(current_ids[:, :-1])
                all_probs = torch.softmax(logits, dim=-1)
            
            for i in range(batch_size):
                for t, w in enumerate(batch_words[i]):
                    if t >= all_probs.size(1): break
                    
                    probs = all_probs[i, t] # Predicts word at current_ids[i, t+1]
                    word_id = current_ids[i, t+1].item()
                    orig_p = probs[word_id].item() if word_id > 1 else 0
                    
                    is_oov = w not in self.full_w2i
                    # Only calculate similarity for suspects to save time
                    if is_oov:
                        top_p, top_i = torch.topk(probs, 10)
                        best_id = -1
                        best_score = -1
                        for k in range(len(top_i)):
                            cand_id = top_i[k].item()
                            if cand_id <= 4: continue
                            cand_word = self.i2w.get(cand_id, "")
                            
                            len_diff = abs(len(cand_word) - len(w))
                            if len_diff > 1: continue 
                            
                            if Levenshtein:
                                dist = Levenshtein.distance(cand_word, w)
                            else:
                                dist = Evaluator.calculate_lev_dist(cand_word, w)
                            
                            sim = 1.0 / (1.0 + dist)
                            score = top_p[k].item() * (sim ** self.sim_weight)
                            if score > best_score:
                                best_score = score
                                best_id = cand_id
                        
                        if best_id != -1 and (is_oov or (best_score > orig_p * 20 and best_score > 0.15)):
                            current_ids[i, t+1] = best_id
        
        # Decode results
        final_results = []
        for i in range(batch_size):
            res_words = []
            for t, w in enumerate(batch_words[i]):
                wid = current_ids[i, t+1].item()
                res_words.append(self.i2w.get(wid, w) if wid > 4 else w)
            final_results.append(" ".join(res_words))
        return final_results

    def correct_bilstm_batch(self, texts, noise_level='00'):
        batch_words = [t.split() for t in texts]
        batch_size = len(texts)
        if batch_size == 0: return []
        
        # Adaptive settings based on noise
        num_passes = 1 if noise_level in ['00', '01'] else 2
        p_thresh = 5e-5 if noise_level == '00' else 5e-4
        
        # Initial IDs
        max_len = max(len(w) for w in batch_words) if batch_words else 0
        current_ids = []
        for words in batch_words:
            ids = [self.w2i.get(w, 1) for w in words] + [0] * (max_len - len(words))
            current_ids.append(ids)
        current_ids = torch.tensor(current_ids, device=self.device)

        for pass_num in range(num_passes):
            with torch.no_grad():
                logits_clean = self.lm_model(current_ids)
                probs_clean_batch = torch.softmax(logits_clean, dim=-1)
            
            # Identify suspects
            batch_suspects = []
            for i in range(batch_size):
                suspects = []
                for j, w in enumerate(batch_words[i]):
                    wid = current_ids[i, j].item()
                    is_oov = w not in self.full_w2i
                    # Vectorized lookup is faster than .item() in a loop but here we need it
                    p_orig = probs_clean_batch[i, j, wid].item() if wid > 1 else 0
                    
                    # For Noise 00, only correct real OOV to prevent speed drag
                    if is_oov or (noise_level != '00' and p_orig < p_thresh):
                        suspects.append(j)
                batch_suspects.append(suspects)
            
            round_ids = current_ids.clone()
            any_suspects = False
            for i in range(batch_size):
                for pos in batch_suspects[i]:
                    round_ids[i, pos] = 4
                    any_suspects = True
            
            if not any_suspects: break
            
            with torch.no_grad():
                logits_masked = self.lm_model(round_ids)
                probs_masked_batch = torch.softmax(logits_masked, dim=-1)
            
            for i in range(batch_size):
                for pos in batch_suspects[i]:
                    probs = probs_masked_batch[i, pos]
                    # Reduce topk even further for speed
                    top_p, top_i = torch.topk(probs, 10) 
                    
                    noisy_w = batch_words[i][pos]
                    orig_p = probs[current_ids[i, pos]].item() if current_ids[i, pos] > 1 else 0
                    
                    best_id = -1
                    best_score = -1
                    for k in range(len(top_i)):
                        cand_id = top_i[k].item()
                        if cand_id <= 4: continue
                        cand_word = self.i2w.get(cand_id, "")
                        
                        len_diff = abs(len(cand_word) - len(noisy_w))
                        if len_diff > 1: continue # Stricter length filter
                        
                        if Levenshtein:
                            dist = Levenshtein.distance(cand_word, noisy_w)
                        else:
                            dist = Evaluator.calculate_lev_dist(cand_word, noisy_w)
                        
                        sim = 1.0 / (1.0 + dist)
                        score = top_p[k].item() * (sim ** self.sim_weight)
                        
                        if score > best_score:
                            best_score = score
                            best_id = cand_id
                    
                    if best_id != -1:
                        if noisy_w not in self.full_w2i or (best_score > orig_p * 20 and best_score > 0.15):
                            current_ids[i, pos] = best_id
        
        final_results = []
        for i in range(batch_size):
            res_words = []
            for j, w in enumerate(batch_words[i]):
                wid = current_ids[i, j].item()
                res_words.append(self.i2w.get(wid, w) if wid > 4 else w)
            final_results.append(" ".join(res_words))
        return final_results

def main(config_path="config/task3/ssm.yaml", mode="evaluate", max_samples=None, batch_size=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    pipe = CorrectionPipeline(config_path, device)
    
    # Priority: Function Argument > Config File > Default 128
    if batch_size is None:
        batch_size = pipe.config['pipeline'].get('batch_size', 128)
    
    # Init WandB if enabled
    wb_config = pipe.config.get('wandb', {})
    if wb_config.get('enabled', False):
        init_wandb(wb_config['project'], pipe.config, wb_config['run_name'])

    noise_list = ['00', '01', '02', '03', '04']
    m_type = pipe.config['task2']['model_type']
    out_dir = f"outputs/task3_{m_type}"
    os.makedirs(out_dir, exist_ok=True)
    
    # NEW: Store metrics summary in the standard results directory for submission
    res_dir = "outputs/results"
    os.makedirs(res_dir, exist_ok=True)
    res_file = os.path.join(res_dir, f"task3_{m_type}.txt")
    with open(res_file, 'w') as f:
        f.write(f"Final Correction Performance Summary ({m_type.upper()})\n")
        f.write("-" * 140 + "\n")
        f.write(f"{'Noise':<6} | {'Metric':<10} | {'Baseline':>12} | {'Corrected':>12} | {'Delta':>12}\n")
        f.write("-" * 140 + "\n")

    log_path = os.path.join(out_dir, "console_output_enhanced.txt")
    sys.stdout = Tee(log_path)
    
    print(f"\nEnhanced Batched Correction Pipeline with {m_type.upper()} (Batch Size: {batch_size})")
    print("-" * 140)
    print(f"{'Noise':<6} | {'Metric':<10} | {'Baseline':<12} | {'Corrected':<12} | {'Delta':<12}")
    print("-" * 140)

    for noise in noise_list:
        c_path = f"data/cipher_{noise}.txt"
        if not os.path.exists(c_path): continue
        
        with open(c_path) as f: c_lines = [l.strip() for l in f if l.strip()]
        with open("data/plain.txt") as f: r_lines = [l.strip() for l in f if l.strip()]
        
        limit = max_samples if max_samples is not None else len(c_lines)
        num_samples = min(len(c_lines), len(r_lines), int(limit))
        
        c_lines = c_lines[:num_samples]
        r_lines = r_lines[:num_samples]
            
        m_list = ['char_acc', 'word_acc', 'lev_dist', 'wer', 'bleu', 'rouge', 'ppl']
        avg_b = {m: 0.0 for m in m_list}
        avg_c = {m: 0.0 for m in m_list}
        wb_samples = []

        # Process in batches
        all_hyp_base = []
        all_hyp_corr = []
        for start_idx in tqdm(range(0, num_samples, batch_size), desc=f"Noise {noise}"):
            end_idx = min(start_idx + batch_size, num_samples)
            batch_c = c_lines[start_idx:end_idx]
            batch_r = r_lines[start_idx:end_idx]
            
            # Batched Step 1: Decryption
            batch_hyp_base = pipe.decrypt_batch(batch_c)
            
            # Batched Step 2: Correction
            batch_hyp_corr = pipe.correct_batch(batch_hyp_base, noise_level=noise)
            
            all_hyp_base.extend(batch_hyp_base)
            all_hyp_corr.extend(batch_hyp_corr)
            
            # Calculate metrics for batch
            for ref, h_base, h_corr in zip(batch_r, batch_hyp_base, batch_hyp_corr):
                m_b = Evaluator.calculate_metrics(ref, h_base)
                m_b['ppl'] = pipe.calculate_perplexity(h_base)
                
                m_c = Evaluator.calculate_metrics(ref, h_corr)
                m_c['ppl'] = pipe.calculate_perplexity(h_corr)
                
                for m in m_list:
                    avg_b[m] += m_b.get(m, 0)
                    avg_c[m] += m_c.get(m, 0)
                
                if len(wb_samples) < 10:
                    wb_samples.append([ref, h_base, h_corr])

        # Save corrected files to disk
        with open(os.path.join(out_dir, f"baseline_{noise}.txt"), 'w') as f:
            f.write("\n".join(all_hyp_base))
        with open(os.path.join(out_dir, f"corrected_{noise}.txt"), 'w') as f:
            f.write("\n".join(all_hyp_corr))

        # Logging and Printing
        stats = {}
        for m in m_list:
            b_val = avg_b[m] / num_samples
            c_val = avg_c[m] / num_samples
            delta = c_val - b_val
            
            if m in ['ppl', 'lev_dist']:
                row = f"{noise:<6} | {m:<10} | {b_val:12.4f} | {c_val:12.4f} | {delta:+12.4f}"
            else:
                row = f"{noise:<6} | {m:<10} | {b_val*100:11.2f}% | {c_val*100:11.2f}% | {delta*100:+11.2f}%"
            
            print(row)
            with open(res_file, "a") as f:
                f.write(row + "\n")
            
            if wb_config.get('enabled', False):
                stats[f"noise_{noise}/baseline/{m}"] = b_val
                stats[f"noise_{noise}/corrected/{m}"] = c_val
                stats[f"noise_{noise}/delta/{m}"] = delta
        
        if wb_config.get('enabled', False):
            table = wandb.Table(columns=["Ground Truth", "Baseline Decryption", "LM Corrected"], data=wb_samples)
            stats[f"noise_{noise}/samples"] = table
            wandb.log(stats)

        print("-" * 140)
        with open(res_file, "a") as f:
            f.write("-" * 140 + "\n")
    
    print(f"\nCorrection results summarized in: {res_file}")
    print("=" * 80 + "\n")
    
    if wb_config.get('enabled', False):
        finish_wandb()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/task3/ssm.yaml")
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()
    main(config_path=args.config, max_samples=args.max_samples, batch_size=args.batch_size)
