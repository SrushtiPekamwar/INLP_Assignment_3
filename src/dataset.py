import torch
from torch.utils.data import Dataset

def tokenize_cipher(seq):
    """Robust tokenizer for 9=Space, elsewhere 2-digit letters."""
    tokens, i = [], 0
    while i < len(seq):
        if seq[i] == '9':
            tokens.append('9')
            i += 1
        else:
            chunk = seq[i:i+2]
            if len(chunk) == 2:
                tokens.append(chunk)
            i += 2
    return tokens

def get_vocabs(p_path, c_path=None):
    """Builds vocabs. If c_path is None, only builds character vocab (for Task 2)."""
    # Plaintext Vocab (Characters) - Essential for Task 1, 2, and 3
    with open(p_path) as f:
        chars = sorted(list(set("".join(f.read().splitlines()))))
    char2idx = {c: i+4 for i, c in enumerate(chars)}
    char2idx.update({"<PAD>":0, "<UNK>":1, "<SOS>":2, "<EOS>":3})
    idx2char = {i: c for c, i in char2idx.items()}
    
    # Ciphertext Vocab - Future Proofed with all possible 2-digit combinations
    # This ensures noisy files in Task 3 don't cause crashes.
    tok2idx = {"<PAD>":0, "<UNK>":1, "<SOS>":2, "<EOS>":3, "9": 4}
    # Pre-populate 00-99
    for i in range(100):
        code = f"{i:02d}"
        if code not in tok2idx:
            tok2idx[code] = len(tok2idx)
            
    return char2idx, idx2char, tok2idx

def get_word_vocabs(p_path, min_freq=2):
    """Builds word-level vocabulary for Task 2."""
    freqs = {}
    with open(p_path) as f:
        for line in f:
            for word in line.split():
                freqs[word] = freqs.get(word, 0) + 1
    
    words = sorted([w for w, f in freqs.items() if f >= min_freq])
    word2idx = {w: i+5 for i, w in enumerate(words)}
    word2idx.update({"<PAD>":0, "<UNK>":1, "<SOS>":2, "<EOS>":3, "<MASK>":4})
    idx2word = {i: w for w, i in word2idx.items()}
    return word2idx, idx2word

class CipherDataset(Dataset):
    """Used for Task 1 Decryption (Cipher -> Plain)."""
    def __init__(self, p_path, c_path, char2idx, tok2idx, max_len):
        self.samples = []
        model_len = max_len - 2 
        with open(p_path) as pf, open(c_path) as cf:
            for p, c in zip(pf, cf):
                p, c = p.strip(), c.strip()
                if p and c:
                    x_tokens = tokenize_cipher(c)[:model_len]
                    y_chars = p[:model_len]
                    x_ids = [2] + [tok2idx.get(t, 1) for t in x_tokens] + [3]
                    y_ids = [2] + [char2idx.get(ch, 1) for ch in y_chars] + [3]
                    self.samples.append((
                        torch.tensor(x_ids + [0]*(max_len-len(x_ids))),
                        torch.tensor(y_ids + [0]*(max_len-len(y_ids)))
                    ))
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

class PlaintextDataset(Dataset):
    """Used for Task 2 Language Modeling (Plain -> Plain). Character level."""
    def __init__(self, p_path, char2idx, max_len):
        self.samples = []
        model_len = max_len - 2
        with open(p_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    ids = [2] + [char2idx.get(ch, 1) for ch in line[:model_len]] + [3]
                    self.samples.append(torch.tensor(ids + [0]*(max_len-len(ids))))
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

class WordPlaintextDataset(Dataset):
    """Used for Task 2 Word-level Language Modeling."""
    def __init__(self, p_path, word2idx, max_len):
        self.samples = []
        model_len = max_len - 2
        with open(p_path) as f:
            for line in f:
                words = line.split()[:model_len]
                if words:
                    ids = [2] + [word2idx.get(w, 1) for w in words] + [3]
                    self.samples.append(torch.tensor(ids + [0]*(max_len-len(ids))))
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]
