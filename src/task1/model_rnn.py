import torch
import torch.nn as nn
import math

class ManualRNN(nn.Module):
    def __init__(self, vocab_in, vocab_out, emb_dim, hid_dim, dropout=0.0):
        super().__init__()
        self.hid_dim = hid_dim
        
        # 1. Embedding Layer
        self.embedding = nn.Embedding(vocab_in, emb_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        
        # 2. RNN Parameters (W_x, W_h, b_x, b_h)
        # Using nn.Parameter to ensure they are tracked by optimizer
        self.Wx = nn.Parameter(torch.randn(emb_dim, hid_dim) / math.sqrt(hid_dim))
        self.Wh = nn.Parameter(torch.randn(hid_dim, hid_dim) / math.sqrt(hid_dim))
        self.bx = nn.Parameter(torch.zeros(hid_dim))
        self.bh = nn.Parameter(torch.zeros(hid_dim))
        
        # 3. Output Layer Parameters (W_y, b_y)
        self.Wy = nn.Parameter(torch.randn(hid_dim, vocab_out) / math.sqrt(vocab_out))
        self.by = nn.Parameter(torch.zeros(vocab_out))

    def forward(self, x):
        # x: (Batch, Seq_Len)
        batch_size, seq_len = x.shape
        
        # Embed cipher tokens
        embeds = self.dropout(self.embedding(x))  # (Batch, Seq_Len, Emb_Dim)
        
        # Initialize hidden state
        h = torch.zeros(batch_size, self.hid_dim, device=x.device)
        
        all_logits = []
        
        # MANUAL RECURRENCE LOOP
        for t in range(seq_len):
            x_t = embeds[:, t, :]  # (Batch, Emb_Dim)
            
            # h_t = tanh(x_t * Wx + bx + h_{t-1} * Wh + bh)
            h = torch.tanh(
                torch.matmul(x_t, self.Wx) + self.bx + 
                torch.matmul(h, self.Wh) + self.bh
            )
            
            # y_t = h_t * Wy + by
            y_t = torch.matmul(self.dropout(h), self.Wy) + self.by
            all_logits.append(y_t)
            
        # Stack into (Batch, Seq_Len, Vocab_Out)
        return torch.stack(all_logits, dim=1)
