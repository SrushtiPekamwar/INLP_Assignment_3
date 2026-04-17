import torch
import torch.nn as nn
import math

class ManualLSTM(nn.Module):
    def __init__(self, vocab_in, vocab_out, emb_dim, hid_dim, dropout=0.0):
        super().__init__()
        self.hid_dim = hid_dim
        
        # 1. Embedding Layer
        self.embedding = nn.Embedding(vocab_in, emb_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        
        # 2. LSTM Gate Parameters (i, f, g, o)
        # We combine them into one weight matrix for efficiency, 
        # but calculate them manually in the loop.
        self.W_ih = nn.Parameter(torch.randn(emb_dim, 4 * hid_dim) / math.sqrt(hid_dim))
        self.W_hh = nn.Parameter(torch.randn(hid_dim, 4 * hid_dim) / math.sqrt(hid_dim))
        self.b_ih = nn.Parameter(torch.zeros(4 * hid_dim))
        self.b_hh = nn.Parameter(torch.zeros(4 * hid_dim))
        
        # 3. Output Layer (Linear)
        self.Wy = nn.Parameter(torch.randn(hid_dim, vocab_out) / math.sqrt(vocab_out))
        self.by = nn.Parameter(torch.zeros(vocab_out))

    def forward(self, x):
        # x: (Batch, Seq_Len)
        batch_size, seq_len = x.shape
        device = x.device
        
        # Embed cipher tokens
        embeds = self.dropout(self.embedding(x))  # (Batch, Seq_Len, Emb_Dim)
        
        # Initialize hidden state (h) and cell state (c)
        h = torch.zeros(batch_size, self.hid_dim, device=device)
        c = torch.zeros(batch_size, self.hid_dim, device=device)
        
        all_logits = []
        
        # MANUAL LSTM RECURRENCE LOOP
        for t in range(seq_len):
            x_t = embeds[:, t, :]  # (Batch, Emb_Dim)
            
            # 1. Compute all gates in one matmul
            # Gates = x_t * W_ih + b_ih + h_{t-1} * W_hh + b_hh
            gates = torch.matmul(x_t, self.W_ih) + self.b_ih + torch.matmul(h, self.W_hh) + self.b_hh
            
            # 2. Split the gates (i, f, g, o)
            i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=1)
            
            # 3. Activations
            i = torch.sigmoid(i_gate)   # Input gate
            f = torch.sigmoid(f_gate)   # Forget gate
            g = torch.tanh(g_gate)      # Cell gate (candidate memory)
            o = torch.sigmoid(o_gate)   # Output gate
            
            # 4. Cell state update: c_t = f * c_{t-1} + i * g
            c = f * c + i * g
            
            # 5. Hidden state update: h_t = o * tanh(c_t)
            h = o * torch.tanh(c)
            
            # 6. Output logit for this step
            y_t = torch.matmul(self.dropout(h), self.Wy) + self.by
            all_logits.append(y_t)
            
        # Stack into (Batch, Seq_Len, Vocab_Out)
        return torch.stack(all_logits, dim=1)
