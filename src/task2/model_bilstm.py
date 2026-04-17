import torch
import torch.nn as nn
import math

class ManualLSTMCell(nn.Module):
    def __init__(self, emb_dim, hid_dim):
        super().__init__()
        self.hid_dim = hid_dim
        # Combine gates for efficiency
        self.W_ih = nn.Parameter(torch.randn(emb_dim, 4 * hid_dim) / math.sqrt(hid_dim))
        self.W_hh = nn.Parameter(torch.randn(hid_dim, 4 * hid_dim) / math.sqrt(hid_dim))
        self.b_ih = nn.Parameter(torch.zeros(4 * hid_dim))
        self.b_hh = nn.Parameter(torch.zeros(4 * hid_dim))

    def forward(self, x_t, h, c):
        gates = torch.matmul(x_t, self.W_ih) + self.b_ih + torch.matmul(h, self.W_hh) + self.b_hh
        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=1)
        
        i = torch.sigmoid(i_gate)
        f = torch.sigmoid(f_gate)
        g = torch.tanh(g_gate)
        o = torch.sigmoid(o_gate)
        
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c

class ManualBiLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.hid_dim = hid_dim
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        
        self.forward_lstm = ManualLSTMCell(emb_dim, hid_dim)
        self.backward_lstm = ManualLSTMCell(emb_dim, hid_dim)
        
        # Bi-LSTM output is concat of both directions
        self.out = nn.Linear(2 * hid_dim, vocab_size)

    def forward(self, x):
        batch, seq_len = x.shape
        device = x.device
        embeds = self.embedding(x)
        
        # Forward pass
        h_f = torch.zeros(batch, self.hid_dim, device=device)
        c_f = torch.zeros(batch, self.hid_dim, device=device)
        f_logits = []
        for t in range(seq_len):
            h_f, c_f = self.forward_lstm(embeds[:, t, :], h_f, c_f)
            f_logits.append(h_f)
        
        # Backward pass
        h_b = torch.zeros(batch, self.hid_dim, device=device)
        c_b = torch.zeros(batch, self.hid_dim, device=device)
        b_logits = []
        for t in reversed(range(seq_len)):
            h_b, c_b = self.backward_lstm(embeds[:, t, :], h_b, c_b)
            b_logits.append(h_b)
        b_logits = b_logits[::-1] # Reverse to match sequence order
        
        # Concat
        f_logits = torch.stack(f_logits, dim=1)
        b_logits = torch.stack(b_logits, dim=1)
        concat = torch.cat([f_logits, b_logits], dim=-1)
        
        return self.out(concat)
