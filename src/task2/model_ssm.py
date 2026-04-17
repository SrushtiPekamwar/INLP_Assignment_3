import torch
import torch.nn as nn
import math

class ManualSSM(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.hid_dim = hid_dim
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        
        # SSM parameters (Simplified S4-like)
        # We use a diagonal A for simplicity in manual implementation
        # A: (hid_dim,) -> Represents the diagonal of the A matrix
        # B: (emb_dim, hid_dim)
        # C: (hid_dim, emb_dim) (projection back to embedding space)
        # Delta: (hid_dim,) (Learnable step size)
        
        self.A_log = nn.Parameter(torch.log(torch.arange(1, hid_dim + 1).float()))
        self.B = nn.Parameter(torch.randn(emb_dim, hid_dim) / math.sqrt(emb_dim))
        self.C = nn.Parameter(torch.randn(hid_dim, emb_dim) / math.sqrt(hid_dim))
        self.D = nn.Parameter(torch.randn(emb_dim)) # Skip connection
        
        self.log_delta = nn.Parameter(torch.randn(hid_dim))
        
        # Output head
        self.out = nn.Linear(emb_dim, vocab_size)

    def forward(self, x):
        # x: (Batch, Seq_Len)
        batch, seq_len = x.shape
        device = x.device
        
        u = self.embedding(x) # (Batch, Seq_Len, Emb_Dim)
        
        # Discretize A and B (Zero-Order Hold)
        # delta = exp(log_delta)
        # A = -exp(A_log) (ensure stability by keeping A negative)
        delta = torch.exp(self.log_delta)
        A = -torch.exp(self.A_log)
        
        # dA = exp(delta * A)
        dA = torch.exp(delta * A) # (hid_dim,)
        
        # dB = (A^-1) * (exp(delta*A) - I) * B
        # For diagonal A, this is simple element-wise
        dB = (1.0 / A) * (dA - 1.0) # (hid_dim,)
        # dB is multiplied by B: (Emb_Dim, hid_dim)
        
        # Recurrence
        h = torch.zeros(batch, self.hid_dim, device=device)
        ys = []
        
        for t in range(seq_len):
            u_t = u[:, t, :] # (Batch, Emb_Dim)
            
            # Linear RNN recurrence
            # h_t = dA * h_{t-1} + (dB * B) * u_t
            # We need to bridge the dimensions correctly
            # u_t @ B is (Batch, hid_dim)
            x_proj = torch.matmul(u_t, self.B) # (Batch, hid_dim)
            h = dA * h + dB * x_proj
            
            # y_t = C * h_t + D * u_t
            y_t = torch.matmul(h, self.C) + self.D * u_t # (Batch, Emb_Dim)
            ys.append(y_t)
            
        y = torch.stack(ys, dim=1) # (Batch, Seq_Len, Emb_Dim)
        return self.out(y) # (Batch, Seq_Len, Vocab_Size)
