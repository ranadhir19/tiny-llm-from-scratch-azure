"""Original decoder-only Transformer in plain PyTorch.

Design choices (all standard, assembled here from first principles):
  * pre-norm residual blocks (norm before attention and before the MLP)
  * rotary position embeddings (RoPE) applied to queries and keys
  * GELU MLP with a 4x hidden width
  * causal multi-head self-attention, no biases in the linear layers
  * weight tying between the token embedding and the output head
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelConfig:
    def __init__(self, vocab_size=4096, d_model=384, n_layers=8, n_heads=6,
                 ctx_len=256, dropout=0.0):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ctx_len = ctx_len
        self.dropout = dropout

    def to_dict(self):
        return dict(vars(self))

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def apply_rope(x, cos, sin):
    # x: (batch, heads, seq, head_dim); rotate adjacent pairs.
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    rx1 = x1 * cos - x2 * sin
    rx2 = x1 * sin + x2 * cos
    out = torch.empty_like(x)
    out[..., 0::2] = rx1
    out[..., 1::2] = rx2
    return out


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = d // cfg.n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        shape = (b, t, self.n_heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.drop(self.proj(att))
        h = self.ln2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h))))
        return x


class TinyDecoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # weight tying
        head_dim = cfg.d_model // cfg.n_heads
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def _rope_tables(self, t, device):
        pos = torch.arange(t, device=device).float()
        freqs = torch.outer(pos, self.inv_freq.to(device))  # (t, head_dim/2)
        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]
        return cos, sin

    def forward(self, idx, targets=None):
        b, t = idx.shape
        cos, sin = self._rope_tables(t, idx.device)
        x = self.embed(idx)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new, eos_id=None, greedy=True):
        self.eval()
        for _ in range(max_new):
            window = idx[:, -self.cfg.ctx_len:]
            logits, _ = self(window)
            nxt = logits[:, -1, :]
            tok = nxt.argmax(dim=-1, keepdim=True) if greedy else torch.multinomial(
                F.softmax(nxt / 1.0, dim=-1), 1)
            idx = torch.cat([idx, tok], dim=1)
            if eos_id is not None and bool((tok == eos_id).all()):
                break
        return idx


def count_parameters(model: nn.Module) -> int:
    # Weight tying means the head shares storage with the embedding; count
    # unique parameters only.
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total
