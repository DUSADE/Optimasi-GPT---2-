"""
model.py: Arsitektur GPT-2 (nanoGPT based) dengan dukungan Activation Checkpointing.
Referensi: karpathy/nanoGPT (https://github.com/karpathy/nanoGPT)
"""

import math
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class GPTConfig:
    block_size: int = 1024       # Sequence length maksimum (standar GPT-2)
    vocab_size: int = 50257      # Ukuran vocabulary GPT-2
    n_layer: int = 12            # Jumlah layer Transformer (GPT-2 Small: 12)
    n_head: int = 12             # Jumlah attention heads (GPT-2 Small: 12)
    n_embd: int = 768            # Dimensi embedding (GPT-2 Small: 768)
    dropout: float = 0.0         # Dropout rate (0.0 untuk benchmarking deterministik)
    bias: bool = True            # True untuk model standar GPT-2
    use_checkpointing: bool = False  # Switch Activation Checkpointing


class LayerNorm(nn.Module):
    """LayerNorm dengan opsi bias (seperti GPT-2 original)."""
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        # Proyeksi Linear untuk Q, K, V sekaligus dalam satu operasi matriks
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Proyeksi Output
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # Regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask untuk autoregressive generation
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
        )

    def forward(self, x):
        B, T, C = x.size()  # Batch size, Sequence length, Embedding dimensionality (n_embd)

        # Hitung Q, K, V
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        # Causal Self-Attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v  # (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # Re-assemble head outputs

        # Proyeksi output residual
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        # Proyeksi ekspansi 4x sesuai arsitektur standar Transformer
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """Transformer Block: LayerNorm -> Self-Attention -> LayerNorm -> MLP dengan residual connection."""
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        # Residual connections
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying (bobot embedding dan output projection di-share sesuai GPT-2 original)
        self.transformer.wte.weight = self.lm_head.weight

        # Inisialisasi bobot parameter
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self):
        """Mengembalikan total parameter (non-embedding vs total)."""
        n_params = sum(p.numel() for p in self.parameters())
        # Kurangi weight tying duplicate count jika ada
        return n_params

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Panjang sequence {t} melebihi batas {self.config.block_size}"

        pos = torch.arange(0, t, dtype=torch.long, device=device)

        # Forward Token dan Positional Embeddings
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)

        # Forward Transformer Blocks dengan / tanpa Activation Checkpointing
        for block in self.transformer.h:
            if self.config.use_checkpointing and self.training:
                # Activation Checkpointing aktif:
                # Tidak menyimpan intermediate activation tensor dari block ke dalam VRAM.
                # Saat backward pass, PyTorch akan melakukan re-computation lokal untuk block ini.
                x = checkpoint(block, x, use_reentrant=False)
            else:
                # Baseline: Simpan seluruh intermediate activation tensor di VRAM untuk backward pass.
                x = block(x)

        x = self.transformer.ln_f(x)

        if targets is not None:
            # Hitung logits dan Cross Entropy Loss jika targets disediakan
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # Inference mode
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss
