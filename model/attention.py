import math

import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
  def __init__(self, d_model, n_heads):
    super().__init__()

    self.d_model = d_model
    self.n_heads = n_heads
    self.d_head = d_model // n_heads

    self.qkv_proj = nn.Linear(d_model, 3*d_model, bias=False)
    self.out_proj = nn.Linear(d_model, d_model, bias=False)

  def forward(self, x, causal_mask=None):
    B, T, _ = x.shape

    # project then split
    qkv = self.qkv_proj(x)
    Q, K, V = qkv.chunk(3, dim=-1)

    # (B, T, d_model) -> (B, n_heads, T, d_head)
    def reshape_for_heads(t):
      return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

    Q, K, V = reshape_for_heads(Q), reshape_for_heads(K), reshape_for_heads(V)

    # calculate attention
    scale = math.sqrt(self.d_head)
    attn = (Q @ K.transpose(-2, -1)) / scale

    if causal_mask is not None:
      attn = attn.masked_fill(causal_mask, float('-inf'))

    attn = F.softmax(attn, dim=-1)
    out = attn @ V
    out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
    out = self.out_proj(out)
    return out


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = MultiHeadSelfAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, x, causal_mask=None):
        x = x + self.attn(self.norm1(x), causal_mask)
        x = x + self.ffn(self.norm2(x))
        return x
