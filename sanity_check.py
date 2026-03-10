"""
Sanity checks for each component. Run with: python sanity_check.py
"""

import torch
import torch.nn.functional as F

from model import CLIP, CLIPLoss, ImageEncoder, TextEncoder


# ============================================================
# CLIPLoss
# ============================================================

N = 8
d = 64

image_embeds = F.normalize(torch.randn(N, d), dim=-1)
text_embeds = F.normalize(torch.randn(N, d), dim=-1)

loss_fn = CLIPLoss()
loss = loss_fn(image_embeds, text_embeds)
print(loss)

# Should be ~ log(N)


# ============================================================
# TextEncoder
# ============================================================

B, T = 4, 77
vocab_size = 49408

token_ids = torch.randint(0, vocab_size-1, (B, T))
token_ids[:, -1] = 49407

model = TextEncoder(vocab_size, max_seq_len=77, d_model=512, n_heads=8, n_layers=6, embed_dim=256, ffn_dim=2048)
out = model(token_ids)

print(f"Input shape:  {token_ids.shape}")       # (4, 77)
print(f"Output shape: {out.shape}")              # (4, 256)

# Check L2 normalization -- all norms should be 1.0
norms = out.norm(dim=-1)
print(f"Embedding norms: {norms}")               # should all be ~1.0

# Parameter count
n_params = sum(p.numel() for p in model.parameters())
print(f"\nText encoder params: {n_params:,}")    # ~22M for these settings


# ============================================================
# ImageEncoder
# ============================================================

B, C, H, W = 4, 3, 224, 224

x = torch.randn(B, C, H, W)

model = ImageEncoder(img_size=224, patch_size=16, d_model=512, n_heads=8, n_layers=6, embed_dim=256, ffn_dim=2048)
out = model(x)

print(f"Input shape:  {x.shape}")       # (4, 77)
print(f"Output shape: {out.shape}")              # (4, 256)

# Check L2 normalization -- all norms should be 1.0
norms = out.norm(dim=-1)
print(f"Embedding norms: {norms}")               # should all be ~1.0

# Parameter count
n_params = sum(p.numel() for p in model.parameters())
print(f"\nText encoder params: {n_params:,}")    # ~22M for these settings


# ============================================================
# Full CLIP model
# ============================================================

img_encoder = ImageEncoder(img_size=224, patch_size=16, d_model=512, n_heads=8, n_layers=6, embed_dim=256, ffn_dim=2048)
txt_encoder = TextEncoder(vocab_size=49408, max_seq_len=77, d_model=512, n_heads=8, n_layers=6, embed_dim=256, ffn_dim=2048)

model = CLIP(img_encoder, txt_encoder)

images = torch.randn(4, 3, 224, 224)
token_ids = torch.randint(0, 49408, (4, 77))
token_ids[:, -1] = 49407

loss = model(images, token_ids)
print(f"Loss: {loss.item():.4f}")
print(f"Expected: ~{torch.log(torch.tensor(4.0)):.4f}")
