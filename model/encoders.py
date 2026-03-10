import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import TransformerBlock


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, max_seq_len, d_model, n_heads, n_layers, embed_dim, ffn_dim):
      super().__init__()

      self.token_embed = nn.Embedding(vocab_size, d_model)
      self.pos_embed = nn.Embedding(max_seq_len, d_model)

      self.blocks = nn.ModuleList([
          TransformerBlock(d_model, n_heads, ffn_dim) for _ in range(n_layers)
      ])

      self.norm = nn.LayerNorm(d_model)
      self.projection = nn.Linear(d_model, embed_dim)

      mask = torch.ones(max_seq_len, max_seq_len, dtype=torch.bool).triu(diagonal=1)
      self.register_buffer('causal_mask', mask)

    def forward(self, token_ids):
        B, T = token_ids.shape

        positions = torch.arange(T, device=token_ids.device).unsqueeze(0)

        x = self.token_embed(token_ids) + self.pos_embed(positions)

        mask = self.causal_mask[:T, :T] # mask and run through blocks
        for block in self.blocks:
            x = block(x, causal_mask=mask)

        x = self.norm(x)

        eos_positions = token_ids.argmax(dim=-1) # append [eos]
        text_features = x[torch.arange(B), eos_positions]

        text_features = self.projection(text_features)
        text_features = F.normalize(text_features, dim=-1)
        return text_features


class ImageEncoder(nn.Module):
  def __init__(self, img_size, patch_size, d_model, n_heads, n_layers, embed_dim, ffn_dim):
    super().__init__()

    self.patch_size = patch_size
    self.img_size = img_size
    self.n_patches = (img_size // patch_size) ** 2

    self.patch_embed = nn.Linear(patch_size*patch_size*3, d_model)
    self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
    self.pos_embed = nn.Embedding(self.n_patches+1, d_model)

    self.blocks = nn.ModuleList([
        TransformerBlock(d_model, n_heads, ffn_dim) for _ in range(n_layers)
    ])

    self.norm = nn.LayerNorm(d_model)

    self.projection = nn.Linear(d_model, embed_dim)

  def forward(self, x):
    B, _, H, W = x.shape
    x = x.reshape(B, 3, H//self.patch_size, self.patch_size, W//self.patch_size, self.patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5).reshape(B, self.n_patches, -1) # reshape to (B, n_patches, patch_size*patch_size*3)

    # get [cls] and prepend it to patch seq
    cls_tokens = self.cls_token.expand(B, -1, -1)
    x = torch.cat([cls_tokens, self.patch_embed(x)], dim=1)

    positions = torch.arange(self.n_patches+1, device=x.device)
    x = x + self.pos_embed(positions) # add positional embeddings

    for blocks in self.blocks: # run through transformer blocks
      x = blocks(x)

    x = self.norm(x)

    image_features = x[:,0] # [cls] token represents image
    image_features = self.projection(image_features)
    image_features = F.normalize(image_features, dim=1)
    return image_features
