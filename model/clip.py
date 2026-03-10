import torch.nn as nn

from .encoders import ImageEncoder, TextEncoder
from .loss import CLIPLoss


class CLIP(nn.Module):
  def __init__(self, image_encoder, text_encoder):
    super().__init__()
    self.image_encoder = image_encoder
    self.text_encoder = text_encoder
    self.loss_fn = CLIPLoss()

  def forward(self, images, token_ids):
    image_embeds = self.image_encoder(images)
    text_embeds = self.text_encoder(token_ids)
    loss = self.loss_fn(image_embeds, text_embeds)
    return loss
