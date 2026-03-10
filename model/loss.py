import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(2.6593)) # paper uses log

    def forward(self, image_embeds, text_embeds):
        N = image_embeds.shape[0]

        tau = torch.exp(self.log_tau)

        # similarity matrix
        logits = torch.matmul(image_embeds, text_embeds.T) * tau

        labels = torch.arange(N, device=image_embeds.device) # labels - correct pairings are on diagonals of matrix

        loss_i = F.cross_entropy(logits, labels)
        loss_t = F.cross_entropy(logits.T, labels)

        loss = 0.5 * (loss_i + loss_t)
        return loss
