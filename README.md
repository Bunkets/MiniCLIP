![image_125](https://github.com/user-attachments/assets/65e087fe-caf8-4f2e-a2ff-308c48b6bd4f)

# CLIP from Scratch

A lightweight implementation of OpenAI's [CLIP](https://arxiv.org/abs/2103.00020) (Contrastive Language-Image Pre-training) in PyTorch.

## Overview

CLIP learns visual concepts from natural language supervision by training an image encoder and text encoder jointly to predict which images and captions belong together. This repo implements both encoders from scratch and trains on COCO Captions.

**Architecture:**
- **Image Encoder** — Vision Transformer (ViT): patches images into tokens, runs them through transformer blocks, uses `[CLS]` token as image embedding
- **Text Encoder** — GPT-style transformer with causal masking, uses `[EOS]` token as text embedding
- **Loss** — Symmetric cross-entropy over the cosine similarity matrix (NT-Xent), with a learnable temperature parameter

## Project Structure

```
├── model/
│   ├── attention.py     # MultiHeadSelfAttention, TransformerBlock
│   ├── encoders.py      # ImageEncoder, TextEncoder
│   ├── clip.py          # CLIP (combines encoders + loss)
│   └── loss.py          # CLIPLoss
├── data/
│   └── dataset.py       # COCOCaptionDataset, get_transform
├── train.py             # Training loop and entry point
├── sanity_check.py      # Quick checks for each component
└── scripts/
    └── download_data.sh # Downloads COCO 2017
```

## Quickstart

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Download COCO data (~20GB):**
```bash
bash scripts/download_data.sh
```

**Train:**
```bash
python train.py
```

**Verify components work:**
```bash
python sanity_check.py
```

## Model Config

Default hyperparameters match a small CLIP variant:

| Hyperparameter | Value |
|---|---|
| Image size | 224×224 |
| Patch size | 16×16 |
| d_model | 512 |
| Attention heads | 8 |
| Transformer layers | 6 |
| FFN dim | 2048 |
| Embed dim | 256 |
| Vocab size | 49,408 |
| Max seq len | 77 |

## Reference

Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020), 2021.

