import torch
from torch import optim
from torch.utils.data import DataLoader

from model import CLIP
from model.encoders import ImageEncoder, TextEncoder
from data.dataset import COCOCaptionDataset, get_transform


# ============================================================
# Training loop
# ============================================================

def train(model, train_loader, val_loader, epochs=10, lr=1e-4, device="cpu"):
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):

        # ---- Train ----
        model.train()
        total_train_loss = 0.0
        n_batches = 0

        for batch_idx, (images, token_ids) in enumerate(train_loader):
            images    = images.to(device)
            token_ids = token_ids.to(device)

            optimizer.zero_grad()
            loss = model(images, token_ids)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            n_batches += 1

            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_train_loss = total_train_loss / max(n_batches, 1)

        # ---- Validate ----
        model.eval()
        total_val_loss = 0.0
        n_val_batches = 0

        with torch.no_grad():
            for images, token_ids in val_loader:
                images    = images.to(device)
                token_ids = token_ids.to(device)
                loss = model(images, token_ids)
                total_val_loss += loss.item()
                n_val_batches += 1

        avg_val_loss = total_val_loss / max(n_val_batches, 1)
        print(f"\nEpoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}\n")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    transform = get_transform()

    train_dataset = COCOCaptionDataset(
        image_dir="train2017",
        captions_file="annotations/captions_train2017.json",
        transform=transform
    )
    val_dataset = COCOCaptionDataset(
        image_dir="val2017",
        captions_file="annotations/captions_val2017.json",
        transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    print(f"Train size: {len(train_dataset):,} | Val size: {len(val_dataset):,}")

    img_encoder = ImageEncoder(
        img_size=224, patch_size=16, d_model=512,
        n_heads=8, n_layers=6, embed_dim=256, ffn_dim=2048
    )
    txt_encoder = TextEncoder(
        vocab_size=49408, max_seq_len=77, d_model=512,
        n_heads=8, n_layers=6, embed_dim=256, ffn_dim=2048
    )
    model = CLIP(img_encoder, txt_encoder).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,}")
    print(f"Expected initial loss: ~{torch.log(torch.tensor(64.0)):.4f}")

    train(model, train_loader, val_loader, epochs=10, lr=1e-4, device=device)
