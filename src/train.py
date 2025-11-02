# src/train.py
"""
Training loop for AudioCNN using PyTorch. Save best model by validation AUC.
Usage:
    python src/train.py --manifest data/processed/manifest_mel.csv --epochs 30 --batch 8
"""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from torch import optim
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score
from src.models.cnn_audio import AudioCNN
from src.audio.dataset import get_dataloader, MelDataset
import pandas as pd
import random

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def evaluate_model(model, device, dataloader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            probs = torch.sigmoid(logits)
            ys.append(y.cpu().numpy())
            ps.append(probs.cpu().numpy())
    y_true = np.concatenate(ys).ravel()
    y_score = np.concatenate(ps).ravel()
    # metrics
    try:
        auc = roc_auc_score(y_true, y_score)
    except Exception:
        auc = float('nan')
    preds = (y_score >= 0.5).astype(int)
    f1 = f1_score(y_true, preds)
    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds)
    rec = recall_score(y_true, preds)
    return {"auc": auc, "f1": f1, "acc": acc, "precision": prec, "recall": rec}

def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    print("Device:", device)

    df = pd.read_csv(args.manifest)
    # stratified split by label
    train_df, val_df = train_test_split(df, test_size=args.val_size, stratify=df['label'], random_state=args.seed)
    train_manifest = Path("data/processed/train_manifest.csv")
    val_manifest = Path("data/processed/val_manifest.csv")
    train_df.to_csv(train_manifest, index=False)
    val_df.to_csv(val_manifest, index=False)

    train_loader = get_dataloader(str(train_manifest), batch_size=args.batch, shuffle=True, num_workers=args.workers)
    val_loader = get_dataloader(str(val_manifest), batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = AudioCNN(in_channels=1).to(device)

    # handle class imbalance: compute pos_weight for BCEWithLogitsLoss (pos_weight = N_neg/N_pos)
    pos = df['label'].sum()
    neg = len(df) - pos
    if pos == 0:
        pos_weight = 1.0
    else:
        pos_weight = max(1.0, neg / (pos + 1e-9))
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight).to(device))
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)

    best_auc = -1.0
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_loss = float(np.mean(epoch_losses))
        val_metrics = evaluate_model(model, device, val_loader)
        scheduler.step(val_metrics['auc'] if not np.isnan(val_metrics['auc']) else 0.0)

        print(f"Epoch {epoch}/{args.epochs} | train_loss={avg_loss:.4f} | val_auc={val_metrics['auc']:.4f} | val_f1={val_metrics['f1']:.4f}")

        # save best
        if not np.isnan(val_metrics['auc']) and val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            ckpt_path = checkpoint_dir / f"best_model_epoch{epoch}_auc{best_auc:.4f}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'auc': best_auc
            }, str(ckpt_path))
            print("Saved checkpoint:", ckpt_path)

    print("Training complete. Best val AUC:", best_auc)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, default="data/processed/manifest_mel.csv")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val_size", type=float, default=0.2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--checkpoint_dir", type=str, default="models")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_cuda", action='store_true')
    args = p.parse_args()
    train(args)
