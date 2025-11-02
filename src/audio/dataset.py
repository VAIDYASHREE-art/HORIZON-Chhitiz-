# src/audio/dataset.py
"""
PyTorch Dataset that loads saved .npy mel spectrograms and binary labels.
Assumes manifest CSV has columns: npy_path,label (0/1)
"""
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path

class MelDataset(Dataset):
    def __init__(self, manifest_csv, transform=None, dtype=torch.float32):
        df = pd.read_csv(manifest_csv)
        if 'npy_path' not in df.columns:
            raise ValueError("manifest must have 'npy_path' column")
        self.paths = df['npy_path'].values
        if 'label' in df.columns:
            self.labels = df['label'].astype(int).values
        elif 'label_binary' in df.columns:
            self.labels = df['label_binary'].astype(int).values
        else:
            self.labels = None
        self.transform = transform
        self.dtype = dtype

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        mel = np.load(p)   # shape (n_mels, time)
        # ensure fixed shape: convert to float32
        mel = mel.astype(np.float32)
        # add channel dim
        mel = np.expand_dims(mel, axis=0)  # (1, n_mels, time)
        if self.transform:
            mel = self.transform(mel)
        mel = torch.tensor(mel, dtype=self.dtype)
        if self.labels is None:
            return mel, -1
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return mel, label

def get_dataloader(manifest_csv, batch_size=8, shuffle=True, num_workers=2, transform=None):
    ds = MelDataset(manifest_csv, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)
