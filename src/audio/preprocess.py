# src/audio/preprocess.py
"""
Utilities: load audio, trim/pad to fixed length, compute log-mel spectrogram, save as .npy
Usage:
    from src.audio.preprocess import process_file_to_npy
    process_file_to_npy("data/raw/audio/xyz.wav", "data/processed/mel_specs/xyz.npy")
"""
import os
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf

SR = 16000
TARGET_SECONDS = 15       # change to 30 if you want longer inputs (adjust memory)
N_MELS = 128
HOP_LENGTH = 160          # 10 ms hop @16k
N_FFT = 400               # 25 ms window @16k

def load_and_fix_length(path, sr=SR, target_secs=TARGET_SECONDS):
    y, _ = librosa.load(path, sr=sr, mono=True)
    target_len = sr * target_secs
    if len(y) > target_len:
        y = y[:target_len]
    elif len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    return y

def compute_log_mel(y, sr=SR, n_mels=N_MELS, hop_length=HOP_LENGTH, n_fft=N_FFT):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft,
                                         hop_length=hop_length, n_mels=n_mels, power=2.0)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32)

def process_file_to_npy(in_path, out_path, sr=SR, target_secs=TARGET_SECONDS):
    """
    Loads audio, fixes length, computes log-mel, normalizes per-sample, saves .npy
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y = load_and_fix_length(in_path, sr=sr, target_secs=target_secs)
    mel = compute_log_mel(y, sr=sr)
    # per-sample standardization
    mel = (mel - mel.mean()) / (mel.std() + 1e-9)
    np.save(out_path, mel)
    return out_path

def batch_process_manifest(manifest_csv, audio_root="data/raw/audio", out_dir="data/processed/mel_specs"):
    """
    manifest_csv: CSV with at least column 'audio_path' (relative to audio_root or absolute).
    Saves npy files and returns updated manifest with 'npy_path'
    """
    import pandas as pd
    df = pd.read_csv(manifest_csv)
    npy_paths = []
    for idx, row in df.iterrows():
        ap = row['audio_path']
        in_path = Path(ap) if Path(ap).exists() else Path(audio_root) / ap
        out_path = Path(out_dir) / (Path(in_path).stem + ".npy")
        process_file_to_npy(str(in_path), str(out_path))
        npy_paths.append(str(out_path))
    df['npy_path'] = npy_paths
    out_manifest = Path(manifest_csv).replace(".csv", "_with_npy.csv")
    df.to_csv(out_manifest, index=False)
    return out_manifest

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, help="CSV manifest with column 'audio_path'")
    p.add_argument("--audio-root", default="data/raw/audio")
    p.add_argument("--out-dir", default="data/processed/mel_specs")
    args = p.parse_args()
    print("Processing manifest:", args.manifest)
    out = batch_process_manifest(args.manifest, audio_root=args.audio_root, out_dir=args.out_dir)
    print("Wrote manifest with npy paths to:", out)
