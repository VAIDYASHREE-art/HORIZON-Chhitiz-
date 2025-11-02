# src/audio/augment.py
"""
Simple on-the-fly augmentations for training (numpy arrays -> numpy arrays).
We apply: gaussian noise, time-stretch, pitch-shift (librosa), and SpecAugment (frequency/time masks on mel).
"""
import numpy as np
import librosa
import random

def add_noise(y, snr_db=20):
    rms = np.sqrt(np.mean(y**2))
    snr = 10 ** (snr_db / 20.0)
    noise_rms = rms / snr
    noise = np.random.normal(0, noise_rms, y.shape)
    return y + noise

def time_stretch(y, rate=1.0):
    # librosa.effects.time_stretch expects float32
    if rate == 1.0:
        return y
    return librosa.effects.time_stretch(y.astype(np.float32), rate)

def pitch_shift(y, sr=16000, n_steps=0):
    if n_steps == 0:
        return y
    return librosa.effects.pitch_shift(y.astype(np.float32), sr, n_steps)

def spec_augment(mel, time_mask_num=2, time_mask_max=30, freq_mask_num=2, freq_mask_max=10):
    """
    mel: np array (n_mels, time)
    Returns augmented mel
    """
    mel = mel.copy()
    n_mels, n_time = mel.shape
    for _ in range(time_mask_num):
        t = np.random.randint(0, time_mask_max)
        t0 = np.random.randint(0, max(1, n_time - t))
        mel[:, t0:t0+t] = 0
    for _ in range(freq_mask_num):
        f = np.random.randint(0, freq_mask_max)
        f0 = np.random.randint(0, max(1, n_mels - f))
        mel[f0:f0+f, :] = 0
    return mel

def augment_audio_wave(y, sr=16000, prob=0.5):
    y2 = y.copy()
    if random.random() < prob:
        y2 = add_noise(y2, snr_db=random.uniform(10, 30))
    # time stretch sometimes unstable for short clips; careful
    if random.random() < prob:
        rate = random.uniform(0.9, 1.1)
        try:
            y2 = time_stretch(y2, rate)
        except Exception:
            pass
    if random.random() < prob:
        n_steps = random.choice([-1, 0, 1])
        if n_steps != 0:
            try:
                y2 = pitch_shift(y2, sr=sr, n_steps=n_steps)
            except Exception:
                pass
    return y2
