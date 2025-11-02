# src/explain.py
"""
Simple Grad-CAM style explanation for 2D CNN over mel spectrograms.
This hooks into the last conv layer of AudioCNN and computes gradient-weighted activation maps.
Saves overlay heatmaps (requires matplotlib).
"""
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def grad_cam(model, input_tensor, target_class=None, device='cpu', last_conv_name='conv4'):
    """
    input_tensor: torch.tensor (1,1,n_mels,time)
    model: nn.Module
    returns: heatmap of shape (n_mels, time)
    """
    model.eval()
    input_tensor = input_tensor.to(device)
    # find module
    target_module = dict(model.named_modules())[last_conv_name]
    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output.detach())

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fh = target_module.register_forward_hook(forward_hook)
    bh = target_module.register_backward_hook(backward_hook)

    logits = model(input_tensor)
    if target_class is None:
        target_score = logits.squeeze()
    else:
        target_score = logits[:, target_class].squeeze()

    model.zero_grad()
    target_score.backward(retain_graph=True)

    fh.remove(); bh.remove()

    act = activations[0].cpu().numpy()[0]         # (C, H, W)
    grad = gradients[0].cpu().numpy()[0]          # (C, H, W)
    weights = np.mean(grad, axis=(1,2))           # (C,)
    cam = np.zeros(act.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * act[i, :, :]
    # relu
    cam = np.maximum(cam, 0)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-9)
    return cam  # (H, W)

def save_cam_overlay(mel, cam, out_path):
    """
    mel: np array (n_mels, time)
    cam: np array (n_mels, time) normalized [0,1]
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 4))
    plt.imshow(mel, origin='lower', aspect='auto')
    plt.imshow(cam, origin='lower', aspect='auto', cmap='jet', alpha=0.5)
    plt.colorbar(label='Grad-CAM importance')
    plt.title("Mel spectrogram with Grad-CAM overlay")
    plt.xlabel("Time frames"); plt.ylabel("Mel bins")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
