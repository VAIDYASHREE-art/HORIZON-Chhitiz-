# src/models/cnn_audio.py
"""
PyTorch CNN for mel-spectrogram classification.
Input: (batch, 1, n_mels, time_frames)
Output: sigmoid probability for binary classification
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(in_ch, out_ch, kernel=(3,3), pool=(2,2), dropout=0.1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=(kernel[0]//2, kernel[1]//2)),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, kernel_size=kernel, padding=(kernel[0]//2, kernel[1]//2)),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=pool),
        nn.Dropout(dropout)
    )

class AudioCNN(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        self.conv1 = conv_block(in_ch=in_channels, out_ch=32, dropout=0.1)
        self.conv2 = conv_block(in_ch=32, out_ch=64, dropout=0.15)
        self.conv3 = conv_block(in_ch=64, out_ch=128, dropout=0.2)
        self.conv4 = conv_block(in_ch=128, out_ch=256, dropout=0.25)
        # adaptive pooling to a fixed-size vector
        self.global_pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, 1)  # binary output (logit)

    def forward(self, x):
        # x: (B,1,n_mels,time)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.global_pool(x)  # (B,256,1,1)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)  # logits
        return x.squeeze(1)
