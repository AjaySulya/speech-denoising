"""
model/denoise_model.py
Convolutional Denoising Autoencoder for spectrogram denoising.
Input/output shape: (batch, 1, N_FEATURES, FRAMES) = (B, 1, 257, 64)
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DeConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=4, stride=2, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DenoisingAutoEncoder(nn.Module):
    """
    Encoder: 257×64  → 64×16  (3 down-samples)
    Bottleneck: 1×1 Conv
    Decoder: mirrors encoder with skip connections (U-Net style)
    """

    def __init__(self):
        super().__init__()

        # ---- Encoder ----
        self.enc1 = ConvBlock(1, 32)                              # (B,32,257,64)
        self.enc2 = nn.Sequential(ConvBlock(32, 64), nn.MaxPool2d(2))    # (B,64,128,32)
        self.enc3 = nn.Sequential(ConvBlock(64, 128), nn.MaxPool2d(2))   # (B,128,64,16)
        self.enc4 = nn.Sequential(ConvBlock(128, 256), nn.MaxPool2d(2))  # (B,256,32,8)

        # ---- Bottleneck ----
        self.bottleneck = nn.Sequential(
            ConvBlock(256, 512),
            ConvBlock(512, 256),
        )

        # ---- Decoder (with skip connections) ----
        self.dec4 = DeConvBlock(256, 128)                         # (B,128,64,16)
        self.dec3 = DeConvBlock(128 + 128, 64)                   # (B,64,128,32)  skip from enc3
        self.dec2 = DeConvBlock(64 + 64, 32)                     # (B,32,256,64)  skip from enc2
        self.dec1 = ConvBlock(32 + 32, 16)                       # skip from enc1

        self.out_conv = nn.Conv2d(16, 1, kernel_size=1)          # (B,1,256,64)
        self.out_act  = nn.ReLU()                                 # spectrograms ≥ 0

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)          # (B,32,257,64)
        e2 = self.enc2(e1)         # (B,64,128,32)
        e3 = self.enc3(e2)         # (B,128,64,16)
        e4 = self.enc4(e3)         # (B,256,32,8)

        # Bottleneck
        b = self.bottleneck(e4)    # (B,256,32,8)

        # Decoder
        d4 = self.dec4(b)                                  # (B,128,64,16)
        d4 = _match_and_cat(d4, e3)                        # skip e3
        d3 = self.dec3(d4)                                 # (B,64,128,32)
        d3 = _match_and_cat(d3, e2)
        d2 = self.dec2(d3)                                 # (B,32,256,64)
        d2 = _match_and_cat(d2, e1)
        d1 = self.dec1(d2)                                 # (B,16,H,64)

        out = self.out_act(self.out_conv(d1))              # (B,1,H,64)

        # Crop/pad to exactly match input height (257)
        out = _resize_height(out, x.shape[2])
        return out


# ── helpers ──────────────────────────────────────────────────────────────────

def _match_and_cat(decoder_feat, skip_feat):
    """Crop decoder feature map height to match skip connection, then concat."""
    h = min(decoder_feat.shape[2], skip_feat.shape[2])
    w = min(decoder_feat.shape[3], skip_feat.shape[3])
    return torch.cat([decoder_feat[:, :, :h, :w], skip_feat[:, :, :h, :w]], dim=1)


def _resize_height(x, target_h):
    """Crop or zero-pad the height dimension to target_h."""
    h = x.shape[2]
    if h == target_h:
        return x
    if h > target_h:
        return x[:, :, :target_h, :]
    # pad
    pad = torch.zeros(x.shape[0], x.shape[1], target_h - h, x.shape[3],
                      device=x.device, dtype=x.dtype)
    return torch.cat([x, pad], dim=2)