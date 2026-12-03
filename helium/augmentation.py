"""Spectrum and parameter augmentations, oracle and contrastive losses."""

import torch
from torch import nn
from torch.nn import functional as F


def sharpen_spectrum(signal, amount=0.5, kernel_size=3):
    original_shape = signal.shape
    if signal.dim() == 1:
        signal = signal.unsqueeze(0)
    signal_unsqueezed = signal.unsqueeze(1)
    blur = torch.nn.functional.avg_pool1d(
        signal_unsqueezed, kernel_size, stride=1, padding=kernel_size // 2
    ).squeeze(1)
    sharpened = signal + amount * (signal - blur)
    if len(original_shape) == 1:
        sharpened = sharpened.squeeze(0)
    return sharpened


def sharpen_spectrum_adaptive(signal, max_amount=0.5):
    max_val = signal.max(dim=-1, keepdim=True)[0]
    mean_val = signal.abs().mean(dim=-1, keepdim=True)
    sharpness_ratio = max_val / (mean_val + 1e-08)
    amount = sharpness_ratio / sharpness_ratio.max().clamp_min(1e-8) * max_amount
    amount = amount.clamp(0.1, max_amount)
    return sharpen_spectrum(signal, amount=amount.mean().item(), kernel_size=3)


def add_realistic_noise(signal, snr_db=40):
    signal_power = (signal**2).mean(dim=-1, keepdim=True)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise_std = torch.sqrt(noise_power)
    return signal + noise_std * torch.randn_like(signal)


def augment_spectrum_noise_and_sharpen(
    S, snr_db=40, sharpen_prob=0.5, sharpen_amount=0.5, scale_range=(0.95, 1.05)
):
    B = len(S)
    device = S.device
    S_aug = S.clone()
    S_aug = add_realistic_noise(S_aug, snr_db=snr_db)
    if torch.rand(1) < sharpen_prob:
        S_aug = sharpen_spectrum_adaptive(S_aug, max_amount=sharpen_amount)
    scale = scale_range[0] + torch.rand(B, 1, device=device) * (
        scale_range[1] - scale_range[0]
    )
    S_aug = S_aug * scale
    return S_aug


def ranker_pairs(helium, flux, scaler, *, augment=False):
    """Return positive and farthest negative pairs in the ranker's input units."""
    if len(helium) < 2:
        raise ValueError("Choosing a negative pair requires at least two profiles")
    scaled = torch.stack((helium, flux), dim=1)
    mean, scale = scaled.new_tensor(scaler.mean_), scaled.new_tensor(scaler.scale_)
    physical = scaled * scale + mean
    if augment:
        physical = physical * (1 + 0.1 * torch.randn_like(physical))
        scaled = (physical - mean) / scale

    span = physical.amax(dim=0) - physical.amin(dim=0)
    unit = (physical - physical.amin(dim=0)) / span.clamp_min(1e-8)
    distance = torch.cdist(unit, unit, p=1)
    product = physical[:, 0] * physical[:, 1]
    delta = (product[:, None] - product[None, :]).abs()
    distance *= 0.7 + 0.3 * delta / (product.max() - product.min()).clamp_min(1e-8)
    negative = distance.fill_diagonal_(-torch.inf).argmax(dim=1)
    return scaled.unbind(dim=1), scaled[negative].unbind(dim=1)


def oracle_loss(preds, targets, reduction="mean"):
    loss_per_head = F.mse_loss(
        preds, targets.unsqueeze(1).expand_as(preds), reduction="none"
    )
    loss_per_head = loss_per_head.mean(dim=2)
    min_loss = loss_per_head.min(dim=1)[0]
    return min_loss.mean() if reduction == "mean" else min_loss.sum()


class SpectrumParamContrastiveLoss(nn.Module):
    def __init__(self, margin=0.2, pos_weight=1.0, neg_weight=1.0):
        super().__init__()
        self.margin = margin
        self.pos_weight = pos_weight
        self.neg_weight = neg_weight

    def forward(self, z_anchor: torch.Tensor, z_pos: torch.Tensor, z_neg: torch.Tensor):
        z_anchor = F.normalize(z_anchor, p=2, dim=1)
        z_pos = F.normalize(z_pos, p=2, dim=1)
        z_neg = F.normalize(z_neg, p=2, dim=1)
        cos_pos = F.cosine_similarity(z_anchor, z_pos, dim=1)
        cos_neg = F.cosine_similarity(z_anchor, z_neg, dim=1)
        loss_pos = 1.0 - cos_pos
        loss_neg = F.relu(cos_neg - self.margin)
        loss = self.pos_weight * loss_pos + self.neg_weight * loss_neg
        return loss.mean()
