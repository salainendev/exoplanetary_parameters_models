"""Optional training of the eight parameter networks and the independent ranker."""

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from .augmentation import (
    SpectrumParamContrastiveLoss,
    augment_spectrum_noise_and_sharpen,
    oracle_loss,
    ranker_pairs,
)
from .data import prepare_data, ranker_loaders
from .evaluation import oracle_predictions, predict_loader, set_seed
from .models import build_model


@torch.no_grad()
def ranker_gap(model, loader, scaler, device):
    """Mean validation cosine similarity for true pairs minus that for negatives."""
    model.eval()
    differences = []
    for spectra, a, b in loader:
        spectra, a, b = spectra.to(device), a.to(device), b.to(device)
        (a, b), (a_neg, b_neg) = ranker_pairs(a, b, scaler)
        z_spec, z_pos, _, _ = model(spectra, a, b)
        _, z_neg, _, _ = model(spectra, a_neg, b_neg)
        differences.append(
            F.cosine_similarity(z_spec, z_pos) - F.cosine_similarity(z_spec, z_neg)
        )
    return torch.cat(differences).mean().item()


def optimizer_for(model, target, family, encoder_lr=0.0005):
    if family == "conv" or target == "h2a":
        return torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=0.001 if target == "h2a" else 0.0001,
            weight_decay=0.01,
        )
    if target == "msw":
        groups = [
            {"params": model.head.parameters(), "lr": 0.001},
            {
                "params": [p for p in model.encoder.parameters() if p.requires_grad],
                "lr": 0.0005,
            },
        ]
    else:
        if not np.isfinite(encoder_lr) or encoder_lr <= 0:
            raise ValueError(
                "Full Chronos fine-tuning requires a positive finite encoder_lr"
            )
        groups = [
            {"params": model.encoder.parameters(), "lr": encoder_lr},
            {"params": model.shared_features.parameters(), "lr": 0.001},
            {"params": model.pred_heads.parameters(), "lr": 0.001},
        ]
    return torch.optim.AdamW(groups, weight_decay=0.01)


def train(
    df,
    target,
    family,
    output,
    device="cpu",
    epochs=None,
    batch_size=None,
    seed=42,
    encoder_lr=0.0005,
):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Checkpoint already exists: {output}")
    set_seed(seed)
    if epochs is None:
        epochs = 200 if target == "ranker" else 100 if target == "h2a" else 70
    if epochs < 1:
        raise ValueError("epochs must be positive")
    model = build_model(target, family, device, pretrained=True)
    if target == "ranker":
        train_loader, val_loader, scaler = ranker_loaders(df, batch_size or 128, seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
        contrastive = SpectrumParamContrastiveLoss(margin=0.2)
    else:
        train_loader, val_loader, scaler = prepare_data(df, target, batch_size or 64)
        optimizer = optimizer_for(model, target, family, encoder_lr)
    maximize = target in {"ranker", "h2a"}
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max" if maximize else "min",
        factor=0.5,
        patience=5 if target == "msw" and family == "transformer" else 10,
        min_lr=1e-6 if target == "msw" and family == "transformer" else 0,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    best = -np.inf if maximize else np.inf
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            x, y = batch[0].to(device), batch[1].to(device)
            if target == "ranker":
                x = augment_spectrum_noise_and_sharpen(x)
                (a, b), (an, bn) = ranker_pairs(
                    y, batch[2].to(device), scaler, augment=True
                )
                zs, zp, _, _ = model(x, a, b)
                _, zn, _, _ = model(x, an, bn)
                loss = contrastive(zs, zp, zn)
            elif target == "h2a":
                x = augment_spectrum_noise_and_sharpen(x)
                loss = F.binary_cross_entropy(model(x).reshape(-1, 1), y)
            elif target in {"xuv", "he"}:
                if torch.rand(1) < 0.8:
                    x = augment_spectrum_noise_and_sharpen(x)
                heads = model(x)
                loss = oracle_loss(heads, y)
            else:
                loss = F.mse_loss(model(x).reshape_as(y), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}")
            optimizer.zero_grad()
            loss.backward()
            if target in {"ranker", "xuv", "he"}:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if target == "ranker":
            score = ranker_gap(model, val_loader, scaler, device)
            schedule_score = score
        else:
            true, predicted = predict_loader(model, val_loader, device)
            if target == "h2a":
                score = roc_auc_score(true, predicted)
                schedule_score = score
            else:
                actual, best_pred, _ = oracle_predictions(true, predicted, scaler)
                score = float(
                    np.mean(np.abs((actual - best_pred) / (np.abs(actual) + 1e-7)))
                    * 100
                )
                if predicted.ndim == 2:
                    predicted = predicted[:, None, :]
                schedule_score = float(
                    ((predicted - true[:, None, :]) ** 2).mean(2).min(1).mean()
                )
        if target != "h2a":
            scheduler.step(schedule_score)
        improved = score > best if maximize else score < best
        if improved:
            best = score
            torch.save(
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                output,
            )
            print(
                f"Epoch {epoch + 1}: best validation score {best:.5g}, saved {output.name}"
            )
    return best
