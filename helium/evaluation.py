import random

import numpy as np
import torch


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    true, predicted = [], []
    for x, y in loader:
        true.append(y.numpy())
        predicted.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(true), np.concatenate(predicted)


def oracle_predictions(y_scaled, heads, scaler):
    if heads.ndim == 2:
        heads = heads[:, None, :]
    indices = ((heads - y_scaled[:, None, :]) ** 2).mean(axis=2).argmin(axis=1)
    predictions = heads[np.arange(len(heads)), indices]
    return (
        scaler.inverse_transform(y_scaled),
        scaler.inverse_transform(predictions),
        indices,
    )
