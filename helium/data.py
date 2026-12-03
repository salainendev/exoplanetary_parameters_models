"""Validated data loading, target transforms and persisted preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

TARGETS = {"xuv": "XUVInt", "he": "Helium", "msw": "Msw", "h2a": "H2a"}
VELOCITY = np.linspace(-45.35, 45.35, 101)


def load_data(path):
    df = pd.read_parquet(Path(path)).reset_index(drop=True)
    required = {"V", "FullAbs", "FullAbs_fixed", "PName", *TARGETS.values()}
    if missing := required.difference(df.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    for name in TARGETS.values():
        df[name] = pd.to_numeric(df[name], errors="raise")
    for name in ("V", "FullAbs", "FullAbs_fixed"):
        if any(not np.isfinite(np.asarray(row)).all() for row in df[name]):
            raise ValueError(f"Non-finite values in {name}")
    if not np.isfinite(df[list(TARGETS.values())].to_numpy()).all():
        raise ValueError("Non-finite target values")
    if any(len(row) != 101 for row in df.FullAbs_fixed):
        raise ValueError("FullAbs_fixed must contain 101 points per profile")
    if any(
        len(x) != len(y) or len(x) < 2 or np.any(np.diff(x) <= 0)
        for x, y in zip(df.V, df.FullAbs, strict=True)
    ):
        raise ValueError("V must be increasing and match FullAbs")
    if not df.H2a.isin([0, 1]).all() or (df.Msw < 0).any():
        raise ValueError("H2a must be binary and Msw non-negative")
    return df


def target_values(df, target):
    values = df[[TARGETS[target]]].values.astype(np.float32)
    if target == "msw":
        values[:, 0] = np.log1p(values[:, 0])
    return values


def prepare_data(df, target, batch_size=64):
    """Recreate the full-grid target normalization used by the supplied checkpoints."""
    scaler = None
    x = np.stack(df.FullAbs_fixed.values).astype(np.float32, copy=False)
    y = target_values(df, target)
    split = int(0.8 * len(df))
    if target != "h2a":
        scaler = StandardScaler().fit(y)
        y = scaler.transform(y)
    train = DataLoader(
        TensorDataset(torch.from_numpy(x[:split]), torch.from_numpy(y[:split])),
        batch_size=batch_size,
        shuffle=True,
    )
    val = DataLoader(
        TensorDataset(torch.from_numpy(x[split:]), torch.from_numpy(y[split:])),
        batch_size=batch_size,
    )
    return train, val, scaler


def ranker_loaders(df, batch_size=128, seed=42):
    x = np.stack(df.FullAbs_fixed.values).astype(np.float32, copy=False)
    ab = df[["Helium", "XUVInt"]].values.astype(np.float32)
    train_idx, val_idx = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=seed
    )
    scaler = StandardScaler().fit(ab[train_idx])
    loaders = []
    for indices, shuffle in ((train_idx, True), (val_idx, False)):
        spectra = torch.tensor(x[indices], dtype=torch.float32)
        spectra = spectra / (spectra.abs().sum(dim=-1, keepdim=True) + 1e-8)
        params = torch.from_numpy(scaler.transform(ab[indices]))
        loaders.append(
            DataLoader(
                TensorDataset(spectra, params[:, 0], params[:, 1]),
                batch_size=batch_size,
                shuffle=shuffle,
            )
        )
    return *loaders, scaler
