#!/usr/bin/env python3
"""Bearing RUL Predictor — Training Pipeline

Generates synthetic run-to-failure bearing data, extracts vibration features,
builds a health index, and trains RUL prediction models.

Pipeline:
    1. Generate synthetic bearing vibration data (4 bearings, ~984 snapshots)
    2. Extract time/frequency/envelope features from each snapshot
    3. Construct health index (HI) and RUL labels
    4. Train Random Forest baseline on hand-crafted features
    5. Train CNN-LSTM on feature sequences
    6. Evaluate and compare

Usage:
    cd bearing-rul-predictor
    python train.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from src.data.synthetic import generate_bearing_dataset, fault_frequencies, SHAFT_RPM
from src.features.extraction import extract_all_features
from src.models.rul_models import HealthIndexModel, CNNLSTM

OUTPUTS = PROJECT_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
MODELS = OUTPUTS / "models"

# Config
N_SNAPSHOTS = 984      # ~7 days at 10-min intervals (IMS-like)
SEQ_LEN = 30           # Window length for CNN-LSTM
N_EPOCHS = 80
BATCH_SIZE = 32
LR = 1e-3
PATIENCE = 15


def extract_features_dataset(dataset):
    """Extract features for all bearings across all snapshots."""
    fault_freqs = fault_frequencies(SHAFT_RPM)
    fs = dataset["fs"]
    n_snap = dataset["snapshots"].shape[0]
    n_bear = dataset["n_bearings"]

    all_features = {b: [] for b in range(n_bear)}

    for b in range(n_bear):
        print(f"    Bearing {b + 1}...")
        for i in range(n_snap):
            feat = extract_all_features(dataset["snapshots"][i, b], fs, fault_freqs)
            all_features[b].append(feat)
        all_features[b] = pd.DataFrame(all_features[b])

    return all_features


def compute_rul(severity, threshold=0.9):
    """Compute RUL (in snapshots remaining) from severity profile.

    RUL decreases linearly from max to 0 as the bearing approaches failure.
    Failure is defined as severity >= threshold.
    """
    n = len(severity)
    # Find failure point
    fail_idx = np.where(severity >= threshold)[0]
    fail_point = fail_idx[0] if len(fail_idx) > 0 else n - 1

    # RUL = snapshots remaining until failure
    rul = np.maximum(fail_point - np.arange(n), 0).astype(float)
    # Normalize to [0, 1]
    rul = rul / (fail_point + 1e-10)
    return rul, fail_point


def create_sequences(features, targets, seq_len):
    """Create sliding windows for sequential models."""
    X, y = [], []
    for i in range(seq_len, len(features)):
        X.append(features[i - seq_len:i])
        y.append(targets[i])
    return np.array(X), np.array(y)


def train_rf(X_train, y_train, X_test, y_test):
    """Train Random Forest baseline."""
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    rf = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_leaf=5,
                               random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_train)

    pred_train = rf.predict(X_tr)
    pred_test = rf.predict(X_te)

    return rf, scaler, pred_train, pred_test


def train_cnn_lstm(X_train_seq, y_train_seq, X_val_seq, y_val_seq, n_features):
    """Train CNN-LSTM model with early stopping."""
    model = CNNLSTM(n_features, hidden_dim=64, n_lstm_layers=2, dropout=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, N_EPOCHS, eta_min=1e-5)
    criterion = torch.nn.MSELoss()

    X_tr = torch.tensor(X_train_seq, dtype=torch.float32)
    y_tr = torch.tensor(y_train_seq, dtype=torch.float32).unsqueeze(1)
    X_va = torch.tensor(X_val_seq, dtype=torch.float32)
    y_va = torch.tensor(y_val_seq, dtype=torch.float32).unsqueeze(1)

    best_val = float("inf")
    best_state = None
    wait = 0
    losses = {"train": [], "val": []}

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        # Mini-batch training
        perm = torch.randperm(len(X_tr))
        epoch_loss = 0
        n_batches = 0
        for start in range(0, len(X_tr), BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            pred = model(X_tr[idx])
            loss = criterion(pred, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        scheduler.step()

        train_loss = epoch_loss / n_batches

        model.eval()
        with torch.no_grad():
            val_pred = model(X_va)
            val_loss = criterion(val_pred, y_va).item()

        losses["train"].append(train_loss)
        losses["val"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d}/{N_EPOCHS}: train={train_loss:.4f} val={val_loss:.4f}")

        if wait >= PATIENCE:
            print(f"    Early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return model, losses


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Bearing RUL Predictor — Training Pipeline")
    print("=" * 60)

    # ── Stage 1: Generate data ─────────────────────────────────
    print(f"\n[1/5] Generating synthetic bearing vibration data...")
    print(f"  4 bearings, {N_SNAPSHOTS} snapshots each (10-min intervals, ~7 days)")

    dataset = generate_bearing_dataset(n_bearings=4, n_snapshots_per_bearing=N_SNAPSHOTS)
    print(f"  Snapshot shape: {dataset['snapshots'].shape}")
    print(f"  Fault types: {dataset['fault_types']}")

    # ── Stage 2: Feature extraction ────────────────────────────
    print(f"\n[2/5] Extracting vibration features...")
    features = extract_features_dataset(dataset)

    for b in range(4):
        print(f"    Bearing {b + 1}: {features[b].shape[1]} features, "
              f"{features[b].shape[0]} snapshots")

    # ── Stage 3: Health Index & RUL labels ─────────────────────
    print(f"\n[3/5] Computing health index and RUL labels...")

    # Focus on failing bearings (0 and 2) for RUL prediction
    fail_bearings = [0, 2]

    rul_data = {}
    for b in fail_bearings:
        sev = dataset["severity"][:, b]
        rul, fail_pt = compute_rul(sev, threshold=0.9)
        rul_data[b] = {"rul": rul, "fail_point": fail_pt, "severity": sev}
        print(f"    Bearing {b + 1}: failure at snapshot {fail_pt} "
              f"(~{fail_pt * 10 / 60:.1f} hours)")

    # ── Stage 4: Train models ──────────────────────────────────
    print(f"\n[4/5] Training models...")

    # Combine failing bearings: use bearing 0 for train, bearing 2 for test
    train_b, test_b = 0, 2

    feat_train = features[train_b].values
    feat_test = features[test_b].values
    rul_train = rul_data[train_b]["rul"]
    rul_test = rul_data[test_b]["rul"]

    # Handle NaN/Inf
    feat_train = np.nan_to_num(feat_train, nan=0, posinf=0, neginf=0)
    feat_test = np.nan_to_num(feat_test, nan=0, posinf=0, neginf=0)

    # Scale features
    scaler = StandardScaler()
    feat_train_sc = scaler.fit_transform(feat_train)
    feat_test_sc = scaler.transform(feat_test)

    # 4a. Random Forest
    print(f"\n  --- Random Forest (hand-crafted features) ---")
    rf, _, rf_pred_train, rf_pred_test = train_rf(feat_train, rul_train, feat_test, rul_test)
    rf_rmse = np.sqrt(mean_squared_error(rul_test, rf_pred_test))
    rf_mae = mean_absolute_error(rul_test, rf_pred_test)
    print(f"    Test RMSE: {rf_rmse:.4f}, MAE: {rf_mae:.4f}")

    # 4b. CNN-LSTM (sequential)
    print(f"\n  --- CNN-LSTM (sequential, window={SEQ_LEN}) ---")
    X_train_seq, y_train_seq = create_sequences(feat_train_sc, rul_train, SEQ_LEN)
    X_test_seq, y_test_seq = create_sequences(feat_test_sc, rul_test, SEQ_LEN)

    # Val split from training
    n_val = len(X_train_seq) // 5
    X_val_seq = X_train_seq[-n_val:]
    y_val_seq = y_train_seq[-n_val:]
    X_train_seq_sub = X_train_seq[:-n_val]
    y_train_seq_sub = y_train_seq[:-n_val]

    cnn_model, cnn_losses = train_cnn_lstm(
        X_train_seq_sub, y_train_seq_sub, X_val_seq, y_val_seq, feat_train.shape[1]
    )

    cnn_model.eval()
    with torch.no_grad():
        cnn_pred_test = cnn_model(
            torch.tensor(X_test_seq, dtype=torch.float32)
        ).numpy().flatten()

    cnn_rmse = np.sqrt(mean_squared_error(y_test_seq, cnn_pred_test))
    cnn_mae = mean_absolute_error(y_test_seq, cnn_pred_test)
    print(f"    Test RMSE: {cnn_rmse:.4f}, MAE: {cnn_mae:.4f}")

    # ── Stage 5: Evaluate & plot ───────────────────────────────
    print(f"\n[5/5] Generating results...")

    results = {
        "Random Forest": {"rmse": rf_rmse, "mae": rf_mae},
        "CNN-LSTM": {"rmse": cnn_rmse, "mae": cnn_mae},
    }

    print(f"\n  {'Model':<18} {'RMSE':>8} {'MAE':>8}")
    print(f"  {'─' * 18} {'─' * 8} {'─' * 8}")
    for name, m in results.items():
        print(f"  {name:<18} {m['rmse']:>8.4f} {m['mae']:>8.4f}")

    improvement = (1 - cnn_rmse / rf_rmse) * 100
    print(f"\n  CNN-LSTM {'improves' if improvement > 0 else 'vs'} over RF: {improvement:+.1f}% RMSE")

    # ── Figures ────────────────────────────────────────────────

    # 1. Degradation overview: severity + key features
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    time_hrs = dataset["timestamps_min"] / 60

    ax = axes[0, 0]
    for b in range(4):
        label = f"Bearing {b + 1} ({dataset['fault_types'][b]})"
        style = "-" if b in fail_bearings else "--"
        ax.plot(time_hrs, dataset["severity"][:, b], style, lw=1.5, label=label)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Degradation Severity")
    ax.set_title("Bearing Degradation Profiles")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    for b in range(4):
        ax.plot(time_hrs, features[b]["rms"], lw=0.8, label=f"Bearing {b + 1}")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("RMS Vibration (g)")
    ax.set_title("RMS Vibration Over Life")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    for b in range(4):
        ax.plot(time_hrs, features[b]["kurtosis"], lw=0.8, label=f"Bearing {b + 1}")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Kurtosis")
    ax.set_title("Vibration Kurtosis (impulsiveness)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    for b in range(4):
        ax.plot(time_hrs, features[b]["envelope_rms"], lw=0.8, label=f"Bearing {b + 1}")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Envelope RMS")
    ax.set_title("Envelope Energy (fault indicator)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle("Bearing Degradation — Feature Trends", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIGURES / "degradation_features.png", dpi=150)
    plt.close()

    # 2. RUL predictions
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    t_test = time_hrs[SEQ_LEN:][:len(y_test_seq)]
    ax.plot(t_test, y_test_seq, "k-", lw=2, label="True RUL")
    ax.plot(time_hrs[:len(rf_pred_test)], rf_pred_test, "b--", lw=1.5,
            label=f"RF (RMSE={rf_rmse:.3f})", alpha=0.7)
    ax.plot(t_test, cnn_pred_test, "r-", lw=1.5,
            label=f"CNN-LSTM (RMSE={cnn_rmse:.3f})", alpha=0.7)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Normalized RUL")
    ax.set_title("RUL Prediction — Bearing 3 (test)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.scatter(y_test_seq, cnn_pred_test, alpha=0.3, s=10, c="steelblue", label="CNN-LSTM")
    ax.scatter(rul_test[:len(rf_pred_test)], rf_pred_test, alpha=0.3, s=10, c="orange", label="RF")
    lo, hi = 0, 1
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set_xlabel("True RUL")
    ax.set_ylabel("Predicted RUL")
    ax.set_title("Predicted vs True RUL")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES / "rul_predictions.png", dpi=150)
    plt.close()

    # 3. CNN-LSTM training loss
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(cnn_losses["train"], label="Train", lw=1.5)
    ax.plot(cnn_losses["val"], label="Validation", lw=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("CNN-LSTM Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES / "cnn_lstm_loss.png", dpi=150)
    plt.close()

    # 4. Feature importance (RF)
    fig, ax = plt.subplots(figsize=(10, 6))
    feat_names = features[0].columns.tolist()
    importances = rf.feature_importances_
    sorted_idx = np.argsort(importances)[-15:]
    ax.barh([feat_names[i] for i in sorted_idx], importances[sorted_idx], color="steelblue")
    ax.set_xlabel("Feature Importance")
    ax.set_title("Top 15 Features (Random Forest)")
    plt.tight_layout()
    plt.savefig(FIGURES / "feature_importance.png", dpi=150)
    plt.close()

    # Save
    with open(MODELS / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    torch.save({
        "model_state": cnn_model.state_dict(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "n_features": feat_train.shape[1],
        "seq_len": SEQ_LEN,
    }, MODELS / "cnn_lstm.pt")

    print(f"\n  Saved:")
    for p in [FIGURES / "degradation_features.png", FIGURES / "rul_predictions.png",
              FIGURES / "cnn_lstm_loss.png", FIGURES / "feature_importance.png",
              MODELS / "results.json", MODELS / "cnn_lstm.pt"]:
        print(f"    {p}")

    print(f"\nDone!")


if __name__ == "__main__":
    main()
