# Bearing Degradation & RUL Predictor

Remaining useful life prediction for rolling element bearings from vibration signals. Combines classical signal processing (FFT, envelope analysis via Hilbert transform) with deep learning (1D-CNN + LSTM) to predict time-to-failure.

## Results

| Model | RMSE | MAE |
|-------|------|-----|
| Random Forest (27 hand-crafted features) | 0.154 | 0.128 |
| **CNN-LSTM (sequential, 30-step window)** | **0.149** | **0.127** |

CNN-LSTM improves over RF by 3.4% — modest gain because domain-informed features are already strong.

![Degradation Features](outputs/figures/degradation_features.png)
*Top-left: degradation severity profiles (bearings 1&3 fail, 2&4 survive). Other panels: RMS, kurtosis, and envelope energy track degradation progression.*

![RUL Predictions](outputs/figures/rul_predictions.png)
*Left: RUL prediction over bearing life. Right: predicted vs true RUL scatter.*

![Feature Importance](outputs/figures/feature_importance.png)
*Top 15 features by Random Forest importance — envelope and spectral features dominate*

## Approach

### Signal Processing Pipeline (27 features per snapshot)

**Time domain (11):** RMS, peak, crest factor, kurtosis, skewness, peak-to-peak, shape factor, impulse factor, clearance factor, std, mean absolute value

**Frequency domain (8):** Dominant frequency/amplitude, spectral centroid, spectral spread, spectral kurtosis, band energies (low/mid/high)

**Envelope analysis (8):** Hilbert transform → bandpass (1-8 kHz) → envelope. RMS, peak, kurtosis, plus amplitudes at bearing fault frequencies (BPFO, BPFI, BSF, FTF computed from bearing geometry)

### Bearing Physics

Fault frequencies computed from bearing geometry (6205-2RS):
- **BPFO** (Ball Pass Frequency Outer): outer race defect
- **BPFI** (Ball Pass Frequency Inner): inner race defect
- **BSF** (Ball Spin Frequency): rolling element defect
- **FTF** (Fundamental Train Frequency): cage defect

These physics-based features are what make the model interpretable — a spike at BPFO tells you the outer race is degrading.

### Models

- **Random Forest:** 200 estimators on 27 features. Strong baseline because the features are physics-informed.
- **CNN-LSTM:** 1D-CNN (32→64 filters) for local pattern extraction → 2-layer LSTM (64 hidden) for temporal dynamics. Processes 30-step windows (5 hours of monitoring history).

## Data

Physics-based synthetic vibration data following the NASA IMS dataset structure:
- 4 bearings (2 failing, 2 healthy), 984 snapshots each
- 20 kHz sampling, 1-second snapshots every 10 minutes (~7 days)
- Degradation model: healthy phase → gradual onset → exponential acceleration
- Fault harmonics, amplitude modulation, impulse spikes at advanced stages

## Project Structure

```
src/
  data/synthetic.py          # Physics-based vibration generator (fault frequencies, degradation curves)
  features/extraction.py     # Time/frequency/envelope feature extraction
  models/rul_models.py       # HealthIndex, CNNLSTM architecture
train.py                     # End-to-end training pipeline
outputs/
  figures/                   # Degradation trends, RUL predictions, feature importance
  models/                    # CNN-LSTM checkpoint, results JSON
```

## Quick Start

```bash
pip install -r requirements.txt
python train.py
```

## Tech Stack

- **PyTorch** — CNN-LSTM architecture
- **SciPy** — signal processing (FFT, Hilbert transform, Butterworth filters)
- **scikit-learn** — Random Forest, StandardScaler

## Part of the Physical AI Portfolio

This is Project 6 of a 7-project portfolio proving physics-informed AI skills across thermal systems, energy, structural mechanics, HVAC, pipe networks, rotating machinery, and CFD.
