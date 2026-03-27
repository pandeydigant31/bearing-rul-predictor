"""Synthetic bearing vibration data generator.

Generates realistic run-to-failure bearing vibration data following
the NASA IMS dataset structure. The degradation follows a bathtub curve:
    - Phase 1 (healthy): steady-state, low vibration
    - Phase 2 (degradation onset): gradual increase in fault harmonics
    - Phase 3 (accelerated degradation): exponential growth in vibration energy

Physics-based: models bearing fault frequencies (BPFO, BPFI, BSF, FTF)
and superimposes them with increasing amplitude as degradation progresses.
"""

import numpy as np
from pathlib import Path


# ── Bearing geometry (6205-2RS, common industrial bearing) ────
N_BALLS = 9
BALL_DIA_MM = 7.938
PITCH_DIA_MM = 38.5
CONTACT_ANGLE_DEG = 0.0
SHAFT_RPM = 2000.0  # Operating speed

# Characteristic fault frequencies (multiples of shaft frequency)
def fault_frequencies(rpm, n_balls=N_BALLS, d=BALL_DIA_MM, D=PITCH_DIA_MM,
                      alpha=np.radians(CONTACT_ANGLE_DEG)):
    """Compute bearing characteristic defect frequencies (Hz)."""
    f_shaft = rpm / 60.0
    ratio = d / D * np.cos(alpha)
    return {
        "shaft": f_shaft,
        "BPFO": n_balls / 2 * f_shaft * (1 - ratio),    # Ball Pass Freq Outer
        "BPFI": n_balls / 2 * f_shaft * (1 + ratio),    # Ball Pass Freq Inner
        "BSF": D / (2 * d) * f_shaft * (1 - ratio**2),  # Ball Spin Freq
        "FTF": f_shaft / 2 * (1 - ratio),                # Cage (Fund Train) Freq
    }


def degradation_profile(n_snapshots, healthy_frac=0.5, onset_frac=0.3):
    """Generate a degradation severity curve [0, 1] over the bearing life.

    Returns array of shape (n_snapshots,) where:
        0.0 = perfectly healthy
        1.0 = end-of-life failure
    """
    n = n_snapshots
    n_healthy = int(n * healthy_frac)
    n_onset = int(n * onset_frac)
    n_accel = n - n_healthy - n_onset

    # Phase 1: constant low level
    phase1 = np.full(n_healthy, 0.0)

    # Phase 2: gradual linear ramp
    phase2 = np.linspace(0.0, 0.3, n_onset)

    # Phase 3: exponential ramp to failure
    t = np.linspace(0, 1, n_accel)
    phase3 = 0.3 + 0.7 * (np.exp(3 * t) - 1) / (np.exp(3) - 1)

    return np.concatenate([phase1, phase2, phase3])


def generate_vibration_snapshot(severity, fault_freqs, fs=20480, duration=1.0,
                                noise_level=0.05, fault_type="outer_race"):
    """Generate a single vibration snapshot (1 second of data).

    Args:
        severity: degradation level [0, 1]
        fault_freqs: dict from fault_frequencies()
        fs: sampling rate (Hz) — IMS uses 20 kHz
        duration: snapshot duration (seconds)
        noise_level: baseline noise RMS (g)
        fault_type: which fault to simulate

    Returns:
        1D array of vibration amplitude (g)
    """
    t = np.arange(int(fs * duration)) / fs

    # Baseline: shaft harmonics + random noise
    f_shaft = fault_freqs["shaft"]
    signal = 0.1 * np.sin(2 * np.pi * f_shaft * t)
    signal += 0.05 * np.sin(2 * np.pi * 2 * f_shaft * t)
    signal += noise_level * np.random.randn(len(t))

    # Add fault harmonics with amplitude proportional to severity
    if fault_type == "outer_race":
        f_fault = fault_freqs["BPFO"]
    elif fault_type == "inner_race":
        f_fault = fault_freqs["BPFI"]
    elif fault_type == "ball":
        f_fault = fault_freqs["BSF"]
    else:
        f_fault = fault_freqs["BPFO"]

    # Fault signal: modulated impulses at fault frequency
    # Amplitude grows with severity, harmonics appear progressively
    for harmonic in range(1, 5):
        amp = severity * (0.3 / harmonic) * (1 + 2 * severity)
        # Add amplitude modulation (realistic — fault impulses are modulated by shaft rotation)
        modulation = 1.0 + 0.3 * severity * np.sin(2 * np.pi * f_shaft * t)
        signal += amp * modulation * np.sin(2 * np.pi * harmonic * f_fault * t
                                            + np.random.uniform(0, 2 * np.pi))

    # Broadband noise increases with degradation
    signal += severity * 0.5 * np.random.randn(len(t))

    # Impulse-like spikes at advanced degradation (metal-on-metal contact)
    if severity > 0.5:
        n_impulses = int(f_fault * duration)
        impulse_times = np.linspace(0, duration, n_impulses, endpoint=False)
        impulse_times += np.random.randn(n_impulses) * 0.0001  # jitter
        for t_imp in impulse_times:
            idx = int(t_imp * fs)
            if 0 <= idx < len(signal):
                width = int(0.001 * fs)  # 1ms impulse
                pulse = severity * 2.0 * np.exp(-np.arange(width) / (width / 5))
                end = min(idx + width, len(signal))
                signal[idx:end] += pulse[:end - idx]

    return signal


def generate_bearing_dataset(n_bearings=4, n_snapshots_per_bearing=984,
                             fs=20480, snapshot_duration=1.0, seed=42):
    """Generate a complete run-to-failure dataset mimicking NASA IMS structure.

    IMS structure: 4 bearings monitored simultaneously, snapshots every 10 min,
    ~984 snapshots per test (~7 days of continuous operation).

    Args:
        n_bearings: number of bearings (IMS has 4 per test)
        n_snapshots_per_bearing: snapshots over full life
        fs: sampling rate (20480 Hz for IMS)
        snapshot_duration: seconds per snapshot (1.0 for IMS)

    Returns:
        dict with:
            snapshots: (n_snapshots, n_bearings, n_samples) array
            severity: (n_snapshots, n_bearings) degradation level
            fault_types: list of fault type per bearing
            timestamps_min: (n_snapshots,) time in minutes from start
            fs: sampling rate
    """
    np.random.seed(seed)
    n_samples = int(fs * snapshot_duration)
    freqs = fault_frequencies(SHAFT_RPM)

    fault_types = ["outer_race", "healthy", "inner_race", "ball"]
    # Bearing 1 and 3 fail; 2 and 4 survive (like IMS test 1)
    fail_bearings = [0, 2]

    snapshots = np.zeros((n_snapshots_per_bearing, n_bearings, n_samples), dtype=np.float32)
    severity = np.zeros((n_snapshots_per_bearing, n_bearings))

    for b in range(n_bearings):
        if b in fail_bearings:
            # Failing bearing — full degradation curve
            sev = degradation_profile(n_snapshots_per_bearing,
                                      healthy_frac=0.4 + 0.2 * np.random.rand(),
                                      onset_frac=0.2 + 0.1 * np.random.rand())
        else:
            # Healthy bearing — stays near zero severity with slight drift
            sev = np.clip(0.02 * np.random.rand(n_snapshots_per_bearing).cumsum()
                          / n_snapshots_per_bearing, 0, 0.15)

        severity[:, b] = sev

        for i in range(n_snapshots_per_bearing):
            snapshots[i, b] = generate_vibration_snapshot(
                sev[i], freqs, fs=fs, duration=snapshot_duration,
                noise_level=0.05, fault_type=fault_types[b],
            )

            if (i + 1) % 200 == 0:
                print(f"    Bearing {b + 1}: {i + 1}/{n_snapshots_per_bearing} snapshots")

    timestamps_min = np.arange(n_snapshots_per_bearing) * 10.0  # 10 min intervals

    return {
        "snapshots": snapshots,
        "severity": severity,
        "fault_types": fault_types,
        "timestamps_min": timestamps_min,
        "fs": fs,
        "n_bearings": n_bearings,
    }
