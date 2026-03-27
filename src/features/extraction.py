"""Vibration signal feature extraction for bearing health monitoring.

Extracts time-domain, frequency-domain, and envelope features from
raw vibration snapshots — the standard feature set for bearing prognostics.
"""

import numpy as np
from scipy import signal as sig
from scipy.stats import kurtosis, skew


# ── Time-domain features ──────────────────────────────────────

def time_domain_features(x):
    """Extract standard time-domain vibration features.

    Returns dict with: rms, peak, crest_factor, kurtosis, skewness,
    peak_to_peak, shape_factor, impulse_factor, clearance_factor.
    """
    rms = np.sqrt(np.mean(x ** 2))
    peak = np.max(np.abs(x))
    mean_abs = np.mean(np.abs(x))
    root_mean = np.mean(np.sqrt(np.abs(x))) ** 2  # for clearance factor

    return {
        "rms": rms,
        "peak": peak,
        "crest_factor": peak / (rms + 1e-10),
        "kurtosis": float(kurtosis(x, fisher=True)),  # excess kurtosis (0 for Gaussian)
        "skewness": float(skew(x)),
        "peak_to_peak": np.max(x) - np.min(x),
        "shape_factor": rms / (mean_abs + 1e-10),
        "impulse_factor": peak / (mean_abs + 1e-10),
        "clearance_factor": peak / (root_mean + 1e-10),
        "std": np.std(x),
        "mean_abs": mean_abs,
    }


# ── Frequency-domain features ─────────────────────────────────

def frequency_domain_features(x, fs):
    """Extract frequency-domain features from vibration signal.

    Returns dict with: dominant_freq, spectral_centroid, spectral_spread,
    spectral_kurtosis, band_energy_low/mid/high.
    """
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    fft_mag = np.abs(np.fft.rfft(x)) / n

    # Avoid DC component
    freqs = freqs[1:]
    fft_mag = fft_mag[1:]
    power = fft_mag ** 2
    total_power = np.sum(power) + 1e-10

    # Spectral centroid (mean frequency)
    centroid = np.sum(freqs * power) / total_power

    # Spectral spread (std of frequency)
    spread = np.sqrt(np.sum((freqs - centroid) ** 2 * power) / total_power)

    # Dominant frequency
    dom_idx = np.argmax(fft_mag)

    # Band energies (fraction of total)
    low_mask = freqs < fs / 6
    mid_mask = (freqs >= fs / 6) & (freqs < fs / 3)
    high_mask = freqs >= fs / 3

    return {
        "dominant_freq": freqs[dom_idx],
        "dominant_amplitude": fft_mag[dom_idx],
        "spectral_centroid": centroid,
        "spectral_spread": spread,
        "spectral_kurtosis": float(kurtosis(fft_mag, fisher=True)),
        "band_energy_low": np.sum(power[low_mask]) / total_power,
        "band_energy_mid": np.sum(power[mid_mask]) / total_power,
        "band_energy_high": np.sum(power[high_mask]) / total_power,
    }


# ── Envelope analysis features ─────────────────────────────────

def envelope_features(x, fs, f_fault=None):
    """Extract envelope spectrum features — key for bearing fault detection.

    The envelope is obtained via Hilbert transform of the bandpass-filtered
    signal. Peaks in the envelope spectrum at bearing fault frequencies
    indicate defects.
    """
    # Bandpass filter: 1-8 kHz (typical bearing resonance band)
    f_low, f_high = 1000.0, min(8000.0, fs / 2 - 100)
    sos = sig.butter(4, [f_low, f_high], btype="band", fs=fs, output="sos")
    x_filt = sig.sosfilt(sos, x)

    # Hilbert transform → envelope
    analytic = sig.hilbert(x_filt)
    envelope = np.abs(analytic)

    # Envelope spectrum
    n = len(envelope)
    env_freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    env_fft = np.abs(np.fft.rfft(envelope - envelope.mean())) / n

    # Features
    feat = {
        "envelope_rms": np.sqrt(np.mean(envelope ** 2)),
        "envelope_peak": np.max(envelope),
        "envelope_kurtosis": float(kurtosis(envelope, fisher=True)),
    }

    # If fault frequency is known, extract amplitude at that frequency
    if f_fault is not None:
        for name, ff in f_fault.items():
            if ff > 0 and ff < fs / 2:
                # Find closest frequency bin
                idx = np.argmin(np.abs(env_freqs - ff))
                # Take max in a small window around the expected frequency
                window = 3
                lo, hi = max(0, idx - window), min(len(env_fft), idx + window + 1)
                feat[f"env_{name}_amp"] = float(np.max(env_fft[lo:hi]))

    return feat


# ── Combined feature extraction ────────────────────────────────

def extract_all_features(snapshot, fs, fault_freqs=None):
    """Extract full feature vector from a single vibration snapshot.

    Args:
        snapshot: 1D vibration signal
        fs: sampling rate (Hz)
        fault_freqs: dict of bearing fault frequencies (optional)

    Returns:
        dict with all features
    """
    feat = {}
    feat.update(time_domain_features(snapshot))
    feat.update(frequency_domain_features(snapshot, fs))
    feat.update(envelope_features(snapshot, fs, fault_freqs))
    return feat
