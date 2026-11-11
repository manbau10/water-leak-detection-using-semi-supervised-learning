"""Shared signal and data helpers for Paper 3."""
import os
import re
import glob
import wave

import numpy as np
import pandas as pd

import p3config as C

EPS = 1e-12
_NAME = re.compile(r"^(?:root_)?(\d+)([a-dA-D]?)-(\d+)-(\d+)-(\d+)$")


# ------------------------------------------------------------------ audio

def read_wav(path):
    """Sample rate and raw signed samples of a 16 bit WAV file."""
    with wave.open(path, "rb") as w:
        n, fs = w.getnframes(), w.getframerate()
        raw = w.readframes(n)
    return fs, np.frombuffer(raw, dtype="<i2").astype(np.float64)


def screen(x):
    """Clipping is tested on the raw signal. Any sample above the threshold removes the file."""
    n = len(x)
    clip_frac = float(np.mean(np.abs(x) > C.CLIP_THRESHOLD)) if n else 1.0
    too_short = n < C.NPERSEG
    clipped = clip_frac > 0.0
    return dict(n_samples=n, clip_frac=clip_frac, too_short=bool(too_short),
                clipped=bool(clipped), retained=bool(not too_short and not clipped))


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=float) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=float) / 2595.0) - 1.0)


def mel_filterbank(sr=C.SAMPLE_RATE, n_fft=C.N_FFT, n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX):
    """Triangular mel filters, area normalised, over the band the logger delivers."""
    fft_freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    hz = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(fft_freqs)))
    for i in range(n_mels):
        lo, ctr, hi = hz[i], hz[i + 1], hz[i + 2]
        left = (fft_freqs - lo) / max(ctr - lo, EPS)
        right = (hi - fft_freqs) / max(hi - ctr, EPS)
        fb[i] = np.maximum(0.0, np.minimum(left, right)) * 2.0 / max(hi - lo, EPS)
    return fb


def log_mel(x, fb):
    """Log mel spectrogram in decibels, n_mels x frames."""
    win = np.hanning(C.N_FFT)
    n_frames = 1 + max(0, (len(x) - C.N_FFT) // C.HOP)
    idx = np.arange(C.N_FFT)[None, :] + C.HOP * np.arange(n_frames)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * win[None, :], axis=1)) ** 2
    return (10.0 * np.log10(spec @ fb.T + EPS)).T.astype(np.float32)


# ------------------------------------------------------------------ names and labels

def make_stem(filename):
    s = re.sub(r"^root_", "", str(filename).strip(), flags=re.I)
    return re.sub(r"\.wav$", "", s, flags=re.I).replace(" ", "").strip().lower()


def parse_name(filename):
    """'154a-1-7-26.wav' gives logger 154, slot a and the date 1 July 2026."""
    m = _NAME.match(make_stem(filename))
    if not m:
        return dict(logger=None, slot="", date=pd.NaT)
    lg, slot, d, mo, y = m.groups()
    y = int(y)
    y = y if y > 100 else 2000 + y
    try:
        date = pd.Timestamp(year=y, month=int(mo), day=int(d))
    except ValueError:
        date = pd.NaT
    return dict(logger=lg, slot=slot.lower(), date=date)


def load_labels():
    """One row per labelled file from the label workbook of each district folder."""
    frames = []
    for path in sorted(glob.glob(os.path.join(C.DATA, "*", "*Labels*.xlsx"))):
        folder = os.path.basename(os.path.dirname(path))
        raw = pd.read_excel(path, header=None)
        hr = next(i for i in range(6) if "filename" in [str(v).strip().lower() for v in raw.iloc[i]])
        df = raw.iloc[hr + 1:].copy()
        df.columns = [str(c).strip().lower() for c in raw.iloc[hr]]
        pick = {}
        for c in df.columns:
            for k in ("filename", "location", "status"):
                if k in c and k not in pick:
                    pick[k] = c
        sub = pd.DataFrame({k: df[v].values for k, v in pick.items()})
        sub["folder"] = folder
        frames.append(sub)
    L = pd.concat(frames, ignore_index=True)
    L = L[L["filename"].notna()].copy()
    L["stem"] = L["filename"].map(make_stem)
    L["label"] = L["status"].astype(str).str.strip().str.lower()
    L.loc[~L["label"].isin(["leak", "no leak"]), "label"] = np.nan
    if "location" not in L:
        L["location"] = np.nan
    L["location"] = L["location"].astype(str).str.strip().replace({"nan": np.nan, "": np.nan})
    dup = L.duplicated(subset=["folder", "stem"], keep=False)
    if dup.any():
        raise SystemExit(f"duplicate label rows: {L.loc[dup, ['folder', 'stem']].values.tolist()}")
    return L[["folder", "stem", "location", "label"]]


def active_standardise(Z, fit_rows, eps=1e-4):
    """Keep the dimensions that vary in the fitting rows and standardise them with those rows.

    Most PANNs dimensions are zero for this narrowband input. A dimension that is dead in the
    fitting rows would otherwise be divided by a near-zero spread.
    """
    sd = Z[fit_rows].std(0)
    keep = sd > eps
    mu = Z[fit_rows][:, keep].mean(0)
    return (Z[:, keep] - mu) / sd[keep]
