from functools import lru_cache
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.io import wavfile
from scipy.io.wavfile import WavFileWarning
from scipy.signal import stft
from sklearn.model_selection import GroupShuffleSplit

DATASET_DIR = Path(__file__).parent / "dataset"

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

INTENSITY_MAP = {
    "01": "normal",
    "02": "strong",
}

# Example binary mapping for stress detection (customize as needed):
# 0 = Low / No Stress, 1 = Stressed, None = Excluded from binary task
STRESS_MAP = {
    "neutral": 0,
    "calm": 0,
    "sad": 1,
    "angry": 1,
    "fearful": 1,
}


def parse_ravdess_metadata(dataset_dir: Path) -> pd.DataFrame:
    """Scan extracted Actor_* folders and parse RAVDESS filename labels."""
    records = []
    for wav_path in sorted(dataset_dir.glob("Actor_*/*.wav")):
        parts = wav_path.stem.split("-")
        if len(parts) != 7:
            continue
        emotion = EMOTION_MAP.get(parts[2], "unknown")
        intensity = INTENSITY_MAP.get(parts[3], "unknown")
        actor_id = int(parts[6])
        records.append(
            {
                "path": str(wav_path),
                "actor": actor_id,
                "emotion": emotion,
                "intensity": intensity,
                "stress_label": STRESS_MAP.get(emotion),
            }
        )
    return pd.DataFrame(records)


@lru_cache(maxsize=8)
def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 26) -> np.ndarray:
    """Build a triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fbank[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fbank[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fbank


def extract_audio_features(wav_path: str, n_mfcc: int = 13) -> dict[str, float]:
    """Extract duration, RMS energy, zero-crossing rate, spectral centroid, and MFCC stats."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WavFileWarning)
        sr, signal = wavfile.read(wav_path)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)

    if np.issubdtype(signal.dtype, np.integer):
        max_val = float(np.iinfo(signal.dtype).max)
        y = signal.astype(np.float64) / max_val
    else:
        y = signal.astype(np.float64)

    duration = len(y) / sr
    rms = float(np.sqrt(np.mean(y**2))) if len(y) else 0.0
    zcr = float(np.mean(np.abs(np.diff(np.signbit(y))))) if len(y) > 1 else 0.0

    n_fft = 1024
    hop = 512
    freqs, _, Zxx = stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary=None)
    mag = np.abs(Zxx)
    power = mag**2

    mag_sum = np.sum(mag, axis=0) + 1e-10
    centroid = float(np.mean(np.sum(freqs[:, None] * mag, axis=0) / mag_sum))

    fbank = _mel_filterbank(sr, n_fft, n_mels=26)
    mel_spec = np.dot(fbank, power)
    log_mel = np.log(mel_spec + 1e-10)
    mfccs = dct(log_mel, type=2, axis=0, norm="ortho")[:n_mfcc]

    features = {
        "duration_sec": duration,
        "rms_energy": rms,
        "zero_crossing_rate": zcr,
        "spectral_centroid_hz": centroid,
    }
    for i in range(n_mfcc):
        features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfccs[i]))
        features[f"mfcc_{i + 1}_std"] = float(np.std(mfccs[i]))
    return features


def main() -> None:
    meta_df = parse_ravdess_metadata(DATASET_DIR)
    print(f"Total audio files found: {len(meta_df)}")
    print("\nEmotion distribution:\n", meta_df["emotion"].value_counts())

    stress_df = meta_df.dropna(subset=["stress_label"]).copy()
    stress_df["stress_label"] = stress_df["stress_label"].astype(int)
    print("\nBinary stress label counts (0=Low/No Stress, 1=Stressed):")
    print(stress_df["stress_label"].value_counts().sort_index())

    print("\nExtracting audio features for binary stress subset...")
    feature_rows = [extract_audio_features(p) for p in stress_df["path"]]
    feat_df = pd.DataFrame(feature_rows)
    full_df = pd.concat([stress_df.reset_index(drop=True), feat_df], axis=1)

    print(f"Feature table shape: {full_df.shape}")
    print("\nSample rows (first 5, key columns):")
    preview_cols = [
        "actor",
        "emotion",
        "intensity",
        "stress_label",
        "duration_sec",
        "rms_energy",
        "spectral_centroid_hz",
        "mfcc_1_mean",
    ]
    print(full_df[preview_cols].head())

    # Speaker-independent train/test split (no actor overlap)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(full_df, full_df["stress_label"], groups=full_df["actor"]))
    train_actors = sorted(full_df.iloc[train_idx]["actor"].unique().tolist())
    test_actors = sorted(full_df.iloc[test_idx]["actor"].unique().tolist())
    print(f"\nTrain samples: {len(train_idx)} (Actors: {train_actors})")
    print(f"Test samples:  {len(test_idx)} (Actors: {test_actors})")


if __name__ == "__main__":
    main()
