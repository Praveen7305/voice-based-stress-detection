from __future__ import annotations

from functools import lru_cache
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import BinaryIO, Union
import warnings

import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.io.wavfile import WavFileWarning
from scipy.signal import stft

AudioSource = Union[str, Path, bytes, BinaryIO]


class AudioValidationError(ValueError):
    """Raised when an audio file is invalid, silent, or too short."""


def _get_ffmpeg_exe() -> str | None:
    """Return bundled imageio-ffmpeg binary path or system ffmpeg if available."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _source_to_bytes_and_ext(
    source: AudioSource, filename: str | None = None
) -> tuple[bytes, str]:
    """Read raw bytes and infer file extension from an audio source."""
    ext = Path(filename).suffix if filename else ""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not ext:
            ext = path.suffix
        return path.read_bytes(), ext
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), ext
    if hasattr(source, "seek"):
        source.seek(0)
    data = source.read()
    if not ext and hasattr(source, "name") and isinstance(source.name, str):
        ext = Path(source.name).suffix
    return data, ext


def decode_to_wav_bytes(source: AudioSource, filename: str | None = None) -> bytes:
    """Convert any supported audio file (MP3, M4A, OGG, FLAC, AAC, WMA, etc.) to mono WAV bytes."""
    raw_bytes, ext = _source_to_bytes_and_ext(source, filename=filename)
    if not raw_bytes:
        raise AudioValidationError("Audio file is empty.")

    # Fast path: check if it is already a readable standard WAV
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WavFileWarning)
            sr, signal = wavfile.read(io.BytesIO(raw_bytes))
        if sr > 0 and signal.size > 0:
            return raw_bytes
    except Exception:
        pass

    ffmpeg_exe = _get_ffmpeg_exe()
    if not ffmpeg_exe:
        raise AudioValidationError(
            "Unsupported audio format (not a standard .wav) and FFmpeg is not installed. "
            "Install `imageio-ffmpeg` to decode MP3/M4A/OGG/FLAC/AAC files."
        )

    suffix = ext if ext else ".audio"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-v",
                "error",
                "-i",
                tmp_path,
                "-vn",
                "-ac",
                "1",
                "-f",
                "wav",
                "-acodec",
                "pcm_s16le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioValidationError("Audio decoding timed out.") from exc
    except Exception as exc:
        raise AudioValidationError("Failed to decode this audio file.") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    if proc.returncode != 0 or not proc.stdout:
        raise AudioValidationError(
            "Could not read this file as a valid audio file. "
            "Please upload a supported audio format (WAV, MP3, M4A, OGG, FLAC, AAC, WMA, etc.)."
        )

    return proc.stdout


def _read_wav_mono(
    source: AudioSource, filename: str | None = None
) -> tuple[int, np.ndarray]:
    """Load any supported audio source into a mono float64 waveform normalized to [-1, 1]."""
    wav_bytes = decode_to_wav_bytes(source, filename=filename)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WavFileWarning)
            sr, signal = wavfile.read(io.BytesIO(wav_bytes))
    except Exception as exc:
        raise AudioValidationError("Could not read decoded audio data.") from exc

    if sr <= 0 or signal.size == 0:
        raise AudioValidationError("Audio file is empty or has an invalid sample rate.")

    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)

    if np.issubdtype(signal.dtype, np.integer):
        max_val = float(np.iinfo(signal.dtype).max)
        y = signal.astype(np.float64) / max_val
    else:
        y = signal.astype(np.float64)
        peak = float(np.max(np.abs(y)))
        if peak > 1.0:
            y = y / peak

    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return int(sr), y


def trim_silence(
    y: np.ndarray,
    sr: int,
    frame_sec: float = 0.025,
    hop_sec: float = 0.010,
    rel_threshold: float = 0.08,
    min_rms_floor: float = 5e-4,
) -> np.ndarray:
    """Trim leading and trailing silence using frame-level RMS energy."""
    frame_len = max(64, int(frame_sec * sr))
    hop_len = max(32, int(hop_sec * sr))

    if len(y) < frame_len:
        return y

    frame_starts = range(0, len(y) - frame_len + 1, hop_len)
    rms_frames = np.array(
        [np.sqrt(np.mean(y[s : s + frame_len] ** 2)) for s in frame_starts],
        dtype=np.float64,
    )

    peak_rms = float(np.max(rms_frames)) if rms_frames.size else 0.0
    threshold = max(peak_rms * rel_threshold, min_rms_floor)
    active = np.where(rms_frames >= threshold)[0]
    if active.size == 0:
        return np.array([], dtype=np.float64)

    start_sample = max(0, int(active[0]) * hop_len)
    end_sample = min(len(y), int(active[-1]) * hop_len + frame_len)
    return y[start_sample:end_sample]


def load_and_trim_audio(
    source: AudioSource, filename: str | None = None
) -> tuple[int, np.ndarray, np.ndarray]:
    """Validate, load, and trim silence. Returns (sr, raw_y, trimmed_y)."""
    sr, y = _read_wav_mono(source, filename=filename)

    raw_duration = len(y) / sr
    if raw_duration < 0.30:
        raise AudioValidationError(
            f"Audio is too short ({raw_duration:.2f}s). Please provide at least 0.3 seconds of speech."
        )

    overall_rms = float(np.sqrt(np.mean(y**2)))
    peak_amp = float(np.max(np.abs(y)))
    if peak_amp < 1e-4 or overall_rms < 1e-4:
        raise AudioValidationError(
            "Audio appears to be silent. Please record or upload audible speech."
        )

    y_trimmed = trim_silence(y, sr)
    trimmed_duration = len(y_trimmed) / sr
    if trimmed_duration < 0.25:
        raise AudioValidationError(
            f"After trimming silence, only {trimmed_duration:.2f}s of speech remained. "
            "Please record or upload a clearer, longer voice clip."
        )

    return sr, y, y_trimmed


@lru_cache(maxsize=16)
def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 26) -> np.ndarray:
    """Create a triangular Mel filterbank capped at 8 kHz for cross-sample-rate consistency."""
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    f_max = min(sr / 2.0, 8000.0)
    mel_points = np.linspace(hz_to_mel(0.0), hz_to_mel(f_max), n_mels + 2)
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


def _extract_pitch_stats(y: np.ndarray, sr: int) -> dict[str, float]:
    """Estimate frame-level fundamental frequency (F0) via normalized autocorrelation."""
    frame_len = max(128, int(0.040 * sr))
    hop_len = max(64, int(0.015 * sr))
    min_lag = max(1, int(sr / 400.0))  # up to 400 Hz
    max_lag = min(frame_len - 1, int(sr / 65.0))  # down to 65 Hz

    if len(y) < frame_len or max_lag <= min_lag:
        return {
            "pitch_mean_hz": 0.0,
            "pitch_std_hz": 0.0,
            "pitch_min_hz": 0.0,
            "pitch_max_hz": 0.0,
            "voiced_ratio": 0.0,
        }

    frame_starts = range(0, len(y) - frame_len + 1, hop_len)
    frame_energies = [np.sqrt(np.mean(y[s : s + frame_len] ** 2)) for s in frame_starts]
    energy_thresh = max(0.10 * max(frame_energies, default=0.0), 1e-4)

    pitches: list[float] = []
    total_frames = len(frame_energies)
    window = np.hanning(frame_len)

    for idx, s in enumerate(frame_starts):
        if frame_energies[idx] < energy_thresh:
            continue
        frame = (y[s : s + frame_len] - np.mean(y[s : s + frame_len])) * window
        autocorr = np.correlate(frame, frame, mode="full")[frame_len - 1 :]
        zero_lag = autocorr[0]
        if zero_lag <= 1e-10:
            continue
        norm_ac = autocorr / zero_lag
        search = norm_ac[min_lag : max_lag + 1]
        best_offset = int(np.argmax(search))
        if search[best_offset] >= 0.35:
            lag = min_lag + best_offset
            pitches.append(float(sr / lag))

    if not pitches:
        return {
            "pitch_mean_hz": 0.0,
            "pitch_std_hz": 0.0,
            "pitch_min_hz": 0.0,
            "pitch_max_hz": 0.0,
            "voiced_ratio": 0.0,
        }

    arr = np.array(pitches, dtype=np.float64)
    return {
        "pitch_mean_hz": float(np.mean(arr)),
        "pitch_std_hz": float(np.std(arr)),
        "pitch_min_hz": float(np.min(arr)),
        "pitch_max_hz": float(np.max(arr)),
        "voiced_ratio": float(len(arr) / max(1, total_frames)),
    }


def extract_features_from_array(
    y_trimmed: np.ndarray, sr: int, n_mfcc: int = 13
) -> dict[str, float]:
    """Extract volume-normalized MFCCs, pitch, spectral centroid, and energy dynamics."""
    # Peak-normalize after silence check/trimming so mic gain or MP3 volume does not bias predictions
    peak = float(np.max(np.abs(y_trimmed)))
    y_norm = y_trimmed / peak if peak > 1e-8 else y_trimmed

    frame_len = max(128, int(0.025 * sr))
    hop_len = max(64, int(0.010 * sr))
    n_fft = 1 << (frame_len - 1).bit_length()

    if len(y_norm) >= frame_len:
        rms_frames = np.array(
            [
                np.sqrt(np.mean(y_norm[s : s + frame_len] ** 2))
                for s in range(0, len(y_norm) - frame_len + 1, hop_len)
            ],
            dtype=np.float64,
        )
    else:
        rms_frames = np.array([np.sqrt(np.mean(y_norm**2))], dtype=np.float64)

    energy_mean = float(np.mean(rms_frames))
    energy_std = float(np.std(rms_frames))
    energy_cv = float(energy_std / (energy_mean + 1e-8))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(y_norm))))) if len(y_norm) > 1 else 0.0

    nperseg = min(n_fft, len(y_norm))
    noverlap = min(nperseg - 1, max(0, nperseg - hop_len))
    freqs, _, Zxx = stft(
        y_norm,
        fs=sr,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=n_fft,
        boundary=None,
    )
    mag = np.abs(Zxx)
    power = mag**2
    mag_sum = np.sum(mag, axis=0) + 1e-10
    centroid = float(np.mean(np.sum(freqs[:, None] * mag, axis=0) / mag_sum))

    fbank = _mel_filterbank(sr, n_fft, n_mels=26)
    mel_spec = np.dot(fbank, power)
    log_mel = np.log(mel_spec + 1e-10)
    # Skip 0th cepstral coefficient (overall log energy) and keep spectral shape MFCCs 1..n_mfcc
    mfccs = dct(log_mel, type=2, axis=0, norm="ortho")[1 : n_mfcc + 1]

    features: dict[str, float] = {
        "energy_mean": energy_mean,
        "energy_std": energy_std,
        "energy_cv": energy_cv,
        "zcr_mean": zcr,
        "spectral_centroid_hz": centroid,
    }
    features.update(_extract_pitch_stats(y_norm, sr))

    for i in range(len(mfccs)):
        features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfccs[i]))
        features[f"mfcc_{i + 1}_std"] = float(np.std(mfccs[i]))

    return features


def extract_features(
    source: AudioSource, n_mfcc: int = 13, filename: str | None = None
) -> dict[str, float]:
    """Full shared pipeline: decode, validate, trim silence, and extract MFCC/pitch/energy features."""
    sr, _, y_trimmed = load_and_trim_audio(source, filename=filename)
    return extract_features_from_array(y_trimmed, sr, n_mfcc=n_mfcc)
