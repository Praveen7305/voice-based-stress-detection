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
from scipy.signal import butter, istft, resample_poly, sosfiltfilt, stft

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


def encode_mono_wav(y: np.ndarray, sr: int) -> bytes:
    """Encode a float waveform as 16-bit mono WAV bytes for browser playback."""
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1e-8:
        y = y / peak
    pcm = np.clip(y * 32767.0, -32768.0, 32767.0).astype(np.int16)
    output = io.BytesIO()
    wavfile.write(output, sr, pcm)
    return output.getvalue()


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


def select_loudest_window(
    y: np.ndarray,
    sr: int,
    max_seconds: float = 30.0,
) -> np.ndarray:
    """Keep a bounded window around the loudest part of a long recording."""
    max_seconds = max(3.0, max_seconds)
    max_samples = int(max_seconds * sr)
    if len(y) <= max_samples:
        return y

    block_len = max(1, int(sr))
    n_blocks = len(y) // block_len
    if n_blocks < 1:
        return y[:max_samples]

    block_rms = np.array(
        [
            np.sqrt(np.mean(y[i * block_len : (i + 1) * block_len] ** 2))
            for i in range(n_blocks)
        ],
        dtype=np.float64,
    )
    loudest_block = int(np.argmax(block_rms))
    target_center = (loudest_block + 0.5) * block_len
    start = int(max(0, target_center - max_samples / 2))
    end = min(len(y), start + max_samples)
    start = max(0, end - max_samples)
    return y[start:end]


def reduce_background_noise(y: np.ndarray, sr: int) -> np.ndarray:
    """Apply adaptive Wiener-style spectral cancellation for stationary noise."""
    if len(y) < max(256, int(0.05 * sr)):
        return y

    y = np.asarray(y, dtype=np.float64)
    y = y - float(np.mean(y))

    # Remove mains hum and very-low-frequency rumble before spectral subtraction.
    if sr >= 2000:
        highpass = butter(
            2,
            70.0,
            btype="highpass",
            fs=sr,
            output="sos",
        )
        y = sosfiltfilt(highpass, y)

    nperseg = 512 if sr >= 16000 else 256
    noverlap = nperseg // 2
    freqs, _, spectrum = stft(
        y,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nperseg,
        boundary=None,
    )

    magnitude = np.abs(spectrum)
    magnitude_power = magnitude**2
    frame_rms = np.sqrt(np.mean(magnitude_power, axis=0) + 1e-12)
    noise_frame_count = max(1, int(np.ceil(len(frame_rms) * 0.25)))
    noise_frames = np.argsort(frame_rms)[:noise_frame_count]
    noise_spectrum = np.mean(magnitude_power[:, noise_frames], axis=1)

    noise_estimate = np.maximum(noise_spectrum[:, None] * 1.25, 1e-12)
    snr = np.maximum(magnitude_power - noise_estimate, 0.0) / (noise_estimate + 1e-12)
    gain = snr / (snr + 1.0)
    gain = np.maximum(gain, 0.08)

    # Speech-like information is concentrated mostly between 70 Hz and 4 kHz.
    # Removing energy outside that band is especially useful for TV/fan hum.
    voice_band = (freqs >= 70.0) & (freqs <= 4000.0)
    gain[~voice_band, :] = np.minimum(gain[~voice_band, :], 0.08)

    # Smooth gain changes to reduce audible pumping and musical noise.
    for frame_idx in range(1, gain.shape[1]):
        gain[:, frame_idx] = (
            0.35 * gain[:, frame_idx - 1]
            + 0.65 * gain[:, frame_idx]
        )

    cleaned_spectrum = spectrum * gain

    _, cleaned = istft(
        cleaned_spectrum,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nperseg,
        boundary=True,
    )
    cleaned = np.asarray(cleaned[: len(y)], dtype=np.float64)
    if cleaned.size < len(y):
        cleaned = np.pad(cleaned, (0, len(y) - cleaned.size))

    # Preserve speech signal level while preventing clipping.
    raw_peak = float(np.max(np.abs(y)))
    cleaned_peak = float(np.max(np.abs(cleaned)))
    if cleaned_peak > 1e-8:
        scale = min(1.0, raw_peak / cleaned_peak) if raw_peak > 1e-8 else 1.0
        return np.clip(cleaned * scale, -1.0, 1.0)
    return np.zeros_like(y)


def gate_close_speaker(
    y: np.ndarray,
    sr: int,
    close_mic_only: bool = False,
    frame_sec: float = 0.025,
    hop_sec: float = 0.010,
) -> np.ndarray:
    """Suppress distant/background segments quieter than the primary close speaker."""
    frame_len = max(64, int(frame_sec * sr))
    hop_len = max(32, int(hop_sec * sr))
    if len(y) < frame_len:
        return y

    starts = range(0, len(y) - frame_len + 1, hop_len)
    rms_frames = np.array(
        [np.sqrt(np.mean(y[s : s + frame_len] ** 2)) for s in starts],
        dtype=np.float64,
    )
    if rms_frames.size == 0:
        return y

    peak_rms = float(np.percentile(rms_frames, 95))
    noise_floor = float(np.percentile(rms_frames, 20))
    rel_ratio = 0.22 if close_mic_only else 0.10
    abs_floor = 0.012 if close_mic_only else 5e-4
    threshold = max(peak_rms * rel_ratio, noise_floor * 2.2, abs_floor)

    active = rms_frames >= threshold
    if not np.any(active):
        return np.zeros_like(y)

    # Hangover of 3 frames (~30 ms) prevents chopping off natural word endings.
    hangover = 3
    keep = active.copy()
    for idx in np.where(active)[0]:
        lo = max(0, idx - hangover)
        hi = min(len(keep), idx + hangover + 1)
        keep[lo:hi] = True

    sample_mask = np.zeros(len(y), dtype=np.float64)
    for idx, is_speech in enumerate(keep):
        if is_speech:
            start = idx * hop_len
            end = min(len(y), start + frame_len)
            sample_mask[start:end] = 1.0

    # Smooth transitions over ~10 ms to avoid clicking at gate edges.
    fade_len = max(8, int(0.010 * sr))
    if fade_len > 1 and len(sample_mask) > fade_len:
        kernel = np.ones(fade_len, dtype=np.float64) / fade_len
        sample_mask = np.convolve(sample_mask, kernel, mode="same")

    return y * sample_mask


def detect_voice_activity(
    y: np.ndarray,
    sr: int,
    close_mic_only: bool = False,
    frame_sec: float = 0.030,
    hop_sec: float = 0.020,
) -> tuple[bool, float]:
    """Detect speech-like active frames and return the active-frame ratio."""
    vad_sr = 8000
    if sr > vad_sr:
        y = resample_poly(y, vad_sr, sr)
        sr = vad_sr
    elif sr < 8000:
        return False, 0.0

    frame_len = max(64, int(frame_sec * sr))
    hop_len = max(32, int(hop_sec * sr))
    if len(y) < frame_len:
        return False, 0.0

    starts = range(0, len(y) - frame_len + 1, hop_len)
    rms_frames = np.array(
        [np.sqrt(np.mean(y[s : s + frame_len] ** 2)) for s in starts],
        dtype=np.float64,
    )
    if rms_frames.size == 0:
        return False, 0.0

    noise_rms = float(np.percentile(rms_frames, 20))
    median_rms = float(np.percentile(rms_frames, 50))
    upper_rms = float(np.percentile(rms_frames, 90))
    speech_snr = upper_rms / max(noise_rms, 1e-5)

    min_upper_rms = 0.018 if close_mic_only else 2e-3
    min_snr = 2.6 if close_mic_only else 1.8

    # Background-only recordings often have a flat RMS profile. Requiring a clear
    # peak over the low-level noise floor prevents distant/outside audio from passing.
    threshold = max(noise_rms * 2.2, median_rms * 0.18, 1e-4)
    if upper_rms < max(noise_rms * 2.0, min_upper_rms):
        return False, 0.0
    if speech_snr < min_snr:
        return False, 0.0

    active = rms_frames >= threshold
    active_ratio = float(np.mean(active))
    active_duration = active_ratio * (len(rms_frames) * hop_len / sr)

    voiced_count = 0
    spectral_voice_count = 0
    active_indices: list[int] = []
    window = np.hanning(frame_len)
    min_lag = max(1, int(sr / 400.0))
    max_lag = min(frame_len - 1, int(sr / 65.0))
    if max_lag > min_lag:
        active_indices = [idx for idx, value in enumerate(active) if value]
        # Sampling the active frames keeps detection fast on long recordings.
        if len(active_indices) > 600:
            active_indices = active_indices[:: max(1, len(active_indices) // 600)]

        for idx in active_indices:
            if not active[idx]:
                continue
            start = idx * hop_len
            frame = (y[start : start + frame_len] - np.mean(y[start : start + frame_len])) * window
            autocorr = np.correlate(frame, frame, mode="full")[frame_len - 1 :]
            if autocorr[0] <= 1e-10:
                continue
            norm_ac = autocorr / autocorr[0]
            search = norm_ac[min_lag : max_lag + 1]
            if search.size and float(np.max(search)) >= 0.45:
                voiced_count += 1

            spectrum = np.abs(np.fft.rfft(frame))
            spectrum_power = spectrum**2 + 1e-12
            spectrum_sum = float(np.sum(spectrum_power))
            if spectrum_sum > 1e-10:
                freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
                voice_band = (freqs >= 80.0) & (freqs <= 3400.0)
                voice_energy_ratio = float(np.sum(spectrum_power[voice_band]) / spectrum_sum)
                if voice_energy_ratio >= 0.55:
                    spectral_voice_count += 1

    evaluated_frames = max(1, len(active_indices))
    voiced_ratio = float(voiced_count / evaluated_frames)
    spectral_voice_ratio = float(spectral_voice_count / evaluated_frames)

    min_active_duration = 0.40 if close_mic_only else 0.35
    min_voiced_ratio = 0.40 if close_mic_only else 0.35
    min_spectral_ratio = 0.60 if close_mic_only else 0.55

    # Require sustained, close, pitch-like energy rather than clicks or broadband noise.
    return bool(
        active_duration >= min_active_duration
        and active_ratio >= 0.18
        and voiced_ratio >= min_voiced_ratio
        and spectral_voice_ratio >= min_spectral_ratio
    ), voiced_ratio


def load_and_trim_audio(
    source: AudioSource,
    filename: str | None = None,
    close_mic_only: bool = False,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Validate audio, suppress background noise, isolate close-mic speech, and trim silence."""
    sr, y = _read_wav_mono(source, filename=filename)

    raw_duration = len(y) / sr
    if raw_duration < 0.30:
        raise AudioValidationError(
            f"Audio is too short ({raw_duration:.2f}s). Please provide at least 0.3 seconds of speech."
        )

    # Do not spend feature-extraction time on very long recordings.
    y = select_loudest_window(y, sr, max_seconds=30.0)

    overall_rms = float(np.sqrt(np.mean(y**2)))
    peak_amp = float(np.max(np.abs(y)))
    min_peak = 0.05 if close_mic_only else 5e-3
    min_rms = 0.008 if close_mic_only else 1e-3

    # Reject recordings that contain only distant/outside noise or capture silence.
    if peak_amp < min_peak or overall_rms < min_rms:
        if close_mic_only:
            raise AudioValidationError(
                "No close-range voice detected. Distant/outside audio was ignored — "
                "please speak very close to the microphone and record again."
            )
        raise AudioValidationError(
            "No voice detected. The recording is silent or too quiet. "
            "Please speak closer to the microphone and record again."
        )

    # Remove low-frequency rumble, outside hiss, and stationary ambient noise,
    # then gate out background sounds quieter than the primary close speaker.
    y_clean = reduce_background_noise(y, sr)
    y_gated = gate_close_speaker(y_clean, sr, close_mic_only=close_mic_only)

    y_trimmed = trim_silence(y_gated, sr)
    trimmed_duration = len(y_trimmed) / sr
    if trimmed_duration < 0.25:
        raise AudioValidationError(
            f"After filtering background audio, only {trimmed_duration:.2f}s of close speech remained. "
            "Please speak closer to the microphone."
        )

    has_voice, _ = detect_voice_activity(y_trimmed, sr, close_mic_only=close_mic_only)
    if not has_voice:
        if close_mic_only:
            raise AudioValidationError(
                "No close-range voice detected. Outside/background audio was ignored — "
                "please speak clearly and very close to the microphone."
            )
        raise AudioValidationError(
            "No voice detected. Please speak clearly and reduce background noise."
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
    y_trimmed: np.ndarray,
    sr: int,
    n_mfcc: int = 13,
    close_mic_only: bool = False,
) -> dict[str, float]:
    """Extract volume-normalized MFCCs, pitch, spectral centroid, and energy dynamics."""
    if y_trimmed.size == 0:
        raise AudioValidationError("No voice detected. The recording is empty.")

    raw_peak = float(np.max(np.abs(y_trimmed)))
    raw_rms = float(np.sqrt(np.mean(y_trimmed**2)))
    min_peak = 0.04 if close_mic_only else 4e-3
    min_rms = 0.006 if close_mic_only else 8e-4
    if raw_peak < min_peak or raw_rms < min_rms:
        raise AudioValidationError(
            "No close-range voice detected. Outside/background audio was ignored — "
            "please speak very close to the microphone and record again."
        )

    has_voice, _ = detect_voice_activity(y_trimmed, sr, close_mic_only=close_mic_only)
    if not has_voice:
        raise AudioValidationError(
            "No close-range voice detected. Please speak clearly and very close to the microphone."
        )

    # Peak-normalize after voice validation so near-silence cannot become a strong prediction.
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
    source: AudioSource,
    n_mfcc: int = 13,
    filename: str | None = None,
    close_mic_only: bool = False,
) -> dict[str, float]:
    """Full shared pipeline: decode, filter outside noise, trim, and extract features."""
    sr, _, y_trimmed = load_and_trim_audio(
        source, filename=filename, close_mic_only=close_mic_only
    )
    return extract_features_from_array(
        y_trimmed, sr, n_mfcc=n_mfcc, close_mic_only=close_mic_only
    )
