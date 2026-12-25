from __future__ import annotations

import io
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from features import (
    AudioValidationError,
    _read_wav_mono,
    decode_to_wav_bytes,
    extract_features,
)

PROJECT_DIR = Path(__file__).parent
MODEL_PATH = PROJECT_DIR / "model.joblib"

st.set_page_config(
    page_title="Voice-Based Stress Detection",
    page_icon="🎙️",
    layout="centered",
)


@st.cache_resource
def load_model_artifact(model_path: Path, mtime: float) -> dict:
    return joblib.load(model_path)


def plot_waveform(y: np.ndarray, sr: int) -> plt.Figure:
    time_axis = np.linspace(0, len(y) / sr, num=len(y))
    fig, ax = plt.subplots(figsize=(8, 2.5))
    ax.plot(time_axis, y, linewidth=0.8, color="#2563eb")
    ax.set_title("Audio Waveform")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.set_ylim(-1.05, 1.05)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def main() -> None:
    st.title("🎙️ Voice-Based Stress Detection")
    st.write(
        "Upload **any audio file** (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.aac`, "
        "`.wma`, `.opus`, `.webm`, `.aiff`, etc.) or record directly from your microphone "
        "to analyze acoustic features (MFCCs, pitch, and energy) and estimate "
        "whether the speech sounds **Stressed** or **Not Stressed**."
    )
    st.info(
        "**Note:** This is a student demo trained on acted emotions (RAVDESS dataset), "
        "**not a medical diagnosis**."
    )

    if not MODEL_PATH.exists():
        st.error(
            "Trained model (`model.joblib`) was not found. "
            "Run `python train.py` in this folder first."
        )
        return

    artifact = load_model_artifact(MODEL_PATH, MODEL_PATH.stat().st_mtime)
    model = artifact["model"]
    feature_names = artifact["feature_names"]
    class_labels = artifact["class_labels"]

    input_mode = st.radio(
        "Select audio input method:",
        options=["Upload an audio file", "Record from microphone"],
        horizontal=True,
    )

    audio_bytes: bytes | None = None
    audio_name = ""

    if input_mode == "Upload an audio file":
        uploaded = st.file_uploader(
            "Choose an audio file (WAV, MP3, M4A, OGG, FLAC, AAC, WMA, OPUS, WEBM, etc.)",
            type=None,
        )
        if uploaded is not None:
            audio_bytes = uploaded.getvalue()
            audio_name = uploaded.name
    else:
        recorded = st.audio_input("Record your voice")
        if recorded is not None:
            audio_bytes = recorded.getvalue()
            audio_name = "microphone_recording.wav"

    if audio_bytes is None:
        return

    st.subheader(f"Preview: `{audio_name}`")

    try:
        wav_bytes = decode_to_wav_bytes(audio_bytes, filename=audio_name)
        sr, y_raw = _read_wav_mono(io.BytesIO(wav_bytes))
    except AudioValidationError as err:
        st.error(f"Invalid audio: {err}")
        return

    st.audio(wav_bytes, format="audio/wav")
    fig = plot_waveform(y_raw, sr)
    st.pyplot(fig)
    plt.close(fig)

    if st.button("Analyze", type="primary"):
        try:
            feats = extract_features(io.BytesIO(wav_bytes))
        except AudioValidationError as err:
            st.warning(f"Cannot analyze audio: {err}")
            return

        X_input = pd.DataFrame([feats])[feature_names]
        probs = model.predict_proba(X_input)[0]
        pred_idx = int(np.argmax(probs))
        label = class_labels[pred_idx]
        confidence = float(probs[pred_idx]) * 100.0

        st.subheader("Result")
        if pred_idx == 1:
            st.error(f"**Prediction:** {label}  |  **Confidence:** {confidence:.1f}%")
        else:
            st.success(f"**Prediction:** {label}  |  **Confidence:** {confidence:.1f}%")

        with st.expander("Acoustic Feature Summary"):
            st.write(f"- **Model used:** {artifact.get('model_name', 'Unknown')}")
            st.write(f"- **Sample rate:** {sr} Hz")
            st.write(f"- **Average Pitch:** {feats['pitch_mean_hz']:.1f} Hz")
            st.write(f"- **Average Energy (RMS):** {feats['energy_mean']:.4f}")
            st.write(f"- **Voiced Frame Ratio:** {feats['voiced_ratio'] * 100:.1f}%")


if __name__ == "__main__":
    main()
