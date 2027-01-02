from __future__ import annotations

import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import (
    AudioValidationError,
    decode_to_wav_bytes,
    encode_mono_wav,
    extract_features_from_array,
    load_and_trim_audio,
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
@st.cache_data(show_spinner=False)
def prepare_audio(
    wav_bytes: bytes, audio_name: str, close_mic_only: bool
) -> tuple[int, np.ndarray]:
    sr, _, y_voice = load_and_trim_audio(
        io.BytesIO(wav_bytes), filename=audio_name, close_mic_only=close_mic_only
    )
    return sr, y_voice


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
        close_mic_only = st.checkbox(
            "Close-mic filter (ignore distant/outside audio)",
            value=False,
            help="Enable for distant/noisy recordings; leave unchecked for quiet studio files.",
        )
        if uploaded is not None:
            audio_bytes = uploaded.getvalue()
            audio_name = uploaded.name
    else:
        st.caption(
            "Speak **very close to the microphone**. Outside and distant background sounds are filtered out."
        )
        recorded = st.audio_input("Record your voice")
        close_mic_only = st.checkbox(
            "Close-mic only (ignore outside & background audio)",
            value=True,
        )
        if recorded is not None:
            audio_bytes = recorded.getvalue()
            audio_name = "microphone_recording.wav"

    if audio_bytes is None:
        return
    if len(audio_bytes) < 100:
        st.error("**No voice detected.** The selected recording is empty.")
        return

    try:
        wav_bytes = decode_to_wav_bytes(audio_bytes, filename=audio_name)
        sr, y_voice = prepare_audio(wav_bytes, audio_name, close_mic_only)
    except AudioValidationError as err:
        message = str(err)
        if (
            "voice" in message.lower()
            or "silent" in message.lower()
            or "empty" in message.lower()
            or "too short" in message.lower()
            or "could not read" in message.lower()
            or "valid audio" in message.lower()
        ):
            st.error(f"**No close-range voice detected.** {message}")
        else:
            st.error(message)
        return

    st.caption("Filtered close-mic voice preview (outside noise removed):")
    st.audio(encode_mono_wav(y_voice, sr), format="audio/wav")

    if st.button("Analyze", type="primary"):
        try:
            feats = extract_features_from_array(
                y_voice, sr, close_mic_only=close_mic_only
            )
        except AudioValidationError as err:
            st.error(f"No close-range voice detected: {err}")
            return

        X_input = pd.DataFrame([feats])[feature_names]
        probs = model.predict_proba(X_input)[0]
        pred_class = int(model.predict(X_input)[0])
        pred_idx = int(np.flatnonzero(model.classes_ == pred_class)[0])
        label = class_labels[pred_class]
        confidence = float(probs[pred_idx]) * 100.0

        st.subheader("Result")
        if pred_class == 1:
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
