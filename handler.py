import base64
import os
import tempfile
from pathlib import Path

import numpy as np
import requests
import runpod
import soundfile as sf
from voxcpm import VoxCPM

MODEL_ID = os.getenv("VOXCPM_MODEL_ID", "openbmb/VoxCPM2")
MODEL = VoxCPM.from_pretrained(MODEL_ID, load_denoiser=False, device="cuda")


def download_reference(url: str) -> str:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    suffix = ".mp3" if "mpeg" in response.headers.get("content-type", "") else ".wav"
    handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    handle.write(response.content)
    handle.close()
    return handle.name


def handler(job):
    payload = job.get("input") or {}
    text = str(payload.get("text", "")).strip()
    reference_url = str(payload.get("reference_audio_url", "")).strip()
    if not text:
        raise ValueError("text is required")
    if not reference_url.startswith(("https://", "http://")):
        raise ValueError("reference_audio_url must be an http(s) URL")

    style = str(payload.get("style", "")).strip()
    if style:
        text = f"({style}){text}"
    cfg = float(payload.get("cfg", 2.8))
    steps = int(payload.get("steps", 15))
    seed = int(payload.get("seed", -1))
    reference_path = download_reference(reference_url)
    try:
        wav = MODEL.generate(
            text=text,
            reference_wav_path=reference_path,
            cfg_value=cfg,
            inference_timesteps=steps,
            seed=None if seed < 0 else seed,
        )
        audio = np.asarray(wav)
        output_path = Path(tempfile.mkstemp(suffix=".wav")[1])
        sf.write(output_path, audio, MODEL.tts_model.sample_rate)
        encoded = base64.b64encode(output_path.read_bytes()).decode("ascii")
        return {
            "format": "wav",
            "mime_type": "audio/wav",
            "sample_rate": MODEL.tts_model.sample_rate,
            "audio_base64": encoded,
        }
    finally:
        Path(reference_path).unlink(missing_ok=True)


runpod.serverless.start({"handler": handler})
