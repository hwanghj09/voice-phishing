"""Chatterbox inference and explicit, one-time model installation."""

import argparse
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import wave

MODEL_REPO = "ResembleAI/chatterbox"
MODEL_DIR = Path(__file__).resolve().parent / ".models"
MODE_FILES = {
    "tts": (
        "ve.pt",
        "t3_mtl23ls_v2.safetensors",
        "s3gen.pt",
        "grapheme_mtl_merged_expanded_v1.json",
    ),
    "sts": ("s3gen.safetensors",),
}
UPLOAD_RATE = 24_000
MAX_SECONDS = 30


class ModelUnavailable(Exception):
    pass


class InvalidAudio(Exception):
    pass


def available(mode):
    return bool(shutil.which("ffmpeg")) and all(
        (MODEL_DIR / name).is_file() for name in MODE_FILES[mode]
    )


def run_ffmpeg(arguments, payload):
    return subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *arguments],
        input=payload,
        capture_output=True,
        check=True,
        timeout=20,
    ).stdout


def trim_reference_edges(pcm, minimum_seconds):
    """Give the model a speech-rich ten-second window with few clipped frames."""
    import numpy as np

    frame_samples = UPLOAD_RATE // 50
    frame_bytes = frame_samples * 2
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    frames = np.pad(samples, (0, -len(samples) % frame_samples)).reshape(-1, frame_samples)
    clipped = (np.abs(frames) >= 32735).mean(axis=1) > 0.01
    energy = np.mean(frames ** 2, axis=1)
    clean = energy[~clipped]
    quiet, strong = np.percentile(clean if len(clean) else energy, [20, 90])
    speech = energy > max(64 ** 2, strong / 120, min(quiet * 5, strong / 7))
    if speech.sum() < 18:
        raise InvalidAudio("기준 음성에서 또렷한 소리를 찾기 어렵습니다. 다시 녹음해 주세요.")
    width = min(len(frames), 500)
    scores = np.convolve(np.where(clipped, -1, speech), np.ones(width), mode="valid")
    best = int(scores.argmax())
    if scores[best] <= 0:
        best = min(len(frames) - width, max(0, int(speech.argmax()) - 8))
    audible_frames = np.flatnonzero(speech[best:best + width]) * frame_bytes
    pcm = pcm[best * frame_bytes:(best + width) * frame_bytes]

    padding = 8 * frame_bytes
    minimum_bytes = round(minimum_seconds * UPLOAD_RATE) * 2
    start = max(0, audible_frames[0] - padding)
    end = min(len(pcm), max(audible_frames[-1] + frame_bytes + padding, start + minimum_bytes))
    start = min(start, end - minimum_bytes)
    return pcm[start:end]


def decode_audio(audio, destination, minimum_seconds, *, trim_reference=False):
    format_name, contents = audio
    try:
        pcm = run_ffmpeg(
            [
                "-protocol_whitelist", "pipe", "-f", format_name, "-i", "pipe:0",
                "-ac", "1", "-ar", str(UPLOAD_RATE), "-t", str(MAX_SECONDS + 0.1),
                "-f", "s16le", "pipe:1",
            ],
            contents,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise InvalidAudio("오디오 파일을 읽을 수 없습니다.") from exc
    duration = len(pcm) / (2 * UPLOAD_RATE)
    if not minimum_seconds <= duration <= MAX_SECONDS:
        raise InvalidAudio(f"오디오 길이는 {minimum_seconds:g}~{MAX_SECONDS}초여야 합니다.")
    if trim_reference:
        pcm = trim_reference_edges(pcm, minimum_seconds)
    with wave.open(str(destination), "wb") as output:
        output.setparams((1, 2, UPLOAD_RATE, 0, "NONE", "not compressed"))
        output.writeframes(pcm)


def text_chunks(text):
    """Keep each model call short, including input without spaces."""
    text = " ".join(text.split())
    while len(text) > 120:
        sentence_ends = re.finditer(r"[.!?。！？]\s+", text[:120])
        boundary = max((match.end() for match in sentence_ends), default=0)
        if boundary < 40:
            boundary = text.rfind(" ", 40, 121)
        if boundary < 40:
            boundary = 120
        yield text[:boundary].strip()
        text = text[boundary:].lstrip()
    if text:
        yield text


@lru_cache(maxsize=2)
def load_model(mode):
    # Chatterbox's multilingual tokenizer can try to fetch a Chinese dictionary
    # even for Korean input. Keep Hub access offline in the inference process.
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    from chatterbox.vc import ChatterboxVC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        cpu_count = os.cpu_count() or 1
        if hasattr(os, "sched_getaffinity"):
            cpu_count = len(os.sched_getaffinity(0))
        torch.set_num_threads(min(4, cpu_count))
    model_class = {"tts": ChatterboxMultilingualTTS, "sts": ChatterboxVC}[mode]
    return model_class.from_local(MODEL_DIR, device)


def generate(mode, reference, text, source, *, exaggeration=0.5, speed=1.0):
    if not available(mode):
        raise ModelUnavailable("이 모드에 필요한 로컬 모델 파일 또는 FFmpeg가 준비되지 않았습니다.")

    with TemporaryDirectory(prefix="voice-studio-") as work:
        reference_path = Path(work) / "reference.wav"
        decode_audio(reference, reference_path, minimum_seconds=3, trim_reference=True)
        if source is not None:
            source_path = Path(work) / "source.wav"
            decode_audio(source, source_path, minimum_seconds=0.5)

        model = load_model(mode)
        import torch
        import torchaudio

        with torch.inference_mode():
            if mode == "tts":
                try:
                    model.prepare_conditionals(str(reference_path), exaggeration=exaggeration)
                    clips = [
                        model.generate(chunk, language_id="ko", exaggeration=exaggeration)
                        for chunk in text_chunks(text)
                    ]
                    pause = clips[0].new_zeros((1, int(model.sr * 0.15)))
                    waveform = torch.cat(
                        [clips[0], *(item for clip in clips[1:] for item in (pause, clip))],
                        dim=-1,
                    )
                finally:
                    model.conds = None
            else:
                try:
                    waveform = model.generate(str(source_path), target_voice_path=str(reference_path))
                finally:
                    model.ref_dict = None

        if not waveform.numel() or not torch.isfinite(waveform).all():
            raise RuntimeError("Model returned invalid audio")
        wav = BytesIO()
        waveform = waveform * (0.96 / waveform.abs().max().clamp_min(0.96))
        torchaudio.save(wav, waveform, model.sr, format="wav")
        arguments = ["-protocol_whitelist", "pipe", "-f", "wav", "-i", "pipe:0"]
        if mode == "tts" and speed != 1.0:
            arguments.extend(["-af", f"atempo={speed:g}"])
        return run_ffmpeg([*arguments, "-b:a", "128k", "-f", "mp3", "pipe:1"], wav.getvalue())


def download(revision):
    from huggingface_hub import snapshot_download

    files = {name for group in MODE_FILES.values() for name in group}
    snapshot_download(
        repo_id=MODEL_REPO, revision=revision, allow_patterns=sorted(files),
        local_dir=MODEL_DIR, token=False, max_workers=2,
    )
    missing = sorted(name for name in files if not (MODEL_DIR / name).is_file())
    if missing:
        raise RuntimeError(f"Missing model files: {', '.join(missing)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the public Chatterbox model files.")
    parser.add_argument("--revision", default="main", help="Hugging Face commit SHA or ref")
    args = parser.parse_args()
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    download(args.revision)
