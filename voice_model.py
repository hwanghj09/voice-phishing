"""Chatterbox inference and explicit, one-time model installation."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import math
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
NOISE_RATE = 48_000
MAX_SECONDS = 30
TONE_BANDS = (180, 400, 900, 2000, 4500)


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


def reference_clips(pcm, minimum_seconds):
    """Select a primary prompt and clean, disjoint sections for the speaker encoders."""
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
    minimum_bytes = round(minimum_seconds * UPLOAD_RATE) * 2

    def extract(first, last):
        audible = np.flatnonzero(speech[first:last]) + first
        start = max(first, audible[0] - 8) * frame_bytes
        end = min(len(pcm), last * frame_bytes, max((audible[-1] + 9) * frame_bytes, start + minimum_bytes))
        return pcm[min(start, end - minimum_bytes):end]

    clips = [extract(best, best + width)]
    for first, last in ((0, best), (best + width, len(frames))):
        count = (last - first + width - 1) // width
        boundaries = np.linspace(first, last, count + 1).round().astype(int)
        for begin, end in zip(boundaries, boundaries[1:]):
            if min(end * frame_bytes, len(pcm)) - begin * frame_bytes < minimum_bytes:
                continue
            if not clipped[begin:end].any() and speech[begin:end].mean() >= 0.5:
                clips.append(extract(begin, end))
    return clips


def apply_speech_envelope(samples, gain):
    import numpy as np

    positions = np.arange(len(samples)) * (len(gain) / len(samples))
    envelope = np.interp(positions, np.arange(len(gain)), gain)
    return samples * envelope.astype(np.float32)


def clean_reference(samples, size, active, gain):
    """Check the raw noise floor inside the recording, excluding edge padding."""
    import numpy as np

    frames = samples[:len(samples) // size * size].reshape(-1, size)
    active = active[:len(frames)]
    indices = np.flatnonzero(active)
    if len(indices) < 15:
        return False
    power = np.mean((frames.astype(np.float32) / 32768) ** 2, axis=1)
    internal = slice(indices[0], indices[-1])
    quiet = power[internal][gain[internal] == 0]
    if len(quiet) < 20:
        return False

    def level(values):
        return np.sort(values)[int(len(values) * 0.75)]

    noise = level(quiet)
    return noise <= 0.002 ** 2 and level(power[active]) > noise * 10 ** 3.5


def clean_speech(pcm, is_reference):
    """Suppress noise and preserve the timeline of the original 48 kHz recording."""
    import numpy as np
    from pyrnnoise import rnnoise
    from scipy.ndimage import distance_transform_edt
    from scipy.signal import resample_poly

    samples = np.frombuffer(pcm, dtype="<i2")
    size = rnnoise.FRAME_SIZE
    # Leave headroom for the int16 RNNoise binding and flush its 20 ms delay.
    level = max(1.0, np.abs(samples.astype(np.float32)).max() / 20000)
    padded = np.pad((samples / level).astype(np.int16), (0, -len(samples) % size + 2 * size))
    frames = padded.reshape(-1, size)
    active = np.zeros(len(frames) - 2, dtype=bool)
    audible = np.zeros_like(active)
    state = rnnoise.create()
    try:
        for index, frame in enumerate(frames):
            cleaned, probability = rnnoise.process_mono_frame(state, frame)
            if index >= 2:
                frames[index - 2] = cleaned
                power = np.mean(cleaned.astype(np.float32) ** 2) * level ** 2
                active[index - 2] = probability >= 0.6 and power >= 50 ** 2
                audible[index - 2] = power >= 16 ** 2
    finally:
        rnnoise.destroy(state)

    # Reject isolated clicks, retain consonants and fade over six 10 ms frames.
    runs = active[:-2] & active[1:-1] & active[2:]
    speech = np.zeros_like(active)
    for offset in range(3):
        speech[offset:offset + len(runs)] |= runs
    if speech.sum() < (15 if is_reference else 6):
        label = "기준 음성" if is_reference else "변환할 발화"
        raise InvalidAudio(f"{label}에서 말소리를 찾기 어렵습니다. 마이크 가까이에서 다시 녹음해 주세요.")
    gain = np.clip((22 - distance_transform_edt(~speech)) / 6, 0, 1)
    if is_reference and clean_reference(samples, size, active, gain):
        filtered = resample_poly(samples.astype(np.float32), 1, 2)
    else:
        filtered = resample_poly(padded[:len(samples)].astype(np.float32), 1, 2) * level
    result = apply_speech_envelope(filtered, gain)
    if not is_reference:
        # Suppress decoder noise inside quiet pauses, preserving 90 ms
        # around even faint sounds. Leave the model input unchanged.
        distance = distance_transform_edt(np.pad(~audible, 1))[1:-1]
        gain = np.minimum(gain, np.clip((13 - distance) / 4, 0, 1))
    return np.clip(np.rint(result), -32768, 32767).astype("<i2").tobytes(), gain


def decode_audio(audio, destination, minimum_seconds, *, trim_reference=False):
    format_name, contents = audio
    try:
        pcm = run_ffmpeg(
            [
                "-protocol_whitelist", "pipe", "-f", format_name, "-i", "pipe:0",
                "-ac", "1", "-ar", str(NOISE_RATE), "-t", str(MAX_SECONDS + 0.1),
                "-f", "s16le", "pipe:1",
            ],
            contents,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise InvalidAudio("오디오 파일을 읽을 수 없습니다.") from exc
    duration = len(pcm) / (2 * NOISE_RATE)
    if not minimum_seconds <= duration <= MAX_SECONDS:
        raise InvalidAudio(f"오디오 길이는 {minimum_seconds:g}~{MAX_SECONDS}초여야 합니다.")
    pcm, gain = clean_speech(pcm, trim_reference)
    sections = []
    if trim_reference:
        pcm, *sections = reference_clips(pcm, minimum_seconds)
    with wave.open(str(destination), "wb") as output:
        output.setparams((1, 2, UPLOAD_RATE, 0, "NONE", "not compressed"))
        # A complete 40 ms token covers two 20 ms mel frames. Pad the file
        # used for inference, retaining the original samples for analysis.
        token_bytes = 2 * (UPLOAD_RATE // 25)
        output.writeframes(pcm + bytes(-len(pcm) % token_bytes))
    return pcm, sections, gain


def bandpass(samples, rate, frequency):
    from scipy.signal import lfilter

    omega = 2 * math.pi * frequency / rate
    alpha = math.sin(omega) / (2 * 1.2)
    return lfilter(
        [alpha, 0, -alpha], [1 + alpha, -2 * math.cos(omega), 1 - alpha], samples
    )


@dataclass
class VoiceProfile:
    bands: list[float]
    pause: float | None
    contrast: float
    levels: list[float]


def voice_profile(samples, rate):
    """Measure spectral balance, internal pauses and emphasis in 40 ms frames."""
    import numpy as np

    size = round(rate * 0.04)
    samples = samples[:len(samples) // size * size]
    power = np.mean(samples.reshape(-1, size) ** 2, axis=1)
    audible = power[power >= 0.002 ** 2]
    if len(audible) < 12:
        return None
    strong = np.sort(audible)[int(len(audible) * 0.9)]
    active = power >= max(strong / 100, 0.002 ** 2)
    if active.sum() < 12:
        return None
    bands = []
    for frequency in TONE_BANDS:
        band = bandpass(samples, rate, frequency).reshape(-1, size)
        ratios = np.mean(band[active] ** 2, axis=1) / power[active]
        median = np.sort(ratios)[len(ratios) // 2]
        bands.append(10 * math.log10(max(1e-6, median)))

    speech = np.flatnonzero(power >= max(strong / 500, 0.002 ** 2))
    gaps = np.diff(speech) - 1
    pauses = gaps[(gaps >= 3) & (gaps <= 22)]
    pause = float(np.median(pauses) * 0.04) if len(pauses) >= 2 else None
    db = 10 * np.log10(power[active])
    ordered = np.sort(db)
    contrast = ordered[int(0.8 * len(db))] - ordered[int(0.2 * len(db))]
    levels = np.zeros_like(power)
    levels[active] = db - ordered[len(db) // 2]
    return VoiceProfile(bands, pause, float(contrast), levels.tolist())


def pitch_center(samples, rate):
    """Median pitch in semitones, using the same 50 ms voiced frames as Pages."""
    import numpy as np

    stride = max(1, round(rate / 6000))
    hz = rate / stride
    size = round(hz * 0.05)
    if len(samples) < size * stride:
        return None
    down = samples[:len(samples) // stride * stride].reshape(-1, stride).mean(axis=1)
    frames = np.lib.stride_tricks.sliding_window_view(down, size)[::size // 2]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = frames[np.mean(frames ** 2, axis=1) >= 0.002 ** 2]
    if len(frames) < 8:
        return None
    first, last = math.floor(hz / 450), math.ceil(hz / 65)
    correlation = np.empty((len(frames), last - first + 3))
    for i, lag in enumerate(range(first - 1, last + 2)):
        left, right = frames[:, lag:], frames[:, :-lag]
        power = np.sum(left ** 2 + right ** 2, axis=1)
        correlation[:, i] = 2 * np.sum(left * right, axis=1) / power
    peaks = correlation[:, 1:-1]
    threshold = np.maximum(0.7, 0.9 * correlation.max(axis=1, keepdims=True))
    valid = (peaks >= threshold) & (peaks > correlation[:, :-2]) & (peaks >= correlation[:, 2:])
    voiced = np.flatnonzero(valid.any(axis=1))
    if len(voiced) < 8:
        return None
    index = valid[voiced].argmax(axis=1)
    peak = peaks[voiced, index]
    left = peak - correlation[voiced, index]
    right = peak - correlation[voiced, index + 2]
    lags = first + index + 0.5 * (left - right) / (left + right)
    pitches = np.sort(12 * np.log2(hz / lags))
    if pitches[int(len(lags) * 0.8)] - pitches[int(len(lags) * 0.2)] > 9:
        return None
    return float(pitches[len(lags) // 2])


def match_pitch(waveform, rate, gap, strength):
    import numpy as np
    import torch

    if strength == "original" or abs(gap) < 0.5:
        return waveform
    samples = waveform[0].cpu().numpy()
    weight, limit = (0.8, 2.5) if strength == "strong" else (0.5, 1.5)
    shift = np.clip(gap * weight, -limit, limit)
    shifted_rate = round(rate * 2 ** (shift / 12))
    # Flush the tempo filter with silence and retain the original pause timeline.
    filters = (f"apad=pad_len={rate // 4},asetrate={shifted_rate},aresample={rate},"
               f"atempo={rate / shifted_rate},atrim=end_sample={len(samples)}")
    output = run_ffmpeg([
        "-protocol_whitelist", "pipe", "-f", "f32le", "-ar", str(rate), "-ac", "1",
        "-i", "pipe:0", "-af", filters, "-f", "f32le", "pipe:1",
    ], samples.astype("<f4", copy=False).tobytes())
    shifted = np.frombuffer(output, dtype="<f4")
    if len(shifted) != len(samples) or not np.isfinite(shifted).all():
        return waveform
    return torch.from_numpy(shifted.copy()).unsqueeze(0)


def match_tone(waveform, rate, target, strength="original"):
    import numpy as np
    import torch

    if target is None:
        return waveform
    samples = waveform[0].cpu().numpy()
    current = voice_profile(samples, rate)
    if current is None:
        return waveform
    result = samples.copy()
    limit = {"emphasis": 0, "original": 2, "balanced": 3, "strong": 4}[strength]
    for frequency, difference in zip(TONE_BANDS, np.subtract(target.bands, current.bands)):
        if not limit or abs(difference) < 0.5:
            continue
        db = np.clip(difference * limit / 4, -limit, limit)
        result += (10 ** (db / 20) - 1) * bandpass(samples, rate, frequency)
    difference = target.contrast - current.contrast
    if current.contrast >= 2 and abs(difference) >= 1:
        slope = np.clip(0.5 * difference / current.contrast, -0.3, 0.3)
        gains = 10 ** (np.clip(slope * np.asarray(current.levels), -2, 2) / 20)
        centers = (np.arange(len(gains)) + 0.5) * round(rate * 0.04)
        result *= np.interp(np.arange(len(result)), centers, gains)
    result *= np.linalg.norm(samples) / np.linalg.norm(result)
    return torch.from_numpy(result).unsqueeze(0)


def conversion_output(model, waveform, reference, tone, source_gain, strength):
    """Rank postprocessed versions of one decode against the pooled reference."""
    import numpy as np
    import torch

    rate = model.sr
    samples = waveform[0].cpu().numpy()
    gap = 0
    if strength != "original":
        target = pitch_center(reference, UPLOAD_RATE)
        current = pitch_center(samples, rate)
        if target is not None and current is not None:
            gap = target - current

    def render(level):
        if level == "unfiltered":
            output = waveform
        elif level in ("tone_only", "emphasis"):
            output = match_tone(waveform, rate, tone, "strong" if level == "tone_only" else "emphasis")
        else:
            shifted = match_pitch(waveform, rate, gap, level)
            output = match_tone(shifted, rate, tone, level)
        if abs(len(samples) / rate - len(source_gain) / 100) < 0.15:
            masked = apply_speech_envelope(output[0].cpu().numpy(), source_gain)
            output = torch.from_numpy(masked).unsqueeze(0)
        return output

    if strength != "auto":
        return render(strength)

    candidates = ["balanced", "original", "strong"]
    if abs(gap) >= 0.5:
        candidates.append("tone_only")
    if tone is not None:
        candidates.extend(["unfiltered", "emphasis"])
    return best_timbre(model, waveform, model.ref_dict["embedding"], candidates, render)


def reading_output(model, waveform, tone):
    """Compare tone and dynamics per phrase without shifting TTS pitch."""
    if tone is None:
        return waveform

    def render(level):
        return waveform if level == "unfiltered" else match_tone(waveform, model.sr, tone, level)

    return best_timbre(model, waveform, model.conds.gen["embedding"],
                       ["original", "strong", "emphasis", "unfiltered"], render)


def best_timbre(model, waveform, target_embedding, candidates, render):
    import numpy as np
    import torchaudio
    from torch.nn.functional import cosine_similarity

    rate = model.sr
    samples = waveform[0].cpu().numpy()
    count = math.ceil(len(samples) / (10 * rate))
    ranges = []
    step = round(rate * 0.04)
    for i in range(count):
        start, end = i * len(samples) // count, (i + 1) * len(samples) // count
        frames = samples[start:end - (end - start) % step].reshape(-1, step)
        active = np.count_nonzero(np.mean(frames ** 2, axis=1) >= 0.002 ** 2)
        if active >= 6 and end - start >= rate * 0.5:
            ranges.append((start, end, active))
    if not ranges:
        return render(candidates[0])

    best, highest = None, -math.inf
    for level in candidates:
        output = render(level)
        score = 0
        for start, end, active in ranges:
            audio = torchaudio.functional.resample(output[:, start:end], rate, 16000)
            vector = model.s3gen.speaker_encoder.inference(audio.to(target_embedding))
            score += active * cosine_similarity(target_embedding, vector, dim=-1).item()
        if best is None:
            best = output
        if math.isfinite(score) and score > highest:
            best, highest = output, score
    return best


def enrich_speaker(model, mode, sections, prompt_frames):
    """Pool speaker vectors while preserving the prompt's speech tokens and mel frames."""
    import numpy as np
    import torch
    import torchaudio
    from torch.nn.functional import cosine_similarity, normalize

    reference = model.conds.gen if mode == "tts" else model.ref_dict
    primary = reference["embedding"]
    pooled = normalize(primary, dim=-1)
    if mode == "tts":
        speaker = model.conds.t3.speaker_emb
    for pcm in sections:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        audio = torchaudio.functional.resample(torch.from_numpy(samples), UPLOAD_RATE, 16000)
        vector = model.s3gen.speaker_encoder.inference(audio[None].to(model.device))
        agreement = cosine_similarity(primary, vector, dim=-1).item()
        if not math.isfinite(agreement) or agreement <= 0:
            continue
        weight = agreement ** 2 * min(1, len(samples) / prompt_frames)
        pooled = pooled + weight * normalize(vector, dim=-1)
        if mode == "tts":
            extra = model.ve.embeds_from_wavs([audio.numpy()], sample_rate=16000)
            if np.isfinite(extra).all():
                speaker = speaker + weight * torch.from_numpy(extra).to(model.device)
    reference["embedding"] = normalize(pooled, dim=-1) * primary.norm(dim=-1, keepdim=True)
    if mode == "tts":
        model.conds.t3.speaker_emb = normalize(speaker, dim=-1)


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


def reading_groups(text, typical_pause):
    if typical_pause is None:
        for chunk in text_chunks(text):
            yield chunk, 0.15
        return
    sentence_pause = min(0.45, 0.17 + (typical_pause - 0.17) * 0.65)
    for paragraph in text.splitlines():
        sentences = re.split(r"(?<=[.!?。！？])\s+", paragraph.strip())
        for index, sentence in enumerate(sentences):
            chunks = list(text_chunks(sentence))
            for part, chunk in enumerate(chunks):
                if part < len(chunks) - 1:
                    pause = 0.05
                elif index == len(sentences) - 1:
                    pause = sentence_pause + 0.14
                elif chunk.endswith(("?", "!", "？", "！")):
                    pause = sentence_pause + 0.04
                else:
                    pause = sentence_pause
                yield chunk, pause


def edge_silence(clip, rate, *, leading):
    """Count complete 10 ms quiet frames without trimming any speech."""
    import torch

    step = round(rate * 0.01)
    limit = min(clip.shape[-1] // step, 50) * step
    if not limit:
        return 0
    edge = clip[0, :limit] if leading else clip[0, -limit:].flip(0)
    power = edge.reshape(-1, step).square().mean(dim=1)
    audible = torch.nonzero(power >= 0.001 ** 2)
    return int(audible[0, 0]) * step if len(audible) else limit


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
    model = model_class.from_local(MODEL_DIR, device)
    if mode == "sts":
        model.s3gen.flow.decoder.inference_cfg_rate = 0.9
    return model


def generate(mode, reference, text, source, *, exaggeration=0.5, speed=1.0, strength="auto"):
    if not available(mode):
        raise ModelUnavailable("이 모드에 필요한 로컬 모델 파일 또는 FFmpeg가 준비되지 않았습니다.")

    with TemporaryDirectory(prefix="voice-studio-") as work:
        reference_path = Path(work) / "reference.wav"
        prompt, sections, _ = decode_audio(reference, reference_path, minimum_seconds=3, trim_reference=True)
        if mode == "sts":
            source_path = Path(work) / "source.wav"
            source_pcm, _, source_gain = decode_audio(source, source_path, minimum_seconds=0.5)

        model = load_model(mode)
        import numpy as np
        import torch
        import torchaudio

        samples = np.frombuffer(prompt, dtype="<i2").astype(np.float32) / 32768
        tone = voice_profile(samples, UPLOAD_RATE)
        with torch.inference_mode():
            if mode == "tts":
                try:
                    model.prepare_conditionals(str(reference_path), exaggeration=exaggeration)
                    if sections:
                        enrich_speaker(model, mode, sections, len(samples))
                    clips = []
                    typical_pause = tone.pause if tone else None
                    pending_gap = 0
                    for chunk, pause in reading_groups(text, typical_pause):
                        clip = model.generate(chunk, language_id="ko", exaggeration=exaggeration)
                        clip = reading_output(model, clip, tone)
                        if pending_gap > 0 and typical_pause:
                            pending_gap -= edge_silence(clip, model.sr, leading=True)
                        if pending_gap > 0:
                            clips.append(clip.new_zeros((1, pending_gap)))
                        clips.append(clip)
                        pending_gap = round(model.sr * pause)
                        if typical_pause:
                            pending_gap -= edge_silence(clip, model.sr, leading=False)
                    waveform = torch.cat(clips, dim=-1)
                finally:
                    model.conds = None
            else:
                try:
                    model.set_target_voice(str(reference_path))
                    if sections:
                        enrich_speaker(model, mode, sections, len(samples))
                    converted = model.generate(str(source_path))
                    source_length = round(len(source_pcm) * model.sr / (2 * UPLOAD_RATE))
                    waveform = conversion_output(
                        model, converted[:, :source_length], samples, tone, source_gain, strength,
                    )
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
