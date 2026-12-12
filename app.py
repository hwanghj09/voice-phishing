import asyncio
import logging
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from starlette.requests import Request
from starlette.responses import JSONResponse

import voice_model

app = FastAPI()
MAX_AUDIO = 10 * 1024 * 1024
logger = logging.getLogger(__name__)
generation_slot = asyncio.Semaphore(1)


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    if request.method == "POST" and request.url.path == "/api/generate":
        try:
            size = int(request.headers.get("content-length", "0"))
        except ValueError:
            size = 0
        if size <= 0:
            return JSONResponse({"detail": "파일 크기를 확인할 수 없습니다."}, status_code=411)
        if size > 2 * MAX_AUDIO + 65536:
            return JSONResponse({"detail": "파일당 최대 10 MB까지 업로드할 수 있습니다."}, status_code=413)
    return await call_next(request)


@app.get("/")
async def index():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/recorder-worklet.js")
@app.get("/live.js")
@app.get("/live-worklet.js")
@app.get("/timbre-worklet.js")
async def audio_script(request: Request):
    return FileResponse(Path(__file__).with_name(request.url.path.split("/")[-1]), media_type="text/javascript")


@app.get("/live-timbre.bin")
async def timbre_weights():
    return FileResponse(Path(__file__).with_name("live-timbre.bin"), media_type="application/octet-stream")


@app.get("/api/status")
async def status():
    return {"models": {mode: voice_model.available(mode) for mode in voice_model.MODE_FILES}}


async def audio_part(upload: UploadFile):
    contents = await upload.read(MAX_AUDIO + 1)
    if len(contents) > MAX_AUDIO:
        raise HTTPException(413, "파일당 최대 10 MB까지 업로드할 수 있습니다.")
    if contents.startswith(b"RIFF") and contents[8:12] == b"WAVE":
        return "wav", contents
    if contents.startswith(b"ID3") or (
        len(contents) >= 2 and contents[0] == 0xFF and contents[1] & 0xE0 == 0xE0
    ):
        return "mp3", contents
    raise HTTPException(422, "WAV 또는 MP3 오디오 파일을 선택해 주세요.")


@app.post("/api/generate")
async def generate(
    mode: Literal["tts", "sts"] = Form(),
    consent: bool = Form(),
    reference: UploadFile = File(),
    text: str = Form(""),
    source: UploadFile | None = File(None),
    exaggeration: float = Form(0.5, ge=0.3, le=0.7),
    speed: float = Form(1.0, ge=0.85, le=1.15),
):
    if not consent:
        raise HTTPException(422, "모든 화자의 사용 동의를 확인해 주세요.")
    text = text.strip()
    if mode == "tts" and not 1 <= len(text) <= 2000:
        raise HTTPException(422, "읽을 텍스트를 1~2,000자로 입력해 주세요.")
    if mode == "sts" and source is None:
        raise HTTPException(422, "변환할 발화 파일을 선택해 주세요.")
    reference_part = await audio_part(reference)
    source_part = await audio_part(source) if mode == "sts" else None
    if generation_slot.locked():
        raise HTTPException(429, "다른 음성을 생성하고 있습니다. 잠시 후 다시 시도해 주세요.")
    try:
        async with generation_slot:
            generated = await asyncio.to_thread(
                voice_model.generate, mode, reference_part, text, source_part,
                exaggeration=exaggeration, speed=speed,
            )
    except voice_model.InvalidAudio as exc:
        raise HTTPException(422, str(exc)) from exc
    except voice_model.ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception:
        logger.exception("Local generation failed for mode %s", mode)
        raise HTTPException(500, "로컬 모델이 음성을 생성하지 못했습니다.") from None
    return Response(generated, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})
