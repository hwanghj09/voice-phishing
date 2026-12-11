FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/studio

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 studio

WORKDIR /home/studio/app
COPY requirements.txt ./
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu torchaudio==2.6.0+cpu \
    && python -m pip install -r requirements.txt \
    && python -m pip check

COPY --chown=studio:studio voice_model.py ./
RUN chown studio:studio /home/studio/app
USER studio
ARG MODEL_REVISION=5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18
RUN python voice_model.py --revision "$MODEL_REVISION" \
    && python -c 'from spacy_pkuseg import pkuseg; pkuseg()'

COPY --chown=studio:studio app.py index.html recorder-worklet.js ./
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
