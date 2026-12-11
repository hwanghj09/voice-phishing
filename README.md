---
title: 보이스 스튜디오
sdk: docker
app_port: 7860
---

# 보이스 스튜디오

기준 음성의 음색으로 한국어 문장을 읽거나, 다른 녹음의 발화 내용을 유지하면서 음색을 바꾸는 웹 앱입니다. 모델 다운로드를 마친 뒤에는 브라우저가 앱에 보낸 녹음과 텍스트를 앱이 실행 중인 컴퓨터에서 처리합니다. API 키는 필요하지 않습니다.

## 설치와 실행

Python 3.12와 FFmpeg가 필요합니다. 아래는 Linux CPU 실행 예시입니다. 첫 설치에 패키지 저장소와 Hugging Face 연결이 필요합니다.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0+cpu' 'torchaudio==2.6.0+cpu'
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python voice_model.py
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 3000
```

모델은 `.models/`에 저장합니다. 특정 Hugging Face 커밋을 재현하려면 `voice_model.py --revision <commit-sha>`를 사용하세요. 설치 시 Cloud 프록시를 사용한다면 `huggingface.co`와 가중치 다운로드 리디렉션을 처리하는 `cas-bridge.xethub.hf.co` 접근이 필요합니다. 모델 파일이 이미 준비된 환경은 서버 실행 단계부터 사용할 수 있습니다.

## Docker 이미지

GitHub Actions는 `main`에 푸시할 때 웹앱, FFmpeg, 기준 버전의 Chatterbox 가중치를 포함한 CPU 이미지를 빌드합니다. 웹과 모델 상태를 확인한 뒤 `ghcr.io/hwanghj09/voice-phishing`에 커밋 SHA와 `latest` 태그로 발행합니다.

```sh
docker run --rm -p 127.0.0.1:7860:7860 ghcr.io/hwanghj09/voice-phishing:latest
```

패키지 접근 권한이 필요하면 GitHub Container Registry에 먼저 로그인하세요. 외부에서 마이크 녹음을 사용하려면 컨테이너를 HTTPS로 제공하는 호스팅에 배포하세요.

## Hugging Face Spaces 배포

1. Hugging Face에 Docker Space를 만듭니다. Space의 Settings → Trusted Publishers에 GitHub 저장소 `hwanghj09/voice-phishing`, 브랜치 `main`, 워크플로 `deploy-space.yml`을 등록합니다.
2. GitHub Actions에서 **보이스 스튜디오 웹 배포**를 열고 `space_id`에 `소유자/스페이스이름`을 넣어 실행합니다. 이후 `main`에 푸시할 때 자동 배포하려면 GitHub 저장소의 Actions 변수 `HF_SPACE_ID`에 같은 값을 지정합니다.

Space가 Docker 이미지를 빌드하는 동안 Chatterbox 모델을 받습니다. Space의 직접 접속 주소를 열면 HTTPS에서 마이크 녹음을 사용할 수 있습니다.

## 사용

- 기준 음성과 변환할 발화는 브라우저에서 직접 녹음해 미리 듣거나 WAV·MP3 파일로 올릴 수 있습니다. 마이크 녹음은 localhost 또는 HTTPS에서 작동하며 30초에 자동 종료됩니다.
- 기준 음성은 한 사람이 또렷하게 말하는 3~30초를 사용하세요. 조용한 곳에서 10초 정도 녹음해 보세요. 앱은 기준 음성 앞뒤의 무음을 줄여 실제 발화를 모델에 전달합니다.
- **텍스트 읽기**는 최대 2,000자의 한국어 문장을 지원합니다. 생성할 때 억양 강도를 선택하고 말하는 속도를 0.85~1.15배로 조정할 수 있습니다. 긴 텍스트는 짧게 나눠 생성합니다.
- **음성 변환**은 0.5~30초의 두 번째 WAV 또는 MP3 파일을 받습니다. 원하는 억양과 쉼으로 읽은 발화를 사용하면 그 발화의 흐름을 살리면서 음색을 바꿀 수 있습니다.
- 오디오 파일은 각각 최대 10 MB입니다. 결과는 MP3로 재생하거나 내려받을 수 있습니다.

모든 화자의 동의를 받은 음성을 사용하세요. CPU에서 긴 문장이나 녹음을 처리하는 데 시간이 걸릴 수 있습니다. 입력 샘플의 녹음 품질에 따라 발음과 화자 유사도가 달라집니다.

## 모델 선택

- [OpenVoice V2](https://github.com/myshell-ai/OpenVoice)는 화자의 음색을 분리해 변환하며 한국어 합성에 MeloTTS를 사용합니다. [OpenVoice 논문](https://arxiv.org/abs/2312.01479)
- [Fun-CosyVoice 3](https://github.com/FunAudioLLM/CosyVoice)는 한국어를 포함한 다국어 제로샷 합성을 지원합니다. [Fun-CosyVoice 3 논문](https://arxiv.org/abs/2505.17589)
- [Chatterbox](https://github.com/resemble-ai/chatterbox)는 다국어 텍스트 합성과 음성 변환 진입점을 같은 패키지에서 제공합니다. 이 앱은 한국어 합성에 Multilingual TTS를, 두 번째 녹음의 음색 변환에 Chatterbox VC를 사용합니다. [공식 모델 가중치](https://huggingface.co/ResembleAI/chatterbox)
