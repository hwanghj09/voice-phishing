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

## 사용

- 기준 음성은 한 사람이 또렷하게 말하는 3~30초 WAV 또는 MP3 파일을 사용하세요.
- **텍스트 읽기**는 최대 2,000자의 한국어 문장을 지원합니다. 긴 텍스트는 짧게 나눠 생성합니다.
- **음성 변환**은 0.5~30초의 두 번째 WAV 또는 MP3 파일을 받습니다.
- 오디오 파일은 각각 최대 10 MB입니다. 결과는 MP3로 재생하거나 내려받을 수 있습니다.

모든 화자의 동의를 받은 음성을 사용하세요. CPU에서 긴 문장이나 녹음을 처리하는 데 시간이 걸릴 수 있습니다. 입력 샘플의 녹음 품질에 따라 발음과 화자 유사도가 달라집니다.

## 모델 선택

- [OpenVoice V2](https://github.com/myshell-ai/OpenVoice)는 화자의 음색을 분리해 변환하며 한국어 합성에 MeloTTS를 사용합니다. [OpenVoice 논문](https://arxiv.org/abs/2312.01479)
- [Fun-CosyVoice 3](https://github.com/FunAudioLLM/CosyVoice)는 한국어를 포함한 다국어 제로샷 합성을 지원합니다. [Fun-CosyVoice 3 논문](https://arxiv.org/abs/2505.17589)
- [Chatterbox](https://github.com/resemble-ai/chatterbox)는 다국어 텍스트 합성과 음성 변환 진입점을 같은 패키지에서 제공합니다. 이 앱은 한국어 합성에 Multilingual TTS를, 두 번째 녹음의 음색 변환에 Chatterbox VC를 사용합니다. [공식 모델 가중치](https://huggingface.co/ResembleAI/chatterbox)
