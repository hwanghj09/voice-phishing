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

## GitHub Pages 배포

`main`에 푸시하면 GitHub Actions가 웹 화면과 [Chatterbox 다국어 V3 기반 ONNX 모델](https://huggingface.co/Masterx/chatterbox-multilingual-v3-ONNX)을 [GitHub Pages](https://hwanghj09.github.io/voice-phishing/)에 배포합니다. Actions에서 음성 인코더와 디코더를 4비트로 양자화해 Pages 용량에 맞춥니다. 음성 녹음, 텍스트 읽기, 음성 변환, MP3 인코딩은 브라우저에서 실행하며 입력 음성과 텍스트는 서버로 보내지 않습니다.

처음 생성할 때는 음성 변환에 약 407 MB, 텍스트 읽기에 약 830 MB의 모델을 받습니다. 처리 시간과 재사용 여부는 브라우저와 메모리, 브라우저 캐시에 따라 달라집니다. Pages 버전은 가중치와 추론 방식이 로컬 Python 버전과 달라 결과에 차이가 있을 수 있습니다.

첫 생성의 준비 시간을 줄이기 위해 빌드할 때 음성 디코더의 반복 연산을 ONNX `Loop`로 묶습니다. 첫 단계에서 공통 데이터를 만들고 나머지 9단계에서 같은 연산 구조를 재사용합니다. 총 10단계와 각 단계의 가중치는 그대로 유지합니다. 빌드는 난수를 고정한 두 가지 길이의 테스트 입력으로 변경 전후의 출력 파형을 비교하며, 샘플 하나라도 다르면 배포를 중단합니다. 실제 음성 생성에서는 난수를 고정하지 않습니다.

지원하는 브라우저는 음성 추론에 최대 네 개의 CPU 스레드를 사용합니다. 첫 방문에는 이 설정을 적용하기 위해 페이지가 한 차례 다시 열릴 수 있습니다. 같은 기준 음성으로 작업하거나 직전 결과의 말하기 속도만 바꾸면 열린 탭에서 분석이나 합성 결과를 재사용합니다.

GitHub Pages에서 **텍스트 읽기**와 **음성 변환**을 마치면 **음색 강화**를 선택할 수 있습니다. 첫 생성에서 만든 발화 토큰을 그대로 사용하고, 기준 녹음에 긴 쉼이 있으면 해당 쉼을 줄여 두 번째 후보를 합성합니다. 발화 구간마다 기준 화자와의 특징 벡터 유사도를 비교해 점수가 높아진 구간만 교체합니다. 0.5초보다 짧거나 길이가 달라진 구간은 기존 음성을 유지합니다. 비교에는 추가 처리 시간이 들며, 결과는 녹음과 문장에 따라 다릅니다. 개선된 후보가 있으면 기존 음성과 번갈아 들어 보고 선택한 버전을 내려받을 수 있습니다.

Pages의 텍스트 읽기는 숫자, 날짜, 시각을 한국어 읽기로 바꾸고 문장과 문단의 쉼을 반영합니다. 음성 변환에서 긴 발화는 조용한 지점에서 나누어 연결합니다.

두 모드 모두 말소리가 또렷한 구간을 최대 10초까지 골라 화자의 음색을 분석합니다. 합성에 매번 쓰이는 기준 오디오는 최대 6초로 제한합니다. 텍스트 읽기에는 [Chatterbox V3 가중치](https://huggingface.co/ResembleAI/chatterbox/tree/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18)에서 가져온 화자 인코더와 투영층을 추가로 사용합니다. 분석 구간이 3개 이하면 기존 텍스트 합성 방식을 유지하며, 4개부터 화자 정보를 점차 반영해 7개 이상이면 모두 반영합니다. 평소 말투로 쉬는 시간을 짧게 두고 8~10초 녹음하는 것을 권장합니다.

## 사용

- 기준 음성과 변환할 발화는 브라우저에서 직접 녹음해 미리 듣거나 WAV·MP3 파일로 올릴 수 있습니다. 마이크 녹음은 localhost 또는 HTTPS에서 작동하며 30초에 자동 종료됩니다.
- 기준 음성은 한 사람이 또렷하게 말하는 3~30초를 사용하세요. 조용한 곳에서 10초 정도 녹음해 보세요. 앱은 기준 음성 앞뒤의 무음을 줄여 실제 발화를 모델에 전달합니다.
- **텍스트 읽기**는 최대 2,000자의 한국어 문장을 지원합니다. 생성할 때 억양 강도를 선택하고 말하는 속도를 0.85~1.15배로 조정할 수 있습니다. 긴 텍스트는 짧게 나눠 생성합니다.
- **음성 변환**은 0.5~30초의 두 번째 WAV 또는 MP3 파일을 받습니다. 원하는 억양과 쉼으로 읽은 발화를 사용하면 그 발화의 흐름을 살리면서 음색을 바꿀 수 있습니다.
- 오디오 파일은 각각 최대 10 MB입니다. 기준 음성이 길면 소리가 과도하게 커서 찌그러진 구간을 가급적 피합니다. 출력할 때 큰 피크가 잘리지 않도록 전체 레벨을 조절하고 128 kbps MP3로 저장합니다.

모든 화자의 동의를 받은 음성을 사용하세요. CPU에서 긴 문장이나 녹음을 처리하는 데 시간이 걸릴 수 있습니다. 입력 샘플의 녹음 품질에 따라 발음과 화자 유사도가 달라집니다.

## 모델 선택

- [OpenVoice V2](https://github.com/myshell-ai/OpenVoice)는 화자의 음색을 분리해 변환하며 한국어 합성에 MeloTTS를 사용합니다. [OpenVoice 논문](https://arxiv.org/abs/2312.01479)
- [Fun-CosyVoice 3](https://github.com/FunAudioLLM/CosyVoice)는 한국어를 포함한 다국어 제로샷 합성을 지원합니다. [Fun-CosyVoice 3 논문](https://arxiv.org/abs/2505.17589)
- [Chatterbox](https://github.com/resemble-ai/chatterbox)는 다국어 텍스트 합성과 음성 변환 진입점을 같은 패키지에서 제공합니다. 이 앱은 한국어 합성에 Multilingual TTS를, 두 번째 녹음의 음색 변환에 Chatterbox VC를 사용합니다. [공식 모델 가중치](https://huggingface.co/ResembleAI/chatterbox)
