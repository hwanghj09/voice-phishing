const panel = document.querySelector('#live-panel');
const toggle = panel.querySelector('#live-toggle');
const status = panel.querySelector('#live-status');
const level = panel.querySelector('#live-level');
const scope = panel.querySelector('#live-scope');
const ctx = scope.getContext('2d');
const pitch = panel.querySelector('#live-pitch');
const tone = panel.querySelector('#live-tone');
const volume = panel.querySelector('#live-volume');
const presets = panel.querySelectorAll('[data-pitch]');
const strength = panel.querySelector('#live-strength');
const voices = panel.querySelectorAll('[data-voice]');
const kind = panel.querySelector('#live-kind');
const ai = panel.querySelector('#live-ai');
let selected = voices[0];
let manualSettings = { pitch: '-3', tone: '-2' };
let aiSettings = { pitch: pitch.value, tone: tone.value };
let live;

async function prepareTimbre(context, signal) {
  const [response] = await Promise.all([
    fetch('./live-timbre.bin', { signal }),
    context.audioWorklet.addModule('./timbre-worklet.js'),
  ]);
  if (!response.ok) throw new Error('Missing timbre model');
  const weights = new Float32Array(await response.arrayBuffer());
  if (weights.length !== 12512 || !weights.every(Number.isFinite)) throw new Error('Invalid timbre model');
  return weights;
}

function updateSound() {
  const signed = value => Number(value) > 0 ? '+' + value : value;
  panel.querySelector('#pitch-out').value = signed(pitch.value) + ' 반음';
  panel.querySelector('#tone-out').value = signed(tone.value) + ' dB';
  panel.querySelector('#volume-out').value = volume.value + '%';
  panel.querySelector('#strength-out').value = strength.value + '%';
  for (const voice of voices) voice.setAttribute('aria-pressed', String(voice === selected));
  for (const preset of presets) {
    preset.setAttribute('aria-pressed', String(pitch.value === preset.dataset.pitch && tone.value === preset.dataset.tone));
  }
  if (!live?.node) return;
  const now = live.context.currentTime;
  if (live.timbre) {
    live.timbre.parameters.get('voice').setValueAtTime(ai.hidden ? 0 : Number(selected.dataset.voice), now);
    live.timbre.parameters.get('strength').setValueAtTime(strength.valueAsNumber / 100, now);
  }
  const name = selected.firstChild.textContent;
  status.textContent = ai.hidden ? '마이크 켜짐 · 수동 조절' : '마이크 켜짐 · AI 가상 음색 ' + name;
  live.node.parameters.get('semitones').setValueAtTime(pitch.valueAsNumber, now);
  live.low.gain.setTargetAtTime(-tone.valueAsNumber * 0.5, now, 0.015);
  live.high.gain.setTargetAtTime(tone.valueAsNumber, now, 0.015);
  live.volume.gain.setTargetAtTime(volume.valueAsNumber / 100, now, 0.015);
}

function draw(samples) {
  const { width, height } = scope;
  ctx.clearRect(0, 0, width, height);
  ctx.beginPath();
  ctx.lineWidth = 3;
  ctx.strokeStyle = samples ? '#d6fc6d' : '#657360';
  if (!samples) {
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
  } else {
    for (let i = 0; i < samples.length; i++) {
      const amplitude = Math.max(-1, Math.min(1, samples[i] * 3));
      ctx.lineTo(i * width / (samples.length - 1), (1 - amplitude) * height / 2);
    }
  }
  ctx.stroke();
}

function showInput(session, analyser) {
  const samples = new Float32Array(analyser.fftSize);
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const refresh = () => {
    analyser.getFloatTimeDomainData(samples);
    let peak = 0;
    for (const sample of samples) peak = Math.max(peak, Math.abs(sample));
    level.textContent = peak < 0.0001 ? '−∞ dB' : Math.round(20 * Math.log10(peak)) + ' dB';
    draw(samples);
  };
  refresh();
  session.meter = setInterval(refresh, reducedMotion ? 500 : 50);
}

function stop(message = '마이크를 껐습니다.') {
  const session = live;
  if (!session) return;
  live = null;
  session.abort.abort();
  clearInterval(session.meter);
  session.stream?.getTracks().forEach(track => track.stop());
  session.node?.disconnect();
  session.timbre?.disconnect();
  kind.disabled = false;
  session.context?.close().catch(() => {});
  toggle.textContent = '실시간 변환 시작';
  toggle.dataset.running = 'false';
  level.textContent = '대기 중';
  status.textContent = message;
  draw();
}

async function start() {
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode || !window.AudioContext) {
    status.textContent = 'HTTPS 또는 localhost에서 마이크와 실시간 오디오를 지원하는 브라우저로 열어 주세요.';
    return;
  }
  document.querySelectorAll('audio').forEach(audio => audio.pause());
  const session = { abort: new AbortController() };
  live = session;
  toggle.textContent = '마이크 요청 취소';
  status.textContent = '마이크 권한을 확인하고 있습니다.';
  try {
    const context = new AudioContext({ latencyHint: 'interactive' });
    session.context = context;
    const ready = Promise.all([
      context.resume(), context.audioWorklet.addModule('./live-worklet.js'),
      prepareTimbre(context, session.abort.signal).catch(() => null),
    ]);
    ready.catch(() => {}); // The user may cancel while the permission prompt is open.
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, autoGainControl: false, noiseSuppression: false },
    });
    if (live !== session) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    session.stream = stream;
    const track = stream.getAudioTracks()[0];
    track.onended = () => {
      if (live === session) stop('마이크 연결이 끊어졌습니다.');
    };
    const [, , weights] = await ready;
    if (live !== session) return;
    if (track.readyState === 'ended') return stop('마이크 연결이 끊어졌습니다.');
    if (!weights && !ai.hidden) return stop('AI 음색을 불러오지 못했습니다. 다시 시작하거나 수동 조절로 전환해 주세요.');

    const mic = context.createMediaStreamSource(stream);
    const analyser = context.createAnalyser();
    analyser.fftSize = 1024;
    const mono = { channelCount: 1, channelCountMode: 'explicit', outputChannelCount: [1] };
    const failed = () => {
      if (live === session) stop('오디오 처리 중 오류가 발생했습니다. 다시 시작해 주세요.');
    };
    session.node = new AudioWorkletNode(context, 'live-pitch', mono);
    session.node.onprocessorerror = failed;
    if (weights) {
      session.timbre = new AudioWorkletNode(context, 'live-timbre', {
        ...mono, processorOptions: { weights },
      });
      session.timbre.onprocessorerror = failed;
    } else {
      kind.disabled = true;
    }
    session.low = new BiquadFilterNode(context, { type: 'lowshelf', frequency: 320 });
    session.high = new BiquadFilterNode(context, { type: 'highshelf', frequency: 2200 });
    session.volume = new GainNode(context, { gain: 0 });
    const limiter = new DynamicsCompressorNode(context, {
      threshold: -10, knee: 4, ratio: 12, attack: 0.003, release: 0.12,
    });
    updateSound();
    mic.connect(analyser);
    const transformed = session.timbre ? analyser.connect(session.timbre) : analyser;
    transformed.connect(session.node).connect(session.low).connect(session.high)
      .connect(limiter).connect(session.volume).connect(context.destination);
    showInput(session, analyser);
    toggle.dataset.running = 'true';
    toggle.textContent = '실시간 변환 종료';
  } catch (error) {
    if (live !== session) return;
    stop(error.name === 'NotAllowedError' ? '브라우저에서 마이크 사용을 허용해 주세요.'
      : error.name === 'NotFoundError' ? '연결된 마이크를 찾을 수 없습니다.'
      : '실시간 변환을 시작할 수 없습니다. 마이크 연결을 확인하고 다시 시도해 주세요.');
  }
}

kind.addEventListener('click', () => {
  const settings = { pitch: pitch.value, tone: tone.value };
  if (ai.hidden) manualSettings = settings;
  else aiSettings = settings;
  ai.hidden = !ai.hidden;
  panel.querySelector('#live-presets').hidden = !ai.hidden;
  panel.querySelector('#voice-title').textContent = ai.hidden ? '수동 조절' : 'AI 가상 음색';
  kind.textContent = ai.hidden ? 'AI 음색으로 전환' : '수동 조절로 전환';
  const next = ai.hidden ? manualSettings : aiSettings;
  pitch.value = next.pitch;
  tone.value = next.tone;
  if (!live) status.textContent = '';
  updateSound();
});
for (const voice of voices) {
  voice.addEventListener('click', () => {
    selected = voice;
    pitch.value = voice.dataset.key;
    tone.value = '0';
    updateSound();
  });
}
for (const preset of presets) {
  preset.addEventListener('click', () => {
    pitch.value = preset.dataset.pitch;
    tone.value = preset.dataset.tone;
    updateSound();
  });
}
panel.addEventListener('input', updateSound);
toggle.addEventListener('click', () => live ? stop() : start());
document.querySelector('#modes').addEventListener('change', () => {
  stop('');
  status.textContent = '';
  document.querySelectorAll('audio').forEach(audio => audio.pause());
});
window.addEventListener('pagehide', () => stop());
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stop('화면을 떠나 마이크를 껐습니다.');
});
draw();
updateSound();
