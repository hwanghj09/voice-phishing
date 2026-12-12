// RNNoise operates on 48 kHz mono. The worker resamples after denoising.
const sampleRate = 48000;

async function readAudio(file, minimum) {
  const bytes = await file.arrayBuffer();
  const context = new OfflineAudioContext(1, 1, sampleRate);
  let decoded;
  try {
    decoded = await context.decodeAudioData(bytes);
  } catch {
    throw new Error('WAV 또는 MP3 오디오 파일을 읽을 수 없습니다.');
  }
  if (decoded.duration < minimum || decoded.duration > 30) {
    throw new Error(`오디오 길이는 ${minimum}~30초여야 합니다.`);
  }
  const render = new OfflineAudioContext(1, decoded.length, sampleRate);
  const source = render.createBufferSource();
  source.buffer = decoded;
  source.connect(render.destination);
  source.start();
  return (await render.startRendering()).getChannelData(0);
}

let worker;

export async function generateInBrowser(payload, report) {
  const mode = payload.get('mode');
  const reference = await readAudio(payload.get('reference'), 3);
  const source = mode === 'sts' ? await readAudio(payload.get('source'), 0.5) : null;
  const options = {
    mode, reference, source, text: String(payload.get('text') || '').trim(),
    strength: payload.get('strength') ?? 'balanced',
    speed: Number(payload.get('speed') ?? 1), exaggeration: Number(payload.get('exaggeration') ?? 0.5),
  };
  return run(options, report, source ? [reference.buffer, source.buffer] : [reference.buffer]);
}

export function enhanceInBrowser(report) {
  return run({ enhance: true }, report, []);
}

function run(options, report, transfer) {
  worker ||= new Worker(new URL('./inference.js', import.meta.url), { type: 'module' });
  return new Promise((resolve, reject) => {
    worker.onerror = () => {
      worker.terminate();
      worker = null;
      reject(new Error('브라우저 음성 엔진을 시작하지 못했습니다. 페이지를 새로고침해 주세요.'));
    };
    worker.onmessage = ({ data }) => {
      if (data.status) report(data.status);
      if (data.error) reject(new Error(data.error));
      if (data.unchanged) resolve(null);
      if (data.audio) resolve(new Blob([data.audio], { type: 'audio/mpeg' }));
    };
    worker.postMessage(options, transfer);
  });
}
