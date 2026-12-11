import { InferenceSession, Tensor, env } from './vendor/ort.wasm.min.js';
import { Tokenizer } from './vendor/tokenizers.min.js';
import { Mp3Encoder } from './vendor/lamejs.js';
import { SimpleFilter, SoundTouch } from './vendor/soundtouch.js';

const sampleRate = 24000;
const textStart = 255;
const textStop = 0;
const speechStart = 6561;
const speechStop = 6562;
const emotionToken = 6563;
const modelPromises = new Map();
const modelRoot = new URL('./models/', import.meta.url);
env.wasm.numThreads = 1;
env.wasm.wasmPaths = {
  mjs: new URL('./vendor/ort-wasm-simd-threaded.js', import.meta.url).href,
  wasm: new URL('./vendor/ort-wasm-simd-threaded.wasm', import.meta.url).href,
};

async function load(path, type = 'json') {
  const result = await fetch(new URL(path, modelRoot));
  if (!result.ok) throw new Error('모델 파일을 받지 못했습니다. 네트워크 연결을 확인해 주세요.');
  return result[type]();
}

const postStatus = status => self.postMessage({ status });
let manifest;

async function session(name, label) {
  if (!modelPromises.has(name)) {
    const pending = (async () => {
      manifest ??= await load('manifest.json');
      const { size, parts } = manifest[name];
      const weights = new Uint8Array(size);
      let offset = 0;
      for (const part of parts) {
        postStatus(`${label} 모델 불러오는 중 · ${Math.floor(offset * 100 / size)}%`);
        const bytes = new Uint8Array(await load(part, 'arrayBuffer'));
        weights.set(bytes, offset);
        offset += bytes.length;
      }
      if (offset !== size) throw new Error('모델 파일을 모두 받지 못했습니다.');
      postStatus(`${label} 모델 준비 중…`);
      return InferenceSession.create(weights, { executionProviders: ['wasm'], graphOptimizationLevel: 'basic' });
    })();
    modelPromises.set(name, pending);
    pending.catch(() => modelPromises.delete(name));
  }
  return modelPromises.get(name);
}

function concat(arrays, ArrayType) {
  const result = new ArrayType(arrays.reduce((size, array) => size + array.length, 0));
  let offset = 0;
  for (const array of arrays) {
    result.set(array, offset);
    offset += array.length;
  }
  return result;
}

function withoutEdgeSilence(samples) {
  const frameSize = 480;
  let first = -1;
  let last = 0;
  for (let start = 0; start < samples.length; start += frameSize) {
    const frame = samples.subarray(start, start + frameSize);
    const energy = frame.reduce((sum, value) => sum + value * value, 0);
    if (energy >= frame.length * (64 / 32768) ** 2) {
      if (first < 0) first = start;
      last = start + frame.length;
    }
  }
  if (first === -1) return samples;
  const padding = sampleRate * 0.16;
  const minimum = sampleRate * 3;
  const start = Math.max(0, first - padding);
  const end = Math.min(samples.length, Math.max(last + padding, start + minimum));
  return samples.subarray(Math.min(start, end - minimum), end);
}

function speechTensor(pcm) {
  return new Tensor('float32', pcm, [1, pcm.length]);
}

function tokenTensor(ids) {
  return new Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]);
}

function bestToken(logits, used) {
  let best = -Infinity;
  let token = speechStop;
  for (let index = 0; index <= speechStop; index += 1) {
    if (index === speechStart) continue;
    let score = logits[index];
    if (used.has(index)) score = score < 0 ? score * 1.2 : score / 1.2;
    if (score > best) {
      best = score;
      token = index;
    }
  }
  return token;
}

let tokenizer;

async function synthesizeTokens(text, exaggeration, reference, embed, language) {
  tokenizer ??= new Tokenizer(...await Promise.all([load('tokenizer.json'), load('tokenizer_config.json')]));
  const hangul = text.replace(/[가-힣]/g, syllable => syllable.normalize('NFD'));
  // The JavaScript tokenizer does not resolve the ONNX template's special-token aliases.
  const textIds = tokenizer.encode(`[ko]${hangul}`, { add_special_tokens: false }).ids;
  if (textIds.length < 2) throw new Error('읽을 문장을 확인해 주세요.');
  const ids = [emotionToken, textStart, ...textIds, textStop, speechStart, speechStart];
  let tokenInputs = tokenTensor(ids);
  let positions = tokenTensor(ids.map((id, index) => id >= speechStart ? 0 : index - 1));
  const strength = new Tensor('float32', [exaggeration], [1]);
  const emptyCache = new Tensor('float32', new Float32Array(), [1, 16, 0, 64]);
  const cacheNames = language.inputNames.filter(name => name.startsWith('past_key_values.'));
  let cache = Object.fromEntries(cacheNames.map(name => [name, emptyCache]));
  let sequence = 0;
  const result = [];
  const used = new Set([speechStart]);
  try {
    for (let step = 0; step < 384; step += 1) {
      const { inputs_embeds: embedding } = await embed.run({
        input_ids: tokenInputs, position_ids: positions, exaggeration: strength,
      });
      tokenInputs.dispose();
      positions.dispose();
      let input = embedding;
      if (step === 0) {
        const prompt = reference.audio_features;
        const data = concat([prompt.data, embedding.data], Float32Array);
        input = new Tensor('float32', data, [1, prompt.dims[1] + embedding.dims[1], 1024]);
        embedding.dispose();
      }
      sequence += input.dims[1];
      const attention = new Tensor('int64', new BigInt64Array(sequence).fill(1n), [1, sequence]);
      const { logits, ...present } = await language.run({
        inputs_embeds: input, attention_mask: attention, ...cache,
      });
      input.dispose();
      attention.dispose();
      if (step > 0) Object.values(cache).forEach(tensor => tensor.dispose());
      cache = Object.fromEntries(cacheNames.map(name => [name, present[name.replace('past_key_values.', 'present.')]]));
      const token = bestToken(logits.data.subarray(-logits.dims[2]), used);
      logits.dispose();
      if (token === speechStop) break;
      result.push(BigInt(token));
      used.add(token);
      tokenInputs = tokenTensor([token]);
      positions = tokenTensor([step + 1]);
      if ((step + 1) % 25 === 0) postStatus(`문장을 음성으로 읽는 중 · ${(step + 1) / 25}초 분량 생성`);
    }
  } finally {
    tokenInputs.dispose();
    positions.dispose();
    if (cache[cacheNames[0]] !== emptyCache) Object.values(cache).forEach(tensor => tensor.dispose());
    emptyCache.dispose();
    strength.dispose();
  }
  if (!result.length) throw new Error('음성이 생성되지 않았습니다.');
  return result;
}

async function decode(decoder, reference, tokens) {
  const data = concat([reference.audio_tokens.data, tokens], BigInt64Array);
  const speechTokens = new Tensor('int64', data, [1, data.length]);
  try {
    const { waveform } = await decoder.run({
      speech_tokens: speechTokens,
      speaker_embeddings: reference.speaker_embeddings,
      speaker_features: reference.speaker_features,
    });
    const pcm = waveform.data.slice(0, Math.max(1, waveform.data.length - 960));
    waveform.dispose();
    return pcm;
  } finally {
    speechTokens.dispose();
  }
}

function sentences(text) {
  return text.match(/[^.!?。！？\n]{1,80}(?:[.!?。！？]+|(?=\n|$))?|[.!?。！？]+/g)
    ?.map(part => part.trim()).filter(Boolean) ?? [];
}

async function generate({ mode, reference, source, text, exaggeration }) {
  const encoder = await session('speech_encoder', '화자 분석');
  const decoder = await session('conditional_decoder', '음성 생성');
  postStatus('기준 음성을 분석하는 중입니다…');
  const refAudio = speechTensor(withoutEdgeSilence(reference));
  const speaker = await encoder.run({ audio_values: refAudio });
  refAudio.dispose();
  const clips = [];
  try {
    if (mode === 'tts') {
      const embed = await session('embed_tokens', '문장 분석');
      const language = await session('language_model', '한국어 합성');
      const chunks = sentences(text);
      for (const [index, chunk] of chunks.entries()) {
        postStatus(`텍스트 읽는 중 · ${index + 1}/${chunks.length}`);
        const tokens = await synthesizeTokens(chunk, exaggeration, speaker, embed, language);
        if (index) clips.push(new Float32Array(sampleRate * 0.15));
        clips.push(await decode(decoder, speaker, tokens));
      }
    } else {
      const chunks = Math.ceil(source.length / (sampleRate * 8));
      for (let index = 0; index < chunks; index += 1) {
        postStatus(`발화 변환 중 · ${index + 1}/${chunks}`);
        const start = Math.floor(index * source.length / chunks);
        const end = Math.floor((index + 1) * source.length / chunks);
        const input = speechTensor(source.subarray(start, end));
        const sourceVoice = await encoder.run({ audio_values: input });
        input.dispose();
        try {
          clips.push(await decode(decoder, speaker, sourceVoice.audio_tokens.data));
        } finally {
          Object.values(sourceVoice).forEach(tensor => tensor.dispose());
        }
      }
    }
  } finally {
    Object.values(speaker).forEach(tensor => tensor.dispose());
  }
  return concat(clips, Float32Array);
}

function adjustTempo(pcm, speed) {
  if (speed === 1) return pcm;
  const sound = new SoundTouch();
  sound.tempo = speed;
  const frames = Math.ceil(pcm.length / speed);
  const source = {
    extract(target, count, position) {
      const length = Math.min(count, pcm.length + 16384 - position);
      for (let index = 0; index < length; index += 1) {
        target[index * 2] = target[index * 2 + 1] = pcm[position + index] ?? 0;
      }
      return Math.max(0, length);
    },
  };
  const filter = new SimpleFilter(source, sound);
  const stereo = new Float32Array(frames * 2);
  const produced = filter.extract(stereo, frames);
  return Float32Array.from({ length: produced }, (_, index) => stereo[index * 2]);
}

function encodeMp3(pcm) {
  const encoder = new Mp3Encoder(1, sampleRate, 96);
  const parts = [];
  for (let offset = 0; offset < pcm.length; offset += 1152) {
    const mono = Int16Array.from(pcm.subarray(offset, offset + 1152), value =>
      Math.round(Math.max(-1, Math.min(1, value)) * 32767));
    parts.push(encoder.encodeBuffer(mono));
  }
  parts.push(encoder.flush());
  return concat(parts, Uint8Array);
}

self.onmessage = async ({ data }) => {
  try {
    const pcm = await generate(data);
    if (!pcm.length || !pcm.every(Number.isFinite)) throw new Error('생성한 오디오가 비어 있거나 손상됐습니다.');
    const audio = encodeMp3(adjustTempo(pcm, data.mode === 'tts' ? data.speed : 1));
    self.postMessage({ audio }, [audio.buffer]);
  } catch (error) {
    console.error(error);
    self.postMessage({ error: error instanceof Error ? error.message : '음성 생성에 실패했습니다.' });
  }
};
