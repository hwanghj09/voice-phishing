import { InferenceSession, Tensor, env } from './vendor/ort.wasm.min.js';
import { Tokenizer } from './vendor/tokenizers.min.js';
import { Mp3Encoder } from './vendor/lamejs.js';
import { SimpleFilter, SoundTouch } from './vendor/soundtouch.js';
import { Rnnoise } from './vendor/rnnoise.js';
import {
  applySpeechEnvelope, bestTimbre, cleanSpeech, compactReference, completeTokenFrames, decoderPrompts,
  edgeSilence, fadeEdges, matchTone,
  pauseLength, peakScale, pitchProfile, pitchShift, poolSpeakers, preservesPitch, preservesSpeech,
  quietCuts, referenceClips, representativePrompt, speakerSimilarity, speechGroups, voiceProfile,
} from './quality.js';

const sampleRate = 24000;
const textStart = 255;
const textStop = 0;
const speechStart = 6561;
const speechStop = 6562;
const emotionToken = 6563;
const modelPromises = new Map();
const modelRoot = new URL('./models/', import.meta.url);
env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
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
      manifest ??= await load('manifest-guided.json');
      const { size, parts } = manifest[name];
      const weights = new Uint8Array(size);
      let offset = 0;
      for (let index = 0; index < parts.length; index += 2) {
        postStatus(`${label} 모델 불러오는 중 · ${Math.floor(offset * 100 / size)}%`);
        const buffers = await Promise.all(parts.slice(index, index + 2).map(part => load(part, 'arrayBuffer')));
        for (const buffer of buffers) {
          weights.set(new Uint8Array(buffer), offset);
          offset += buffer.byteLength;
        }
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
  tokenizer ??= new Tokenizer(await load('tokenizer.json'), {});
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

async function decode(decoder, reference, tokens, tone, { sourceLength, guidance }) {
  const data = concat([reference.audio_tokens.data, tokens], BigInt64Array);
  const speechTokens = new Tensor('int64', data, [1, data.length]);
  const scale = new Tensor('float32', [guidance], []);
  try {
    const { waveform } = await decoder.run({
      speech_tokens: speechTokens,
      guidance: scale,
      speaker_embeddings: reference.speaker_embeddings,
      speaker_features: reference.speaker_features,
    });
    // Only text generation has a trailing padding token. Converted speech
    // uses the exact pre-padding source length, including its last consonant.
    const pcm = waveform.data.slice(0, sourceLength ?? Math.max(1, waveform.data.length - 960));
    waveform.dispose();
    if (!tone) return pcm;
    // Text readings have their own pitch contour. Keep it intact and
    // compare timbre on each phrase before assembling pauses and speed.
    const encoder = await session('speech_encoder', '화자 분석');
    const target = reference.speaker_embeddings.data;
    const best = await bestTimbre(pcm, sampleRate, ['original', 'strong', 'emphasis', 'unfiltered'],
      level => level === 'unfiltered' ? pcm : matchTone(pcm, sampleRate, tone, level),
      clip => scoreVoice(encoder, target, clip));
    return best.pcm;
  } finally {
    scale.dispose();
    speechTokens.dispose();
  }
}

function disposeVoice(voice) {
  Object.values(voice).forEach(tensor => tensor.dispose());
}

async function encodeVoice(encoder, samples, prompt) {
  // The decoder uses a six-second prompt. The two speaker encoders can
  // analyze the full reference without making every decode more expensive.
  const input = speechTensor(completeTokenFrames(prompt, sampleRate));
  const speaker = speechTensor(samples);
  try {
    return await encoder.run({ audio_values: input, speaker_values: speaker });
  } finally {
    speaker.dispose();
    input.dispose();
  }
}

async function sourceTokens(encoder, samples) {
  const input = speechTensor(completeTokenFrames(samples, sampleRate));
  const speaker = speechTensor(samples.subarray(0, sampleRate / 2));
  try {
    const { audio_tokens: tokens } = await encoder.run(
      { audio_values: input, speaker_values: speaker }, ['audio_tokens']);
    try {
      return tokens.data.slice();
    } finally {
      tokens.dispose();
    }
  } finally {
    speaker.dispose();
    input.dispose();
  }
}

async function analyzeReference(encoder, [samples, ...sections]) {
  const [prompt, ...alternatives] = decoderPrompts(samples, sampleRate);
  const speaker = await encodeVoice(encoder, samples, prompt);
  const primary = speaker.speaker_embeddings.data;
  const contributions = [];
  let tokenWeight = 1;
  try {
    for (const section of sections) {
      const extra = await encodeVoice(encoder, section, prompt);
      try {
        const vector = extra.speaker_embeddings.data;
        const agreement = speakerSimilarity(primary, vector);
        if (!Number.isFinite(agreement) || agreement <= 0) continue;
        const weight = agreement ** 2 * Math.min(1, section.length / samples.length);
        contributions.push({ vector: vector.slice(), weight });
        // Only blend the first (speaker) token for long sections. The
        // remaining tokens carry the decoder prompt's speech content.
        if (Math.min(section.length, samples.length) >= 6 * sampleRate) {
          const width = speaker.audio_features.dims[2];
          const token = speaker.audio_features.data.subarray(0, width);
          const other = extra.audio_features.data;
          if (!other.subarray(0, width).every(Number.isFinite)) continue;
          tokenWeight += weight;
          for (let i = 0; i < width; i++) token[i] += (other[i] - token[i]) * weight / tokenWeight;
        }
      } finally {
        disposeVoice(extra);
      }
    }
    if (contributions.length) poolSpeakers(primary, contributions);
    return { speaker, samples, prompt, alternatives, tone: voiceProfile(samples, sampleRate) };
  } catch (error) {
    disposeVoice(speaker);
    throw error;
  }
}

let referenceVoice;
let denoiser;

async function generate({ mode, reference, source, text, exaggeration }, referenceKey) {
  const reuseReference = referenceVoice?.key === referenceKey;
  let sections, sourceGain;
  if (!reuseReference || mode === 'sts') {
    postStatus('말소리를 찾고 배경 소음을 줄이는 중입니다…');
    denoiser ??= await Rnnoise.load();
    if (!reuseReference) {
      const cleaned = cleanSpeech(reference, denoiser, true);
      sections = referenceClips(cleaned.audio, sampleRate);
    }
    if (mode === 'sts') {
      const cleaned = cleanSpeech(source, denoiser, false);
      source = cleaned.audio;
      sourceGain = cleaned.gain;
    }
  }
  const encoder = await session('speech_encoder', '화자 분석');
  const decoder = await session('conditional_decoder', '음성 생성');
  if (!reuseReference) {
    postStatus('기준 음성을 분석하는 중입니다…');
    const profile = await analyzeReference(encoder, sections);
    if (referenceVoice) disposeVoice(referenceVoice.speaker);
    referenceVoice = { key: referenceKey, ...profile };
  }
  const { speaker, tone } = referenceVoice;
  const clips = [];
  const segments = [];
  let offset = 0;
  let pendingGap = 0;
  async function render(tokens, hasNext, pause = 0, sourceLength) {
    // Keep converted speech unfiltered so different strengths can reuse the same decode.
    const audio = await decode(decoder, speaker, tokens, mode === 'tts' ? tone : null,
      { sourceLength, guidance: mode === 'sts' ? 0.9 : 0.7 });
    if (pendingGap > 0) {
      const gap = tone?.pause ? pendingGap - edgeSilence(audio, sampleRate, true) : pendingGap;
      if (gap > 0) {
        clips.push(new Float32Array(gap));
        offset += gap;
      }
    }
    segments.push({ tokens, offset, length: audio.length });
    clips.push(fadeEdges(audio, sampleRate, offset > 0, hasNext));
    offset += audio.length;
    pendingGap = Math.round(sampleRate * pauseLength(pause, tone?.pause));
    if (pendingGap && tone?.pause) pendingGap -= edgeSilence(audio, sampleRate, false);
  }
  if (mode === 'tts') {
    const embed = await session('embed_tokens', '문장 분석');
    const language = await session('language_model', '한국어 합성');
    const chunks = speechGroups(text);
    for (const [index, chunk] of chunks.entries()) {
      postStatus(`텍스트 읽는 중 · ${index + 1}/${chunks.length}`);
      const tokens = await synthesizeTokens(chunk.text, exaggeration, speaker, embed, language);
      await render(tokens, index + 1 < chunks.length, chunk.pause);
    }
  } else {
    const cuts = quietCuts(source, sampleRate);
    const chunks = cuts.length - 1;
    for (let index = 0; index < chunks; index += 1) {
      postStatus(`발화 변환 중 · ${index + 1}/${chunks}`);
      const clip = source.subarray(cuts[index], cuts[index + 1]);
      await render(await sourceTokens(encoder, clip), index + 1 < chunks, 0, clip.length);
    }
  }
  return { mode, pcm: concat(clips, Float32Array), segments, referenceKey, sourceGain };
}

async function scoreVoice(encoder, reference, audio) {
  const clip = audio.subarray(0, 10 * sampleRate);
  const input = speechTensor(clip);
  // The token branch is independent of the speaker embedding.
  const prompt = speechTensor(clip.subarray(0, sampleRate / 2));
  try {
    const { speaker_embeddings: embedding } = await encoder.run(
      { audio_values: prompt, speaker_values: input }, ['speaker_embeddings']);
    try {
      return speakerSimilarity(reference, embedding.data);
    } finally {
      embedding.dispose();
    }
  } finally {
    prompt.dispose();
    input.dispose();
  }
}

// Reuse the language model output, pauses and source timing for enhancement.
async function enhancementPrompts(encoder) {
  const { samples, speaker, prompt, alternatives } = referenceVoice;
  const target = speaker.speaker_embeddings.data;
  if (!referenceVoice.alternatePrompt) {
    postStatus('기준 녹음에서 화자 특징이 잘 드러나는 구간을 비교하고 있습니다…');
    const dense = compactReference(samples, sampleRate);
    const tail = dense.subarray(Math.max(0, dense.length - 6 * sampleRate));
    const choices = [tail, ...alternatives].filter((clip, i, all) =>
      !sameClip(clip, prompt) && all.findIndex(other => sameClip(clip, other)) === i);
    referenceVoice.alternatePrompt = choices.length
      ? await representativePrompt(choices, clip => scoreVoice(encoder, target, clip)) : prompt;
  }
  const prompts = [referenceVoice.alternatePrompt];
  // Keep the longer decoder context out of the first, immediately playable take.
  if (samples.length >= 6.5 * sampleRate) prompts.push(samples);
  return prompts;
}

async function renderAlternate(generation, encoder, decoder, alternatePrompt, progress) {
  const { pcm, segments } = generation;
  const { samples, speaker, prompt, tone } = referenceVoice;
  const target = speaker.speaker_embeddings.data;
  const targetPitch = referencePitch();
  const alternate = alternatePrompt === prompt ? speaker : await encodeVoice(encoder, samples, alternatePrompt);
  let improved = null;
  try {
    if (alternate !== speaker) alternate.speaker_embeddings.data.set(target);
    for (const [index, segment] of segments.entries()) {
      const { tokens, offset, length } = segment;
      if (length < sampleRate * 0.5) continue;
      postStatus(`음색 후보 ${progress} 합성 중 · 구간 ${index + 1}/${segments.length}`);
      const other = await decode(decoder, alternate, tokens, generation.mode === 'tts' ? tone : null,
        { sourceLength: generation.mode === 'sts' ? length : undefined, guidance: 0.9 });
      if (other.length !== length || !other.every(Number.isFinite)) continue;
      fadeEdges(other, sampleRate, index > 0, index + 1 < segments.length);
      const original = pcm.subarray(offset, offset + length);
      if (!preservesPitch(targetPitch, pitchProfile(original, sampleRate), pitchProfile(other, sampleRate))) continue;
      postStatus(`발화 내용과 음색 비교 중 · 후보 ${progress} · 구간 ${index + 1}/${segments.length}`);
      // The decoder can obscure syllables even with identical input tokens.
      // Compare before playback-speed changes and encode the first take once.
      segment.originalTokens ??= await sourceTokens(encoder, original);
      if (!preservesSpeech(tokens, segment.originalTokens, await sourceTokens(encoder, other))) continue;
      // For a single phrase, score only the finished takes. Raw decoder
      // scores can reverse after correction.
      if (segments.length === 1) return other;
      const before = await scoreVoice(encoder, target, original);
      const after = await scoreVoice(encoder, target, other);
      if (Number.isFinite(after) && after > before) {
        improved ??= pcm.slice();
        improved.set(other, offset);
      }
    }
  } finally {
    if (alternate !== speaker) disposeVoice(alternate);
  }
  return improved;
}

async function enhance(generation) {
  if (referenceVoice?.key !== generation.referenceKey) throw new Error('음성을 먼저 생성해 주세요.');
  const encoder = await session('speech_encoder', '화자 분석');
  const decoder = await session('conditional_decoder', '음성 생성');
  const prompts = await enhancementPrompts(encoder);
  generation.alternates ??= [];
  for (let i = generation.alternates.length; i < prompts.length; i++) {
    const pcm = await renderAlternate(generation, encoder, decoder, prompts[i], `${i + 1}/${prompts.length}`);
    generation.alternates.push(pcm ? { pcm } : null);
  }
  const takes = generation.alternates.filter(Boolean);
  if (!takes.length) return null;
  postStatus('최종 음성을 기준 녹음과 비교하고 있습니다…');
  const original = await prepareOutput(generation);
  const outputs = [original];
  for (const take of takes) outputs.push(await prepareOutput(generation, take));
  // Score exactly the same time ranges for every take, including the first.
  const target = referenceVoice.speaker.speaker_embeddings.data;
  const best = await bestTimbre(original, sampleRate, outputs, output => output,
    clip => scoreVoice(encoder, target, clip));
  return best.pcm === original ? null : best.pcm;
}

function referencePitch() {
  if (referenceVoice.pitch === undefined) referenceVoice.pitch = pitchProfile(referenceVoice.samples, sampleRate);
  return referenceVoice.pitch;
}

function sameClip(first, second) {
  return first.buffer === second.buffer && first.byteOffset === second.byteOffset && first.length === second.length;
}

function adjustPlayback(pcm, speed, semitones = 0) {
  if (speed === 1 && !semitones) return pcm;
  const sound = new SoundTouch();
  sound.tempo = speed;
  sound.pitchSemitones = semitones;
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
  if (semitones && produced !== frames) return pcm;
  return Float32Array.from({ length: produced }, (_, index) => stereo[index * 2]);
}

function convertTone(pcm, sourceGain, strength, shift) {
  pcm = adjustPlayback(pcm, 1, shift);
  if (strength !== 'unfiltered') pcm = matchTone(pcm, sampleRate, referenceVoice.tone, strength);
  // Suppress decoder artifacts in pauses only when the input timing still matches.
  if (sourceGain && Math.abs(pcm.length / sampleRate - sourceGain.length / 100) < 0.15) {
    pcm = applySpeechEnvelope(pcm, sourceGain);
  }
  return pcm;
}

async function prepareOutput(generation, take = generation) {
  const { mode, speed, strength, sourceGain } = generation;
  const { pcm } = take;
  if (mode === 'tts') return adjustPlayback(pcm, speed);
  if (strength === 'auto' && take.auto) return take.auto;

  const pitch = strength === 'original' ? null : pitchProfile(pcm, sampleRate);
  const shift = level => pitch ? pitchShift(referencePitch(), pitch, level) : 0;
  function render(level) {
    if (level === 'toneOnly') return convertTone(pcm, sourceGain, 'strong', 0);
    if (level === 'unfiltered' || level === 'emphasis') return convertTone(pcm, sourceGain, level, 0);
    return convertTone(pcm, sourceGain, level, shift(level));
  }
  if (strength !== 'auto') return render(strength);

  const candidates = ['balanced', 'original', 'strong'];
  if (shift('strong')) candidates.push('toneOnly');
  if (referenceVoice.tone) candidates.push('unfiltered', 'emphasis');
  const encoder = await session('speech_encoder', '화자 분석');
  const target = referenceVoice.speaker.speaker_embeddings.data;
  postStatus('보정한 음성과 기준 녹음의 화자 유사도를 비교하고 있습니다…');
  const best = await bestTimbre(pcm, sampleRate, candidates, render,
    clip => scoreVoice(encoder, target, clip));
  take.auto = best.pcm;
  return best.pcm;
}

function encodeMp3(pcm) {
  const encoder = new Mp3Encoder(1, sampleRate, 128);
  const scale = peakScale(pcm);
  const parts = [];
  for (let offset = 0; offset < pcm.length; offset += 1152) {
    const mono = Int16Array.from(pcm.subarray(offset, offset + 1152), value =>
      Math.round(value * scale * 32767));
    parts.push(encoder.encodeBuffer(mono));
  }
  parts.push(encoder.flush());
  return concat(parts, Uint8Array);
}

async function audioKey(samples) {
  const hash = await crypto.subtle.digest('SHA-256', samples);
  return btoa(String.fromCharCode(...new Uint8Array(hash)));
}

let lastGeneration;

self.onmessage = async ({ data }) => {
  try {
    if (data.enhance) {
      if (!lastGeneration) throw new Error('음성을 먼저 생성해 주세요.');
      const pcm = await enhance(lastGeneration);
      if (!pcm) return self.postMessage({ unchanged: true });
      const audio = encodeMp3(pcm);
      self.postMessage({ audio }, [audio.buffer]);
      return;
    }
    const referenceKey = await audioKey(data.reference);
    const key = data.mode === 'tts'
      ? JSON.stringify(['tts', referenceKey, data.text, data.exaggeration])
      : JSON.stringify(['sts', referenceKey, await audioKey(data.source)]);
    if (lastGeneration?.key !== key) {
      lastGeneration = null;
      const result = await generate(data, referenceKey);
      if (!result.pcm.length || !result.pcm.every(Number.isFinite)) throw new Error('생성한 오디오가 비어 있거나 손상됐습니다.');
      lastGeneration = { key, ...result };
    }
    lastGeneration.speed = data.speed;
    lastGeneration.strength = data.strength;
    const audio = encodeMp3(await prepareOutput(lastGeneration));
    self.postMessage({ audio }, [audio.buffer]);
  } catch (error) {
    console.error(error);
    self.postMessage({ error: error instanceof Error ? error.message : '음성 생성에 실패했습니다.' });
  }
};
