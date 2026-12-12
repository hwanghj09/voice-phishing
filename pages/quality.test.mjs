import assert from 'node:assert/strict';
import test from 'node:test';
import {
  applySpeechEnvelope, bestTimbre, cleanSpeech, compactReference, comparisonRanges, completeTokenFrames,
  decoderPrompts, edgeSilence,
  matchTone, normalizeKorean, pauseLength, peakScale,
  pitchProfile, pitchShift, poolSpeakers, preservesPitch, preservesSpeech,
  quietCuts, referenceClips, representativePrompt, speakerSimilarity, speechDistance, speechGroups, voiceProfile, voiceReference,
} from './quality.js';

test('noise suppression flushes the delayed tail, retains pauses and isolates recordings', () => {
  const size = 480;
  const samples = new Float32Array(200 * size + 101);
  samples.fill(0.2, 0, 40 * size);
  samples.fill(0.3, 150 * size);
  samples.fill(0.8, 90 * size, 91 * size);
  let destroyed = 0;
  const denoiser = {
    frameSize: size,
    createDenoiseState() {
      const queued = [new Float32Array(size), new Float32Array(size)];
      return {
        processFrame(frame) {
          queued.push(frame.slice());
          frame.set(queued.shift());
          return frame[0] > 0 ? 1 : 0;
        },
        destroy() { destroyed++; },
      };
    },
  };
  const { audio, gain } = cleanSpeech(samples, denoiser, true);
  assert.equal(audio.length, Math.ceil(samples.length / 2));
  assert.ok(audio[30] > 0.19 && audio.at(-30) > 0.29);
  assert.equal(audio[90 * size / 2], 0);
  const converted = applySpeechEnvelope(new Float32Array(audio.length).fill(0.4), gain);
  assert.equal(converted[90 * size / 2], 0);
  assert.ok(converted.at(-30) > 0.39);
  const utterance = new Float32Array(100 * size).fill(0.2);
  utterance.fill(0, 30 * size, 70 * size);
  utterance.fill(0.001, 30 * size, 34 * size);
  const source = cleanSpeech(utterance, denoiser, false);
  assert.equal(source.gain[42], 1); // preserve the quiet consonant and its margin
  assert.equal(source.gain[44], 0.5);
  assert.equal(source.gain[50], 0);
  assert.equal(source.gain[61], 1);
  assert.throws(() => cleanSpeech(new Float32Array(48000), denoiser, false), /변환할 발화/);
  assert.equal(destroyed, 3);
});

test('only a clean reference with measured internal silence keeps the original signal', () => {
  const size = 480;
  const denoiser = {
    frameSize: size,
    createDenoiseState() {
      const queue = [new Float32Array(size), new Float32Array(size)];
      return {
        processFrame(frame) {
          queue.push(frame.slice());
          frame.set(queue.shift());
          const voice = frame[0] > 0.05 * 32768;
          for (let i = 0; i < size; i++) frame[i] *= 0.5;
          return voice ? 1 : 0;
        },
        destroy() {},
      };
    },
  };
  function sample(noise, reference, gap = 100, voice = 0.2) {
    const raw = new Float32Array(300 * size + 31);
    raw.fill(voice, 50 * size, 100 * size);
    raw.fill(noise, 100 * size, (100 + gap) * size);
    raw.fill(voice, (100 + gap) * size, 250 * size);
    const { audio } = cleanSpeech(raw, denoiser, reference);
    assert.equal(audio.length, Math.ceil(raw.length / 2));
    assert.equal(audio[0], 0);
    return audio[75 * size / 2];
  }
  assert.ok(Math.abs(sample(0.0001, true) - 0.2) < 0.001);
  assert.ok(Math.abs(sample(0.0001, false) - 0.1) < 0.001);
  assert.ok(Math.abs(sample(0.01, true) - 0.1) < 0.001);
  assert.ok(Math.abs(sample(0.0018, true, 100, 0.06) - 0.03) < 0.001);
  assert.ok(Math.abs(sample(0, true, 0) - 0.1) < 0.001);
});

test('reads Korean clocks, decimals, dates, and counters in context', () => {
  assert.equal(normalizeKorean('2시 30분에 3명이 3.5%를 확인합니다.'), '두 시 삼십분에 세 명이 삼 점 오 퍼센트를 확인합니다.');
  assert.equal(normalizeKorean('2026-10-12 09:08'), '이천이십육 년 시 월 십이 일 아홉 시 팔 분');
  assert.equal(normalizeKorean('6월에 만나요. 10월12일에도 만나요.'), '유 월에 만나요. 시 월 십이일에도 만나요.');
  assert.equal(normalizeKorean('금액은 1,500원입니다. 20명에게 안내합니다.'), '금액은 천오백원입니다. 스무 명에게 안내합니다.');
});

test('measures S3 features instead of numeric token IDs and tolerates small timing shifts', () => {
  assert.equal(speechDistance([0n], [2187n]), 1); // Only the highest ternary feature changed.
  assert.equal(speechDistance([2n], [3n]), 3);
  const expected = BigInt64Array.from({ length: 25 }, (_, i) => i % 2 ? 0n : 6560n);
  const delayed = BigInt64Array.of(0n, ...expected.slice(0, -1));
  assert.equal(speechDistance(expected, expected), 0);
  assert.equal(preservesSpeech(expected, expected, delayed), true);
  const altered = expected.slice();
  altered.fill(3280n, 7, 15);
  assert.equal(preservesSpeech(expected, expected, altered), false);
  assert.equal(preservesSpeech(expected, altered, delayed), true);
});

test('a short word lost in a long phrase is not hidden by its average distance', () => {
  const expected = Array(250).fill(0n);
  const original = BigInt64Array.from(expected);
  for (const offset of [0, 120, 242]) {
    const altered = original.slice();
    altered.fill(3280n, offset, offset + 8);
    assert.ok(speechDistance(expected, altered) < 0.4);
    assert.equal(preservesSpeech(expected, original, altered), false);
    assert.equal(preservesSpeech(expected, altered, original), true);
  }
});

test('rejects missing, truncated or invalid speech comparisons', () => {
  for (const observed of [[], [6561n], [-1n], [NaN], [0n, 1n, 2n, 3n]]) {
    assert.equal(preservesSpeech([0n], [0n], observed), false);
    assert.equal(preservesSpeech([0n], observed, [0n]), false);
  }
});

test('reads Korean hours and counters with spoken endings and adjacent numbers', () => {
  assert.equal(normalizeKorean('2시엔 2명입니다. 3시쯤 4명이서 봐요.'), '두 시엔 두 명입니다. 세 시쯤 네 명이서 봐요.');
  assert.equal(normalizeKorean('2시부터는 3명에게도'), '두 시부터는 세 명에게도');
  assert.equal(normalizeKorean('2시 반, 2시반에, 2시30분부터 04:00까지.'), '두 시 반, 두 시 반에, 두 시 삼십분부터 네 시까지.');
  assert.equal(normalizeKorean('1시간에 2병씩, 3그릇과 4가지.'), '한 시간에 두 병씩, 세 그릇과 네 가지.');
  assert.equal(normalizeKorean('2개월, 3시즌, A2개, 1.5시간'), '이개월, 삼시즌, A2개, 일 점 오시간');
});

test('reads irregular months before particles and dates at sentence boundaries', () => {
  assert.equal(normalizeKorean('6월에도 봐요. 10월에는 쉬어요.'), '유 월에도 봐요. 시 월에는 쉬어요.');
  assert.equal(normalizeKorean('6월말에 10월초부터'), '유 월 말에 시 월 초부터');
  assert.equal(normalizeKorean('2026. 6. 9. 2026-10-12.'), '이천이십육 년 유 월 구 일. 이천이십육 년 시 월 십이 일.');
});

test('keeps question intonation and paragraph pauses, and splits a long sentence at word boundaries', () => {
  const chunks = speechGroups('이렇게요? 대답할 수 있어요.\n다음 단락입니다.');
  assert.deepEqual(chunks.map(chunk => chunk.text), ['이렇게요?', '대답할 수 있어요.', '다음 단락입니다.']);
  assert.ok(chunks[0].pause < chunks[1].pause);
  assert.equal(speechGroups('가나다라마바사 마바사아자차카 타파하', 12)[0].text, '가나다라마바사');
});

test('finds speech after a quiet lead-in and detects an empty reference', () => {
  const rate = 24000;
  const recording = new Float32Array(rate * 20);
  for (let index = rate * 9; index < rate * 18; index += 1) {
    recording[index] = 0.04 * Math.sin(index * 0.03);
  }
  const reference = voiceReference(recording, rate);
  assert.ok(reference.length >= rate * 9 && reference.length <= rate * 10);
  assert.ok(reference.some(sample => Math.abs(sample) > 0.1));
  assert.throws(() => voiceReference(new Float32Array(3 * rate), rate));
});

test('the decoder can choose a representative alternate take for enhancement', async () => {
  const rate = 1000;
  const recording = new Float32Array(10 * rate).fill(0.3);
  recording.fill(0, 8 * rate, 8.5 * rate);
  const choices = decoderPrompts(recording, rate);
  assert.equal(choices.length, 3);
  assert.equal(choices[0].byteOffset, 0);
  assert.ok(choices.every(x => x.length <= 6 * rate));
  const winner = await representativePrompt(choices.slice(1), async clip => clip === choices[1] ? 0.93 : 0.81);
  assert.equal(winner, choices[1]);
  assert.equal(await representativePrompt(choices, async () => NaN), choices[0]);
  assert.equal(await representativePrompt(choices, async () => 0.8), choices[0]);
});

test('prompt selection skips redundant probes and rejects clipped or mostly quiet alternatives', async () => {
  const rate = 1000;
  const short = new Float32Array(6 * rate).fill(0.3);
  assert.equal(await representativePrompt(decoderPrompts(short, rate), assert.fail), short);
  for (const tail of [0, 1]) {
    const recording = new Float32Array(10 * rate).fill(tail);
    recording.set(short);
    const choices = decoderPrompts(recording, rate);
    assert.equal(choices.length, 1);
    assert.deepEqual(choices[0], short);
  }
});

test('S3 prompts and source clips preserve the final samples while aligning to full tokens', () => {
  const rate = 24000;
  for (const length of [141600, 144000, 43200, 43201, 44159]) {
    const input = new Float32Array(length);
    input[length - 1] = 0.7;
    const padded = completeTokenFrames(input, rate);
    assert.equal(padded.length, Math.ceil(length / 960) * 960);
    assert.deepEqual(padded.subarray(0, length), input);
    assert.ok(padded.subarray(length).every(x => x === 0));
    if (length % 960 === 0) assert.equal(padded, input);
  }
});

test('cuts converted speech at the nearby pause without dropping samples', () => {
  const rate = 24000;
  const recording = new Float32Array(rate * 14).fill(0.2);
  recording.fill(0, Math.round(rate * 7.2), Math.round(rate * 7.4));
  const cuts = quietCuts(recording, rate);
  assert.equal(cuts.length, 3);
  assert.ok(cuts[1] / rate >= 7.2 && cuts[1] / rate <= 7.4);
  assert.equal(cuts[0], 0);
  assert.equal(cuts.at(-1), recording.length);
});

test('a long clipped introduction does not drown out the clean reference window', () => {
  const rate = 24000;
  const recording = new Float32Array(20 * rate).fill(1);
  recording.fill(0.09, 10 * rate);
  const clip = voiceReference(recording, rate);
  assert.equal(clip.length, 10 * rate);
  assert.ok(clip.every(sample => sample > 0 && sample < 0.4));
});

test('compact references preserve short pauses and never shrink below three seconds', () => {
  const rate = 24000;
  const original = new Float32Array(6 * rate).fill(0.2);
  original.fill(0, rate, rate + 0.2 * rate);
  original.fill(0, 2 * rate, 3 * rate);
  const compact = compactReference(original, rate);
  assert.equal(compact.length, 5.2 * rate);
  assert.equal(compact[rate + 500], 0);
  assert.equal(original.length, 6 * rate);
  const short = original.subarray(0, 3.1 * rate);
  assert.equal(compactReference(short, rate), short);
  assert.equal(compactReference(compact, rate), compact);
});

test('voice scoring ignores magnitude and invalid embeddings cannot win', () => {
  const target = [1, 0];
  assert.equal(speakerSimilarity(target, [2, 0]), 1);
  assert.equal(speakerSimilarity(target, [0, 2]), 0);
  assert.ok(!Number.isFinite(speakerSimilarity(target, [0, 0])));
});

test('peak limiting preserves waveform ratios and leaves clean samples alone', () => {
  assert.equal(peakScale([0.1, -0.5]), 1);
  assert.equal(peakScale([0, 0]), 1);
  assert.equal(peakScale([0.5, -2]), 0.48);
});

test('long reference clips are disjoint and reject silent or clipped extras', () => {
  const rate = 24000;
  const audio = new Float32Array(30 * rate).fill(0.3);
  const clips = referenceClips(audio, rate);
  assert.deepEqual(clips.map(c => c.length), [10 * rate, 10 * rate, 10 * rate]);
  assert.deepEqual(clips.map(c => c.byteOffset / c.BYTES_PER_ELEMENT), [0, 10 * rate, 20 * rate]);
  audio.fill(1, 0, 10 * rate);
  audio.fill(0, 20 * rate);
  const [only, extra] = referenceClips(audio, rate);
  assert.equal(extra, undefined);
  assert.equal(only.byteOffset / only.BYTES_PER_ELEMENT, 10 * rate);
  const sample = audio.subarray(0, 10 * rate);
  sample.fill(0.35, 4 * rate);
  assert.ok(voiceReference(sample, rate, 6).every(x => x < 0.4));
});

test('speaker pooling preserves magnitude and ignores invalid vectors', () => {
  const speaker = Float32Array.of(2, 0);
  poolSpeakers(speaker, [
    { vector: [0, 30], weight: 0.5 },
    { vector: [0, 0], weight: 1 },
    { vector: [NaN, 1], weight: 1 },
  ]);
  assert.ok(Math.abs(Math.hypot(...speaker) - 2) < 1e-6);
  assert.equal(speaker[1] / speaker[0], 0.5);
});

test('tone matching moves band balance toward the reference while retaining time and level', () => {
  const rate = 24000;
  function sound(low, high) {
    return Float32Array.from({ length: rate }, (_, i) => {
      const phase = 2 * Math.PI * i / rate;
      return low * Math.sin(180 * phase) + high * Math.sin(1980 * phase);
    });
  }
  const target = voiceProfile(sound(0.3, 0.1), rate);
  const original = sound(0.1, 0.3);
  const result = matchTone(original, rate, target);
  const error = audio => voiceProfile(audio, rate).bands.reduce((sum, value, i) => sum + Math.abs(value - target.bands[i]), 0);
  const power = audio => audio.reduce((sum, sample) => sum + sample ** 2, 0) / audio.length;
  assert.ok(error(result) < error(original));
  const balanced = matchTone(original, rate, target, 'balanced');
  const strong = matchTone(original, rate, target, 'strong');
  assert.ok(error(strong) < error(balanced) && error(balanced) < error(result));
  assert.equal(strong.length, original.length);
  assert.ok(Math.abs(power(strong) / power(original) - 1) < 1e-5);
  assert.deepEqual(matchTone(original, rate, target, 'original'), result);
  assert.ok(Math.abs(power(result) / power(original) - 1) < 1e-5);
  assert.equal(result.length, original.length);
  assert.deepEqual(original, sound(0.1, 0.3));
  assert.deepEqual(matchTone(original, rate, voiceProfile(sound(0.2, 0.6), rate)), original);
});

test('tone matching skips silence and insufficient active speech', () => {
  const rate = 24000;
  const sparse = new Float32Array(rate);
  sparse.fill(0.1, 0, rate / 5);
  assert.equal(voiceProfile(sparse, rate), null);
  assert.equal(matchTone(sparse, rate, { bands: [0, -2, -4, -6, -8] }), sparse);
  assert.equal(voiceProfile(new Float32Array(rate), rate), null);
});

test('cadence uses repeated internal pauses and ignores long interruptions and edge silence', () => {
  const rate = 24000;
  const frame = rate * 0.04;
  const reference = new Float32Array(frame * 100);
  for (const start of [5, 25, 60, 80]) reference.fill(0.2, start * frame, (start + 10) * frame);
  const { pause } = voiceProfile(reference, rate);
  assert.equal(pause, 0.4);
  assert.equal(voiceProfile(reference.subarray(0, frame * 55), rate).pause, null);
  assert.equal(edgeSilence(reference, rate, true), frame * 5);
  assert.equal(edgeSilence(reference, rate, false), frame * 10);
  assert.equal(pauseLength(0.17, null), 0.17);
  assert.equal(pauseLength(0.05, pause), 0.05);
  assert.ok(pauseLength(0.17, pause) > pauseLength(0.17, 0.12));
  assert.ok(pauseLength(0.31, pause) > pauseLength(0.21, pause));
});

test('emphasis follows reference dynamics without raising silent frames or changing timing', () => {
  const rate = 24000;
  function speech(soft) {
    return Float32Array.from({ length: rate * 3 }, (_, i) => {
      const position = i % rate;
      const gain = position < 0.4 * rate ? soft : position < 0.8 * rate ? 0.4 : 0;
      return gain * Math.sin(2 * Math.PI * 200 * i / rate);
    });
  }
  for (const [a, b] of [[0.2, 0.08], [0.08, 0.2]]) {
    const original = speech(a);
    const target = voiceProfile(speech(b), rate);
    const result = matchTone(original, rate, target);
    const distance = audio => Math.abs(voiceProfile(audio, rate).contrast - target.contrast);
    assert.ok(distance(result) < distance(original));
    const emphasis = matchTone(original, rate, target, 'emphasis');
    const shifted = { ...target, bands: target.bands.map(db => db + 8) };
    assert.deepEqual(matchTone(original, rate, shifted, 'emphasis'), emphasis);
    assert.ok(distance(emphasis) < distance(original));
    assert.equal(result.length, original.length);
    assert.equal(Math.abs(result[rate * 0.9]), 0);
  }
});

test('automatic timbre selection compares processed candidates and rejects invalid scores', async () => {
  const rate = 1000;
  const samples = new Float32Array(rate).fill(0.1);
  const render = name => samples.map(() => name);
  const levels = [1, 2, 3, 4];
  const winner = await bestTimbre(samples, rate, levels, render,
    async clip => [0, 0.6, NaN, 0.5, 0.85][clip[0]]);
  assert.equal(winner.pcm[0], 4);
  assert.equal(winner.score, 0.85);
  for (const fixed of [NaN, 0.5]) {
    const fallback = await bestTimbre(samples, rate, levels, render, async () => fixed);
    assert.equal(fallback.pcm[0], 1);
  }
  const quiet = await bestTimbre(new Float32Array(rate), rate, levels, render, assert.fail);
  assert.equal(quiet.pcm[0], 1);
});

test('automatic timbre selection includes the end of long speech and weights voiced time', async () => {
  const rate = 1000;
  const samples = new Float32Array(20 * rate).fill(0.1);
  samples.fill(0, 2 * rate, 10 * rate);
  assert.deepEqual(comparisonRanges(samples, rate), [
    { start: 0, end: 10000, active: 50 }, { start: 10000, end: 20000, active: 250 },
  ]);
  const best = await bestTimbre(samples, rate, [1, 2],
    level => samples.map((_, i) => i < 10 * rate ? level : 3 - level),
    async clip => clip[0] === 1 ? 0.95 : 0.65);
  assert.equal(best.pcm[0], 2);
  assert.ok(Math.abs(best.score - 0.9) < 1e-6);
});

test('conversion strength limits pitch correction and skips unreliable estimates', () => {
  const target = { center: 90, range: 3 };
  const lower = { center: 88, range: 4 };
  assert.equal(pitchShift(target, lower, 'original'), 0);
  assert.equal(pitchShift(target, lower, 'balanced'), 1);
  assert.equal(pitchShift(lower, target, 'strong'), -1.6);
  assert.equal(pitchShift(target, { ...lower, center: 80 }, 'strong'), 2.5);
  assert.equal(pitchShift(target, { ...lower, center: 100 }, 'balanced'), -1.5);
  for (const bad of [null, { ...lower, range: 11 }, { ...lower, center: NaN }, { ...lower, center: 89.8 }]) {
    assert.equal(pitchShift(target, bad, 'strong'), 0);
    assert.equal(pitchShift(bad, target, 'balanced'), 0);
  }
});

test('pitch comparison catches changes in register and range while tolerating unvoiced clips', () => {
  const rate = 24000;
  function profile(low, high) {
    const audio = Float32Array.from({ length: rate }, (_, i) => {
      const frequency = i < rate / 2 ? low : high;
      return 0.2 * Math.sin(2 * Math.PI * frequency * i / rate);
    });
    return pitchProfile(audio, rate);
  }
  const original = profile(120, 150);
  const silence = pitchProfile(new Float32Array(rate), rate);
  assert.equal(silence, null);
  assert.ok(Math.abs(profile(235, 235).center - 12 * Math.log2(235)) < 0.05);
  assert.ok(Math.abs(original.range - 12 * Math.log2(150 / 120)) < 0.2);
  assert.equal(preservesPitch(original, original, profile(240, 300)), false);
  assert.equal(preservesPitch(original, original, profile(150, 150)), false);
  assert.equal(preservesPitch(original, original, silence), false);
  assert.equal(preservesPitch(original, silence, silence), true);
  assert.equal(preservesPitch(original, profile(150, 150), original), true);
});
