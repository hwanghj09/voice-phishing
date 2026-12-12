import assert from 'node:assert/strict';
import test from 'node:test';
import {
  compactReference, normalizeKorean, peakScale, quietCuts, speakerSimilarity, speechGroups, voiceReference,
} from './quality.js';

test('reads Korean clocks, decimals, dates, and counters in context', () => {
  assert.equal(normalizeKorean('2시 30분에 3명이 3.5%를 확인합니다.'), '두 시 삼십분에 세 명이 삼 점 오 퍼센트를 확인합니다.');
  assert.equal(normalizeKorean('2026-10-12 09:08'), '이천이십육 년 시 월 십이 일 아홉 시 팔 분');
  assert.equal(normalizeKorean('6월에 만나요. 10월12일에도 만나요.'), '유 월에 만나요. 시 월 십이일에도 만나요.');
  assert.equal(normalizeKorean('금액은 1,500원입니다. 20명에게 안내합니다.'), '금액은 천오백원입니다. 스무 명에게 안내합니다.');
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
