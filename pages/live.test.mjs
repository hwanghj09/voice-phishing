import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('../live-worklet.js', import.meta.url), 'utf8');

function processor(sampleRate) {
  let instance;
  runInNewContext(source, {
    sampleRate,
    AudioWorkletProcessor: class {},
    registerProcessor(name, Processor) {
      assert.equal(name, 'live-pitch');
      instance = new Processor();
    },
  });
  return instance;
}

function render(rate, blocks, pitch, sample) {
  const effect = processor(rate);
  const result = new Float32Array(blocks * 128);
  for (let block = 0; block < blocks; block++) {
    const start = block * 128;
    const input = Float32Array.from({ length: 128 }, (_, i) => sample(start + i));
    const output = result.subarray(start, start + 128);
    effect.process([[input]], [[output]], { semitones: [pitch(block)] });
  }
  return result;
}

for (const rate of [44100, 48000]) {
  test(`unshifted microphone samples keep their timing at ${rate} Hz`, () => {
    const impulse = render(rate, 120, () => 0, i => i === 0 ? 1 : 0);
    assert.equal(impulse.indexOf(1), Math.round(0.034 * rate));
    assert.equal(impulse.filter(Boolean).length, 1);
  });

  test(`live pitch changes preserve stream duration and continuity at ${rate} Hz`, () => {
    const steps = [-6, -3, 0, 3, 6];
    const blocks = Math.ceil(rate / 128);
    const audio = render(rate, steps.length * blocks, block => steps[Math.floor(block / blocks)],
      i => Math.sin(2 * Math.PI * 220 * i / rate));
    assert.ok(audio.every(Number.isFinite));
    for (let i = 1; i < audio.length; i++) assert.ok(Math.abs(audio[i] - audio[i - 1]) < 0.1);
    steps.forEach((semitones, index) => {
      const end = (index + 1) * blocks * 128;
      const length = Math.floor(rate * 0.8);
      let crossings = 0;
      for (let i = end - length; i < end; i++) {
        if (audio[i - 1] < 0 && audio[i] >= 0) crossings++;
      }
      const hz = crossings * rate / length;
      assert.ok(Math.abs(hz - 220 * 2 ** (semitones / 12)) < 3, `measured ${hz} Hz`);
    });
  });
}
