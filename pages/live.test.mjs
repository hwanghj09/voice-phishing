import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('../live-worklet.js', import.meta.url), 'utf8');
const timbreSource = readFileSync(new URL('../timbre-worklet.js', import.meta.url), 'utf8');
const model = readFileSync(new URL('../live-timbre.bin', import.meta.url));
const weights = new Float32Array(model.buffer, model.byteOffset, model.byteLength / 4);

function timbreProcessor(sampleRate) {
  let instance;
  runInNewContext(timbreSource, {
    sampleRate,
    AudioWorkletProcessor: class {},
    registerProcessor(name, Processor) {
      assert.equal(name, 'live-timbre');
      instance = new Processor({ processorOptions: { weights } });
    },
  });
  return instance;
}

function convert(effect, input, voice, strength) {
  const output = new Float32Array(input.length);
  for (let i = 0; i < input.length; i += 128) {
    effect.process([[input.subarray(i, i + 128)]], [[output.subarray(i, i + 128)]],
      { voice: [voice], strength: [strength] });
  }
  assert.ok(output.every(Number.isFinite));
  return output;
}

function rms(signal) {
  return Math.sqrt(signal.reduce((sum, x) => sum + x * x, 0) / signal.length);
}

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
  test(`neural timbres differ at identical pitch and preserve silence at ${rate} Hz`, () => {
    const input = Float32Array.from({ length: 16384 }, (_, i) => {
      const phase = i * 2 * Math.PI * 145 / rate;
      return 0.12 * Math.sin(phase) + 0.08 * Math.sin(4 * phase) + 0.06 * Math.sin(13 * phase);
    });
    const voices = [1, 2, 3].map(id => {
      const effect = timbreProcessor(rate);
      const audio = convert(effect, input, id, 1).subarray(4096);
      assert.ok(rms(audio) > 0.04 && rms(audio) < 0.22);
      const tail = convert(effect, new Float32Array(4096), id, 1);
      assert.equal(rms(tail.subarray(2048)), 0);
      return audio;
    });
    for (const [i, a] of voices.entries()) {
      for (const b of voices.slice(i + 1)) {
        const rmsA = rms(a), rmsB = rms(b);
        const diff = a.map((x, k) => x / rmsA - b[k] / rmsB);
        assert.ok(rms(diff) > 0.05);
      }
    }
  });

  test(`zero strength and manual mode reconstruct the input at ${rate} Hz`, () => {
    const input = Float32Array.from({ length: 8192 }, (_, i) => Math.sin(i * 0.128) * 0.18);
    for (const [voice, strength] of [[0, 1], [2, 0]]) {
      const output = convert(timbreProcessor(rate), input, voice, strength);
      for (let i = 1024; i < output.length; i++) assert.ok(Math.abs(output[i] - input[i - 1024]) < 1e-6);
    }
  });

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
