// Pitch-shift mono speech by overlapping short, waveform-aligned grains.
// The output always advances by one sample per input sample.
class LivePitch extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [{ name: 'semitones', defaultValue: 0, minValue: -6, maxValue: 6, automationRate: 'k-rate' }];
  }

  constructor() {
    super();
    this.hop = Math.round(sampleRate * 0.020);
    this.delay = Math.round(sampleRate * 0.034);
    this.radius = Math.round(sampleRate * 0.007);
    this.step = Math.max(1, Math.round(sampleRate / 8000));
    this.buffer = new Float32Array(2 ** Math.ceil(Math.log2(sampleRate * 0.1)));
    this.mask = this.buffer.length - 1;
    this.fade = Float32Array.from({ length: this.hop }, (_, i) =>
      0.5 - 0.5 * Math.cos(Math.PI * i / this.hop));
    this.write = 0;
    this.offset = 0;
    this.start = -this.delay - this.hop;
    this.ratio = 1;
  }

  read(position) {
    const left = Math.floor(position);
    const a = this.buffer[left & this.mask];
    return a + (this.buffer[(left + 1) & this.mask] - a) * (position - left);
  }

  align(center, ratio) {
    if (ratio === 1) return center;
    // Search around a fixed delay, so speech never drifts behind the mic.
    // The first half of the overlap is already available even at +6 semitones.
    const limit = this.hop >> 1;
    let best = center;
    let highest = 0;
    for (let shift = -this.radius; shift <= this.radius; shift += this.step) {
      let dot = 0;
      let energy = 1e-8;
      for (let i = 0; i < limit; i += this.step) {
        const a = this.read(this.previous + i * this.previousRatio);
        const b = this.read(center + shift + i * ratio);
        dot += a * b;
        energy += a * a + b * b;
      }
      const score = 2 * dot / energy - 0.05 * Math.abs(shift) / this.radius;
      if (score > highest) {
        highest = score;
        best = center + shift;
      }
    }
    return best;
  }

  process(inputs, outputs, parameters) {
    const input = inputs[0][0];
    const output = outputs[0][0];
    for (let i = 0; i < output.length; i++) {
      this.buffer[this.write & this.mask] = input ? input[i] : 0;
      if (this.offset === 0) {
        this.previous = this.start + this.hop * this.ratio;
        this.previousRatio = this.ratio;
        this.ratio = 2 ** (parameters.semitones[0] / 12);
        this.start = this.align(this.write - this.delay, this.ratio);
      }
      const tail = this.read(this.previous + this.offset * this.previousRatio);
      const head = this.read(this.start + this.offset * this.ratio);
      output[i] = tail + (head - tail) * this.fade[this.offset];
      this.write++;
      if (++this.offset === this.hop) this.offset = 0;
    }
    return true;
  }
}

registerProcessor('live-pitch', LivePitch);
