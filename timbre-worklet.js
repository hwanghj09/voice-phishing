// Streaming neural spectral mapping. All scratch space is allocated at startup.
const bands = 32;
const hidden = 64;

class SpectralMapper {
  constructor(weights) {
    let index = 0;
    const take = count => {
      const segment = weights.subarray(index, index + count);
      index += count;
      return segment;
    };
    this.first = take(bands * hidden);
    this.firstBias = take(hidden);
    this.second = take(hidden * hidden);
    this.secondBias = take(hidden);
    this.last = take(hidden * bands * 3);
    this.lastBias = take(bands * 3);
    if (index !== weights.length || !weights.every(Number.isFinite)) {
      throw new Error('Invalid timbre model');
    }
    this.a = new Float32Array(hidden);
    this.b = new Float32Array(hidden);
  }

  layer(input, weights, bias, output, start = 0, relu = true) {
    let position = start * input.length;
    for (let i = 0; i < output.length; i++) {
      let sum = bias[start + i];
      for (let j = 0; j < input.length; j++) sum += weights[position++] * input[j];
      output[i] = relu ? Math.max(0, sum) : sum;
    }
  }

  predict(features, voice, gains) {
    this.layer(features, this.first, this.firstBias, this.a);
    this.layer(this.a, this.second, this.secondBias, this.b);
    this.layer(this.b, this.last, this.lastBias, gains, (voice - 1) * bands, false);
  }
}

// In-place radix-2 FFT with precomputed twiddles for the audio thread.
class Spectrum {
  constructor(size) {
    this.real = new Float32Array(size);
    this.imag = new Float32Array(size);
    this.reverse = new Uint32Array(size);
    for (let i = 1; i < size; i++) {
      this.reverse[i] = (this.reverse[i >> 1] >> 1) | ((i & 1) * size / 2);
    }
    this.cos = Float32Array.from({ length: size / 2 }, (_, i) => Math.cos(2 * Math.PI * i / size));
    this.sin = Float32Array.from({ length: size / 2 }, (_, i) => Math.sin(2 * Math.PI * i / size));
  }

  transform(direction) {
    const { real, imag, reverse, cos, sin } = this;
    const size = real.length;
    for (let i = 0; i < size; i++) {
      const j = reverse[i];
      if (i >= j) continue;
      const re = real[i], im = imag[i];
      real[i] = real[j];
      imag[i] = imag[j];
      real[j] = re;
      imag[j] = im;
    }
    for (let width = 2; width <= size; width *= 2) {
      const stride = size / width;
      const half = width / 2;
      for (let base = 0; base < size; base += width) {
        for (let i = base, k = 0; i < base + half; i++, k += stride) {
          const j = i + half;
          const re = real[j] * cos[k] - direction * imag[j] * sin[k];
          const im = imag[j] * cos[k] + direction * real[j] * sin[k];
          real[j] = real[i] - re;
          imag[j] = imag[i] - im;
          real[i] += re;
          imag[i] += im;
        }
      }
    }
  }
}

class LiveTimbre extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [
      { name: 'voice', defaultValue: 0, minValue: 0, maxValue: 3, automationRate: 'k-rate' },
      { name: 'strength', defaultValue: 1, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
    ];
  }

  constructor({ processorOptions }) {
    super();
    this.mapper = new SpectralMapper(processorOptions.weights);
    const size = 2 ** Math.round(Math.log2(sampleRate * 0.022));
    this.hop = size / 2;
    this.input = new Float32Array(size);
    this.output = new Float32Array(size);
    this.position = 0;
    this.fft = new Spectrum(size);
    this.window = Float32Array.from({ length: size }, (_, i) => Math.sin(Math.PI * (i + 0.5) / size));
    this.features = new Float32Array(bands);
    this.gains = new Float32Array(bands);
    this.smooth = new Float32Array(bands);
    this.weights = new Float32Array(bands);
    this.bins = Math.min(this.hop, Math.ceil(8000 * size / sampleRate));
    this.band = new Uint8Array(this.bins);
    this.fraction = new Float32Array(this.bins);
    for (let i = 0; i < this.bins; i++) {
      const pos = (bands - 1) * Math.log1p(i * sampleRate / size / 700) / Math.log1p(8000 / 700);
      const left = Math.floor(pos);
      const mix = pos - left;
      this.band[i] = left;
      this.fraction[i] = mix;
      this.weights[left] += 1 - mix;
      this.weights[left + 1] += mix;
    }
  }

  map(voice, strength) {
    const { real, imag } = this.fft;
    const { features, gains, smooth, band, fraction } = this;
    features.fill(0);
    let total = 0;
    for (let i = 0; i < this.bins; i++) {
      const energy = real[i] ** 2 + imag[i] ** 2;
      features[band[i]] += energy * (1 - fraction[i]);
      features[band[i] + 1] += energy * fraction[i];
      total += energy;
    }
    if (voice && strength && total > 1e-7) {
      let mean = 0;
      for (let i = 0; i < bands; i++) {
        features[i] = 10 * Math.log10(features[i] / Math.max(1e-6, this.weights[i]) + total * 1e-8);
        mean += features[i] / bands;
      }
      for (let i = 0; i < bands; i++) features[i] = (features[i] - mean) / 18;
      this.mapper.predict(features, voice, gains);
    } else {
      gains.fill(0);
    }

    // Bound each predicted change and compensate for changes in overall level.
    let adjusted = 0;
    for (let i = 0; i < bands; i++) {
      const db = Math.max(-10, Math.min(10, gains[i] * 12)) * strength;
      smooth[i] += 0.55 * (db - smooth[i]);
      gains[i] = 10 ** (smooth[i] / 20);
    }
    for (let i = 0; i < this.bins; i++) {
      const k = band[i];
      const gain = gains[k] + fraction[i] * (gains[k + 1] - gains[k]);
      adjusted += (real[i] ** 2 + imag[i] ** 2) * gain * gain;
    }
    const trim = Math.min(1.8, Math.sqrt((total + 1e-8) / (adjusted + 1e-8)));
    for (let i = 0; i < this.bins; i++) {
      const k = band[i];
      const gain = trim * (gains[k] + fraction[i] * (gains[k + 1] - gains[k]));
      const scale = 1 + (gain - 1) * Math.min(1, (this.bins - i) / 16);
      real[i] *= scale;
      imag[i] *= scale;
      if (i) {
        real[real.length - i] = real[i];
        imag[imag.length - i] = -imag[i];
      }
    }
  }

  frame(voice, strength) {
    const { input, output, window, hop, fft } = this;
    const { real, imag } = fft;
    const size = input.length;
    for (let i = 0; i < size; i++) real[i] = input[i] * window[i];
    imag.fill(0);
    fft.transform(-1);
    this.map(voice, strength);
    fft.transform(1);
    for (let i = 0; i < hop; i++) {
      output[i] = output[i + hop] + real[i] * window[i] / size;
      output[i + hop] = real[i + hop] * window[i + hop] / size;
    }
    input.copyWithin(0, hop);
  }

  process(inputs, outputs, params) {
    const input = inputs[0][0];
    const output = outputs[0][0];
    for (let i = 0; i < output.length; i++) {
      this.input[this.hop + this.position] = input ? input[i] : 0;
      output[i] = this.output[this.position++];
      if (this.position === this.hop) {
        this.frame(Math.round(params.voice[0]), params.strength[0]);
        this.position = 0;
      }
    }
    return true;
  }
}

registerProcessor('live-timbre', LiveTimbre);
