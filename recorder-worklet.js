class VoiceRecorder extends AudioWorkletProcessor {
  constructor({ processorOptions }) {
    super();
    this.remaining = processorOptions.maxFrames;
    this.buffer = new Float32Array(4096);
    this.offset = 0;
    this.stopped = false;
    this.port.onmessage = () => this.finish();
  }

  publish() {
    if (!this.offset) return;
    const samples = this.buffer.slice(0, this.offset);
    this.port.postMessage(samples, [samples.buffer]);
    this.offset = 0;
  }

  finish() {
    if (this.stopped) return;
    this.stopped = true;
    this.publish();
    this.port.postMessage(null);
  }

  process(inputs) {
    const channel = inputs[0][0];
    if (this.stopped || !channel) return !this.stopped;
    for (const sample of channel) {
      this.buffer[this.offset++] = sample;
      this.remaining -= 1;
      if (this.offset === this.buffer.length) this.publish();
      if (this.remaining === 0) {
        this.finish();
        return false;
      }
    }
    return true;
  }
}

registerProcessor('voice-recorder', VoiceRecorder);
