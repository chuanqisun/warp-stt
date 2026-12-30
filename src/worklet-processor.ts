/**
 * Whistle AudioWorkletProcessor — plain JS source exported as a string so
 * `MicrophoneCapture` can load the AudioWorklet via an inline Blob URL with
 * zero custom bundler plugins and full compatibility across any custom base path.
 *
 * Captures mono microphone audio, resamples from native `sampleRate` (e.g. 48/44.1 kHz)
 * to 16 kHz mono Float32 PCM using linear-interpolated anti-aliased decimation, and
 * transfers 80 ms chunks (1,280 samples) to the main thread / worker.
 */
export const WORKLET_PROCESSOR_CODE = `
class WhistleCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.ratio = sampleRate / this.targetRate;
    this.chunkSize = 1280;
    this.outBuf = new Float32Array(this.chunkSize);
    this.outPos = 0;
    this.phase = 0;
    this.prevSample = 0;
    this.lpState = 0;
    if (sampleRate > this.targetRate) {
      const rc = 1 / (2 * Math.PI * 7200);
      const dt = 1 / sampleRate;
      this.lpAlpha = dt / (rc + dt);
    } else {
      this.lpAlpha = 1.0;
    }
    this.active = true;
    this.port.onmessage = (e) => {
      if (e.data && e.data.type === 'stop') this.active = false;
    };
  }

  process(inputs) {
    if (!this.active) return false;
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch0 = input[0];
    if (!ch0 || ch0.length === 0) return true;

    const n = ch0.length;
    const numCh = input.length;

    if (Math.abs(this.ratio - 1.0) < 1e-4) {
      for (let i = 0; i < n; i++) {
        let s = ch0[i];
        if (numCh > 1) {
          for (let c = 1; c < numCh; c++) s += input[c][i];
          s /= numCh;
        }
        this.pushSample(s);
      }
      return true;
    }

    for (let i = 0; i < n; i++) {
      let raw = ch0[i];
      if (numCh > 1) {
        for (let c = 1; c < numCh; c++) raw += input[c][i];
        raw /= numCh;
      }
      this.lpState += this.lpAlpha * (raw - this.lpState);
      const cur = this.lpState;

      while (this.phase < 1.0) {
        const interp = this.prevSample + (cur - this.prevSample) * this.phase;
        this.pushSample(interp);
        this.phase += this.ratio;
      }
      this.phase -= 1.0;
      this.prevSample = cur;
    }
    return true;
  }

  pushSample(s) {
    this.outBuf[this.outPos++] = s;
    if (this.outPos >= this.chunkSize) {
      const chunk = this.outBuf;
      this.outBuf = new Float32Array(this.chunkSize);
      this.outPos = 0;
      this.port.postMessage({ type: 'chunk', pcm: chunk }, [chunk.buffer]);
    }
  }
}

registerProcessor('whistle-capture-processor', WhistleCaptureProcessor);
`;
