// SPDX-License-Identifier: Apache-2.0
// AudioWorklet processor exported as a plain JS string (zero custom Vite plugins, subpath-safe).

export const WORKLET_PROCESSOR_NAME = "warp-stt-capture";

export const WORKLET_PROCESSOR_CODE: string = `
class WarpSttCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.ratio = sampleRate / this.targetRate;
    this.chunkSize = 1280; // 80 ms @ 16 kHz
    this.outBuf = new Float32Array(this.chunkSize);
    this.outPos = 0;
    this.phase = 0;
    this.prev = 0;
    this.lp = 0;
    if (sampleRate > this.targetRate) {
      const rc = 1 / (2 * Math.PI * 7200);
      const dt = 1 / sampleRate;
      this.alpha = dt / (rc + dt);
    } else {
      this.alpha = 1.0;
    }
    this.active = true;
    this.port.onmessage = (e) => {
      if (e.data && e.data.type === 'stop') this.active = false;
    };
  }

  process(inputs) {
    if (!this.active) return false;
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0] || input[0].length === 0) return true;
    const ch0 = input[0];
    const n = ch0.length;
    const numCh = input.length;

    if (Math.abs(this.ratio - 1.0) < 1e-4) {
      for (let i = 0; i < n; i++) {
        let s = ch0[i];
        if (numCh > 1) {
          for (let c = 1; c < numCh; c++) s += input[c][i];
          s /= numCh;
        }
        this.push(s);
      }
      return true;
    }

    for (let i = 0; i < n; i++) {
      let raw = ch0[i];
      if (numCh > 1) {
        for (let c = 1; c < numCh; c++) raw += input[c][i];
        raw /= numCh;
      }
      this.lp += this.alpha * (raw - this.lp);
      const cur = this.lp;
      while (this.phase < 1.0) {
        this.push(this.prev + (cur - this.prev) * this.phase);
        this.phase += this.ratio;
      }
      this.phase -= 1.0;
      this.prev = cur;
    }
    return true;
  }

  push(s) {
    this.outBuf[this.outPos++] = s;
    if (this.outPos >= this.chunkSize) {
      const chunk = this.outBuf;
      this.outBuf = new Float32Array(this.chunkSize);
      this.outPos = 0;
      this.port.postMessage({ type: 'chunk', pcm: chunk }, [chunk.buffer]);
    }
  }
}

registerProcessor('${WORKLET_PROCESSOR_NAME}', WarpSttCaptureProcessor);
`;
