import {
  AudioRecorder,
  LATENCY_PRESETS,
  MicrophoneCapture,
  WHISTLE_SAMPLE_RATE,
  WhistleWorkerClient,
  decodeAudioFile,
  detectCapabilities,
  encodeWav,
  type DecodeMode,
  type LatencyPreset,
  type StreamOptions,
  type StreamUpdate,
} from 'whistle-wasm';
import WhistleWorker from 'whistle-wasm/worker?worker';
import wasmMtUrl from 'whistle-wasm/wasm/whistle_mt.wasm?url';
import wasmStUrl from 'whistle-wasm/wasm/whistle_st.wasm?url';
import enModelUrl from '../../models/whistle-en.cact?url';
import multiModelUrl from '../../baseline/whistle.cact?url';
import sampleWavUrl from '../../data/librispeech/clean_00.wav?url';

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
};

// Engine controls
const modelVariantSelect = $<HTMLSelectElement>('model-variant');
const modelUrlInput = $<HTMLInputElement>('model-url');
const threadSelect = $<HTMLSelectElement>('thread-select');
const btnLoad = $<HTMLButtonElement>('btn-load');
const engineStatus = $<HTMLOutputElement>('engine-status');
const capInfo = $<HTMLOutputElement>('capabilities-info');

const MODEL_PRESET_URLS: Record<string, string> = {
  english: enModelUrl,
  multilingual: multiModelUrl,
};

modelUrlInput.value = enModelUrl;

modelVariantSelect.addEventListener('change', () => {
  const presetUrl = MODEL_PRESET_URLS[modelVariantSelect.value];
  if (presetUrl) modelUrlInput.value = presetUrl;
});

modelUrlInput.addEventListener('input', () => {
  const url = modelUrlInput.value.trim();
  if (url === MODEL_PRESET_URLS.english) {
    modelVariantSelect.value = 'english';
  } else if (url === MODEL_PRESET_URLS.multilingual) {
    modelVariantSelect.value = 'multilingual';
  } else {
    modelVariantSelect.value = 'custom';
  }
});

// Live streaming controls
const btnStreamStart = $<HTMLButtonElement>('btn-stream-start');
const btnStreamStop = $<HTMLButtonElement>('btn-stream-stop');
const btnStreamSim = $<HTMLButtonElement>('btn-stream-sim');
const btnStreamClear = $<HTMLButtonElement>('btn-stream-clear');
const streamPresetSelect = $<HTMLSelectElement>('stream-preset');
const streamDecodeSelect = $<HTMLSelectElement>('stream-decode-mode');
const rangeCommitLag = $<HTMLInputElement>('range-commit-lag');
const rangeStabilitySpan = $<HTMLInputElement>('range-stability-span');
const rangeHopMs = $<HTMLInputElement>('range-hop-ms');
const rangeMaxWindow = $<HTMLInputElement>('range-max-window');
const rangeEndpoint = $<HTMLInputElement>('range-endpoint');
const valCommitLag = $<HTMLOutputElement>('val-commit-lag');
const valStabilitySpan = $<HTMLOutputElement>('val-stability-span');
const valHopMs = $<HTMLOutputElement>('val-hop-ms');
const valMaxWindow = $<HTMLOutputElement>('val-max-window');
const valEndpoint = $<HTMLOutputElement>('val-endpoint');
const streamLevel = $<HTMLMeterElement>('stream-level');
const streamCommittedEl = $<HTMLSpanElement>('stream-committed');
const streamPendingEl = $<HTMLElement>('stream-pending');
const streamStatsEl = $<HTMLPreElement>('stream-stats');

// Whole audio controls
const wholeDecodeSelect = $<HTMLSelectElement>('whole-decode-mode');
const wholeTimestampsCb = $<HTMLInputElement>('whole-timestamps');
const btnRecStart = $<HTMLButtonElement>('btn-rec-start');
const btnRecStop = $<HTMLButtonElement>('btn-rec-stop');
const btnWholeSample = $<HTMLButtonElement>('btn-whole-sample');
const inputAudioFile = $<HTMLInputElement>('input-audio-file');
const recStatusEl = $<HTMLOutputElement>('rec-status');
const recLevel = $<HTMLMeterElement>('rec-level');
const wholePlayback = $<HTMLAudioElement>('whole-playback');
const wholeTranscriptEl = $<HTMLParagraphElement>('whole-transcript');
const wholeStatsEl = $<HTMLPreElement>('whole-stats');
const wholeWordsEl = $<HTMLPreElement>('whole-words');

const caps = detectCapabilities();
capInfo.textContent =
  `SIMD=${caps.simd} | RelaxedSIMD=${caps.relaxedSimd} | SharedArrayBuffer=${caps.sharedArrayBuffer} ` +
  `| crossOriginIsolated=${caps.crossOriginIsolated} | AudioWorklet=${caps.audioWorklet} ` +
  `| hwThreads=${caps.hardwareConcurrency} (rec=${caps.recommendedThreads})`;

let client: WhistleWorkerClient | null = null;
let micCapture: MicrophoneCapture | null = null;
let recorder: AudioRecorder | null = null;
let streamingActive = false;
let simAbort = false;
let pushQueue: Promise<unknown> = Promise.resolve();
let playbackUrl: string | null = null;

function setControlsReady(ready: boolean): void {
  btnStreamStart.disabled = !ready || streamingActive;
  btnStreamStop.disabled = !ready || !streamingActive;
  btnStreamSim.disabled = !ready || streamingActive;
  btnRecStart.disabled = !ready || streamingActive;
  btnWholeSample.disabled = !ready || streamingActive;
  inputAudioFile.disabled = !ready || streamingActive;
}

function readStreamOptions(): StreamOptions {
  return {
    preset: streamPresetSelect.value as LatencyPreset,
    decodeMode: streamDecodeSelect.value as DecodeMode,
    commitLagMs: Number(rangeCommitLag.value),
    stabilitySpanMs: Number(rangeStabilitySpan.value),
    hopMs: Number(rangeHopMs.value),
    maxWindowMs: Number(rangeMaxWindow.value) * 1000,
    endpointSilenceMs: Number(rangeEndpoint.value),
  };
}

function syncSlidersFromPreset(preset: LatencyPreset): void {
  const p = LATENCY_PRESETS[preset];
  rangeCommitLag.value = String(p.commitLagMs);
  rangeStabilitySpan.value = String(p.stabilitySpanMs);
  rangeHopMs.value = String(p.hopMs);
  rangeMaxWindow.value = String(Math.round(p.maxWindowMs / 1000));
  valCommitLag.textContent = rangeCommitLag.value;
  valStabilitySpan.textContent = rangeStabilitySpan.value;
  valHopMs.textContent = rangeHopMs.value;
  valMaxWindow.textContent = rangeMaxWindow.value;
  valEndpoint.textContent = rangeEndpoint.value;
}

function renderStreamUpdate(u: StreamUpdate): void {
  streamCommittedEl.textContent = u.committed;
  streamPendingEl.textContent = u.pending ? ` ${u.pending}` : '';
  const s = u.stats;
  streamStatsEl.textContent =
    `final=${u.isFinal} | passes=${s.passes} | last=${s.lastPassMs}ms mean=${s.meanPassMs}ms max=${s.maxPassMs}ms ` +
    `| window=${s.activeWindowSec}s / total=${s.totalAudioSec}s | trims=${s.trimCount} ` +
    `| CPU=${s.cpuPercent}% | RT misses=${s.realtimeMisses} | committedWords=${u.committedWords.length}`;
}

async function applyLiveStreamOptions(): Promise<void> {
  valCommitLag.textContent = rangeCommitLag.value;
  valStabilitySpan.textContent = rangeStabilitySpan.value;
  valHopMs.textContent = rangeHopMs.value;
  valMaxWindow.textContent = rangeMaxWindow.value;
  valEndpoint.textContent = rangeEndpoint.value;
  if (client && streamingActive) {
    await client.updateStreamOptions(readStreamOptions());
  }
}

streamPresetSelect.addEventListener('change', () => {
  syncSlidersFromPreset(streamPresetSelect.value as LatencyPreset);
  void applyLiveStreamOptions();
});
for (const el of [streamDecodeSelect, rangeCommitLag, rangeStabilitySpan, rangeHopMs, rangeMaxWindow, rangeEndpoint]) {
  el.addEventListener('input', () => { void applyLiveStreamOptions(); });
}

btnLoad.addEventListener('click', async () => {
  btnLoad.disabled = true;
  setControlsReady(false);
  engineStatus.textContent = 'Initializing worker...';
  try {
    if (client) {
      await client.dispose();
      client = null;
    }
    const threads = threadSelect.value === 'auto' ? undefined : Number(threadSelect.value);
    const worker = new WhistleWorker();
    client = await WhistleWorkerClient.create(worker, {
      modelUrl: modelUrlInput.value.trim(),
      wasmMtUrl,
      wasmStUrl,
      threads,
      onProgress: ({ phase, loaded, total }) => {
        if (phase === 'init') {
          engineStatus.textContent = 'Unpacking Hadamard U7 weights & starting WASM threads...';
        } else {
          const pct = total > 0 ? ` (${Math.round((loaded / total) * 100)}%)` : '';
          engineStatus.textContent = `Fetching ${phase}: ${(loaded / 1048576).toFixed(2)} MB${pct}`;
        }
      },
    });
    engineStatus.textContent =
      `Ready! format=${client.modelFormat} (${(client.modelByteLength / 1e6).toFixed(2)} MB, vocab=${client.vocabSize}, ` +
      `${client.decLayers}L+${client.engramCount}Eg) | threads=${client.threads} ` +
      `(${client.sharedMemory ? 'MT SharedArrayBuffer' : 'ST fallback'}) ` +
      `| WASM=${(client.wasmByteLength / 1024).toFixed(1)} KB ` +
      `| RAM=${(client.totalMemBytes / 1048576).toFixed(1)} MB | load=${client.loadMs.toFixed(0)} ms`;
    setControlsReady(true);
  } catch (err) {
    engineStatus.textContent = `Load error: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    btnLoad.disabled = false;
  }
});

// --- 1. Live Microphone Streaming ---
btnStreamStart.addEventListener('click', async () => {
  if (!client || streamingActive) return;
  streamingActive = true;
  setControlsReady(true);
  streamCommittedEl.textContent = '';
  streamPendingEl.textContent = '';
  streamStatsEl.textContent = 'Starting microphone capture...';

  try {
    await client.startStream({
      ...readStreamOptions(),
      onUpdate: renderStreamUpdate,
    });
    micCapture = new MicrophoneCapture();
    const { nativeSampleRate } = await micCapture.start({
      onLevel: (rms) => { streamLevel.value = Math.min(0.25, rms); },
      onChunk: (pcm16k) => {
        if (!client || !streamingActive) return;
        pushQueue = pushQueue.then(() => client?.pushStreamAudio(pcm16k)).catch((err) => {
          streamStatsEl.textContent = `Stream error: ${err instanceof Error ? err.message : String(err)}`;
        });
      },
    });
    streamStatsEl.textContent = `Streaming live (mic=${nativeSampleRate} Hz -> 16000 Hz)...`;
  } catch (err) {
    streamingActive = false;
    streamStatsEl.textContent = `Mic start error: ${err instanceof Error ? err.message : String(err)}`;
    setControlsReady(true);
  }
});

btnStreamStop.addEventListener('click', async () => {
  if (!client || !streamingActive) return;
  simAbort = true;
  streamingActive = false;
  streamLevel.value = 0;
  try {
    if (micCapture) {
      await micCapture.stop();
      micCapture = null;
    }
    await pushQueue;
    const finalUpdate = await client.finalizeStream();
    renderStreamUpdate(finalUpdate);
  } catch (err) {
    streamStatsEl.textContent = `Finalize error: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    setControlsReady(true);
  }
});

btnStreamSim.addEventListener('click', async () => {
  if (!client || streamingActive) return;
  streamingActive = true;
  simAbort = false;
  setControlsReady(true);
  streamCommittedEl.textContent = '';
  streamPendingEl.textContent = '';
  streamStatsEl.textContent = 'Loading sample WAV for live stream simulation...';

  try {
    const res = await fetch(sampleWavUrl);
    if (!res.ok) throw new Error(`Sample WAV unavailable (HTTP ${res.status})`);
    const { pcm, durationSec } = await decodeAudioFile(await res.arrayBuffer());
    const opts = readStreamOptions();
    await client.startStream({ ...opts, onUpdate: renderStreamUpdate });

    const hopMs = opts.hopMs ?? 250;
    const hopSamples = Math.round((WHISTLE_SAMPLE_RATE * hopMs) / 1000);
    streamStatsEl.textContent = `Simulating real-time stream (${durationSec.toFixed(2)}s @ ${hopMs}ms hops)...`;

    for (let off = 0; off < pcm.length && !simAbort; off += hopSamples) {
      const tStart = performance.now();
      const chunk = pcm.subarray(off, Math.min(pcm.length, off + hopSamples));
      await client.pushStreamAudio(chunk);
      const elapsed = performance.now() - tStart;
      if (elapsed < hopMs && !simAbort) {
        await new Promise((r) => setTimeout(r, Math.max(0, hopMs - elapsed)));
      }
    }
    const finalUpdate = await client.finalizeStream();
    renderStreamUpdate(finalUpdate);
  } catch (err) {
    streamStatsEl.textContent = `Sim error: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    streamingActive = false;
    setControlsReady(true);
  }
});

btnStreamClear.addEventListener('click', () => {
  streamCommittedEl.textContent = '';
  streamPendingEl.textContent = '';
  streamStatsEl.textContent = 'Idle.';
});

// --- 2. Whole-Audio Mode (Record -> Transcribe & File Upload) ---
async function runWholeTranscribe(pcm: Float32Array, label: string): Promise<void> {
  if (!client) return;
  wholeTranscriptEl.textContent = '';
  wholeWordsEl.textContent = '';
  wholeStatsEl.textContent = `Transcribing ${label} (${(pcm.length / WHISTLE_SAMPLE_RATE).toFixed(2)}s)...`;

  // Set playback audio element
  if (playbackUrl) URL.revokeObjectURL(playbackUrl);
  const wav = encodeWav(pcm, WHISTLE_SAMPLE_RATE);
  playbackUrl = URL.createObjectURL(new Blob([wav as unknown as BlobPart], { type: 'audio/wav' }));
  wholePlayback.src = playbackUrl;

  const mode = wholeDecodeSelect.value as DecodeMode;
  const timestamps = wholeTimestampsCb.checked;
  const result = await client.transcribe(pcm, {
    mode,
    timestamps,
    onToken: (ev) => {
      wholeTranscriptEl.textContent = ev.text;
    },
  });

  wholeTranscriptEl.textContent = result.text;
  wholeStatsEl.textContent =
    `mode=${result.mode} | audio=${result.audioDurationSec.toFixed(2)}s | TTFT=${result.ttftMs.toFixed(1)}ms ` +
    `| encode=${result.encode.totalMs.toFixed(1)}ms (mel=${result.encode.melMs.toFixed(1)} stem=${result.encode.stemMs.toFixed(1)} enc=${result.encode.encoderMs.toFixed(1)}) ` +
    `| decode=${result.decodeMs.toFixed(1)}ms | TOTAL=${result.totalMs.toFixed(1)}ms ` +
    `| ${result.realtimeFactor.toFixed(1)}x RT | ${result.tokensPerSec.toFixed(0)} tok/s`;

  if (result.words) {
    wholeWordsEl.textContent = result.words
      .map((w) => `[${w.startSec.toFixed(2)}s -> ${w.endSec.toFixed(2)}s] ${w.text}`)
      .join('\n');
  }
}

btnRecStart.addEventListener('click', async () => {
  if (!client || recorder?.isRecording) return;
  recorder = new AudioRecorder();
  btnRecStart.disabled = true;
  btnRecStop.disabled = false;
  recStatusEl.textContent = 'Recording (0.0s)...';
  try {
    await recorder.start({
      onLevel: (rms) => { recLevel.value = Math.min(0.25, rms); },
      onProgress: (sec) => { recStatusEl.textContent = `Recording (${sec.toFixed(1)}s)...`; },
    });
  } catch (err) {
    recStatusEl.textContent = `Mic error: ${err instanceof Error ? err.message : String(err)}`;
    btnRecStart.disabled = false;
    btnRecStop.disabled = true;
  }
});

btnRecStop.addEventListener('click', async () => {
  if (!recorder?.isRecording) return;
  btnRecStop.disabled = true;
  recLevel.value = 0;
  try {
    const rec = await recorder.stop();
    recStatusEl.textContent = `Recorded ${rec.durationSec.toFixed(2)}s — transcribing...`;
    await runWholeTranscribe(rec.pcm, 'recorded clip');
    recStatusEl.textContent = `Done (${rec.durationSec.toFixed(2)}s)`;
  } catch (err) {
    recStatusEl.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    btnRecStart.disabled = !client;
  }
});

btnWholeSample.addEventListener('click', async () => {
  if (!client) return;
  try {
    const res = await fetch(sampleWavUrl);
    if (!res.ok) throw new Error(`Sample WAV unavailable (HTTP ${res.status})`);
    const { pcm } = await decodeAudioFile(await res.arrayBuffer());
    await runWholeTranscribe(pcm, 'sample.wav');
  } catch (err) {
    wholeStatsEl.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
});

inputAudioFile.addEventListener('change', async () => {
  const file = inputAudioFile.files?.[0];
  if (!file || !client) return;
  try {
    const { pcm } = await decodeAudioFile(file);
    await runWholeTranscribe(pcm, file.name);
  } catch (err) {
    wholeStatsEl.textContent = `Decode/Transcribe error: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    inputAudioFile.value = '';
  }
});

// Initialize default slider values on load
syncSlidersFromPreset('balanced');
