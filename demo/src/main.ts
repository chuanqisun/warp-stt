import { AudioRecorder, MicrophoneCapture, SAMPLE_RATE, decodeAudioFile, encodeWav } from 'warp-stt/audio';
import {
  LATENCY_PRESETS,
  detectCapabilities,
  type LatencyPreset,
  type RecognitionSession,
  type SessionOptions,
  type TranscriptionMode,
  type TranscriptUpdate,
  type WordTiming,
} from 'warp-stt/engine';
import { WorkerClient } from 'warp-stt/worker';
import SttWorker from 'warp-stt/worker-host?worker';
import wasmMtUrl from 'warp-stt/wasm/warp_stt_mt.wasm?url';
import wasmStUrl from 'warp-stt/wasm/warp_stt_st.wasm?url';
import modelUrl from '../../baseline/whistle.cact?url';
import sampleWavUrl from '../../data/librispeech/clean_00.wav?url';

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
const modelUrlInput = $<HTMLInputElement>('model-url');
const langSelect = $<HTMLSelectElement>('language');
const threadSelect = $<HTMLSelectElement>('threads');
const btnLoad = $<HTMLButtonElement>('btn-load');
const statusEl = $<HTMLOutputElement>('status');
const modeRadios = Array.from(document.querySelectorAll<HTMLInputElement>('input[name="mode"]'));
const fdOptsDiv = $<HTMLDivElement>('full-duplex-opts');
const presetSelect = $<HTMLSelectElement>('preset');
const sliders = [
  ['opt-lag', 'val-lag'],
  ['opt-span', 'val-span'],
  ['opt-hop', 'val-hop'],
  ['opt-win', 'val-win'],
].map(([i, v]) => [$<HTMLInputElement>(i), $<HTMLOutputElement>(v)] as const);
const [optLag, optSpan, optHop, optWin] = sliders.map(([i]) => i);
const btnMicStart = $<HTMLButtonElement>('btn-mic-start');
const btnMicStop = $<HTMLButtonElement>('btn-mic-stop');
const btnSample = $<HTMLButtonElement>('btn-sample');
const fileInput = $<HTMLInputElement>('file-input');
const micLevel = $<HTMLMeterElement>('mic-level');
const runState = $<HTMLOutputElement>('run-state');
const playback = $<HTMLAudioElement>('playback');
const outCommitted = $<HTMLSpanElement>('out-committed');
const outPending = $<HTMLElement>('out-pending');
const outStats = $<HTMLPreElement>('out-stats');
const outWords = $<HTMLPreElement>('out-words');

modelUrlInput.value = modelUrl;
const caps = detectCapabilities();
$<HTMLOutputElement>('caps').textContent =
  `SIMD=${caps.simd} | RelaxedSIMD=${caps.relaxedSimd} | SAB=${caps.sharedArrayBuffer} | COI=${caps.crossOriginIsolated} | AudioWorklet=${caps.audioWorklet} | recThreads=${caps.recommendedThreads}`;

let client: WorkerClient | null = null;
let mic: MicrophoneCapture | null = null;
let recorder: AudioRecorder | null = null;
let session: RecognitionSession | null = null;
let active = false;
let simAbort = false;
let pushQueue: Promise<unknown> = Promise.resolve();
let playbackUrl: string | null = null;

const getMode = (): TranscriptionMode =>
  (modeRadios.find((r) => r.checked)?.value as TranscriptionMode) ?? 'full-duplex';

const syncUi = () => {
  const ready = Boolean(client);
  fdOptsDiv.hidden = getMode() !== 'full-duplex';
  btnMicStart.disabled = !ready || active;
  btnMicStop.disabled = !ready || !active;
  btnSample.disabled = !ready || active;
  fileInput.disabled = !ready || active;
};

const readSessionOptions = (mode: 'full-duplex' | 'half-duplex'): SessionOptions =>
  mode === 'half-duplex'
    ? { mode, language: langSelect.value }
    : {
        mode,
        preset: presetSelect.value as LatencyPreset,
        language: langSelect.value,
        commitLagMs: Number(optLag.value),
        stabilitySpanMs: Number(optSpan.value),
        hopMs: Number(optHop.value),
        maxWindowMs: Number(optWin.value) * 1000,
      };

const syncSliderOutputs = () => {
  for (const [inp, out] of sliders) out.textContent = inp.value;
};

const syncPreset = (preset: LatencyPreset) => {
  const p = LATENCY_PRESETS[preset];
  optLag.value = String(p.commitLagMs);
  optSpan.value = String(p.stabilitySpanMs);
  optHop.value = String(p.hopMs);
  optWin.value = String(Math.round(p.maxWindowMs / 1000));
  syncSliderOutputs();
};

const renderWords = (words?: WordTiming[]) => {
  outWords.textContent = words
    ? words.map((w) => `[${w.startSec.toFixed(2)}s -> ${w.endSec.toFixed(2)}s] ${w.text}`).join('\n')
    : '';
};

const renderUpdate = (u: TranscriptUpdate) => {
  outCommitted.textContent = u.committed;
  outPending.textContent = u.pending ? ` ${u.pending}` : '';
  const s = u.stats;
  outStats.textContent =
    `mode=${u.mode} | final=${u.isFinal} | passes=${s.passes} (frontloaded=${s.frontloadedPasses}/${s.frontloadedMs}ms) ` +
    `| finalize=${s.finalizeMs}ms | mean=${s.meanPassMs}ms max=${s.maxPassMs}ms ` +
    `| win=${s.activeWindowSec}s/${s.totalAudioSec}s | trims=${s.trimCount} | CPU=${s.cpuPercent}% | misses=${s.realtimeMisses}`;
  if (u.words.length > 0) renderWords(u.words);
};

const clearOutput = () => {
  outCommitted.textContent = '';
  outPending.textContent = '';
  outWords.textContent = '';
  outStats.textContent = 'Idle.';
};

const pushLiveOptions = () => {
  syncSliderOutputs();
  if (session && active && session.mode === 'full-duplex') void session.updateOptions(readSessionOptions('full-duplex'));
};

for (const r of modeRadios) r.addEventListener('change', syncUi);
presetSelect.addEventListener('change', () => { syncPreset(presetSelect.value as LatencyPreset); pushLiveOptions(); });
for (const el of [langSelect, optLag, optSpan, optHop, optWin]) el.addEventListener('input', pushLiveOptions);

btnLoad.addEventListener('click', async () => {
  btnLoad.disabled = true;
  statusEl.textContent = 'Initializing worker...';
  try {
    if (client) { await client.dispose(); client = null; }
    client = await WorkerClient.create({
      createWorker: () => new SttWorker(),
      modelUrl: modelUrlInput.value.trim(),
      wasmMtUrl,
      wasmStUrl,
      threads: threadSelect.value === 'auto' ? undefined : Number(threadSelect.value),
      onProgress: ({ phase, loaded, total }) => {
        statusEl.textContent = phase === 'init'
          ? 'Unpacking weights & starting WASM threads...'
          : `Fetching ${phase}: ${(loaded / 1048576).toFixed(2)} MB${total > 0 ? ` (${Math.round((loaded / total) * 100)}%)` : ''}`;
      },
    });
    const m = client.modelInfo;
    statusEl.textContent =
      `Ready | threads=${client.threads} (${client.sharedMemory ? 'MT SAB' : 'ST'}) | WASM=${(client.wasmByteLength / 1024).toFixed(1)} KB ` +
      `| model=${(m.modelByteLength / 1e6).toFixed(2)} MB | RAM=${(m.totalMemBytes / 1048576).toFixed(1)} MB | init=${client.initMs.toFixed(0)} ms`;
  } catch (err) {
    statusEl.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    btnLoad.disabled = false;
    syncUi();
  }
});

async function runBuffer(pcm: Float32Array, label: string): Promise<void> {
  if (!client || active) return;
  const mode = getMode();
  active = true;
  simAbort = false;
  clearOutput();
  syncUi();
  if (playbackUrl) URL.revokeObjectURL(playbackUrl);
  playbackUrl = URL.createObjectURL(new Blob([encodeWav(pcm) as unknown as BlobPart], { type: 'audio/wav' }));
  playback.src = playbackUrl;

  try {
    if (mode === 'batch') {
      runState.textContent = `Batch: ${label} (${(pcm.length / SAMPLE_RATE).toFixed(2)}s)...`;
      const res = await client.transcribe(pcm, {
        language: langSelect.value,
        timestamps: true,
        onToken: (ev) => { outCommitted.textContent = ev.text; },
      });
      outCommitted.textContent = res.text;
      outStats.textContent =
        `mode=batch | lang=${langSelect.value} | audio=${res.audioSec.toFixed(2)}s | TTFT=${res.ttftMs.toFixed(1)}ms ` +
        `| enc=${res.encode.totalMs.toFixed(1)}ms dec=${res.decodeMs.toFixed(1)}ms TOTAL=${res.totalMs.toFixed(1)}ms ` +
        `| ${res.xRealtime.toFixed(1)}x RT | ${res.tokensPerSec.toFixed(0)} tok/s`;
      renderWords(res.words);
    } else {
      const hopMs = mode === 'full-duplex' ? Number(optHop.value) : 250;
      const hopSamples = Math.round((SAMPLE_RATE * hopMs) / 1000);
      runState.textContent = `${mode}: streaming ${label}...`;
      session = client.createSession({ ...readSessionOptions(mode), onUpdate: renderUpdate });
      for (let off = 0; off < pcm.length && !simAbort; off += hopSamples) {
        const t0 = performance.now();
        await session.push(pcm.subarray(off, Math.min(pcm.length, off + hopSamples)));
        const dt = performance.now() - t0;
        if (dt < hopMs && !simAbort) await new Promise((r) => setTimeout(r, hopMs - dt));
      }
      renderUpdate(await session.finalize());
    }
    runState.textContent = 'Done';
  } catch (err) {
    outStats.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
    runState.textContent = 'Error';
  } finally {
    session = null;
    active = false;
    syncUi();
  }
}

btnMicStart.addEventListener('click', async () => {
  if (!client || active) return;
  const mode = getMode();
  active = true;
  clearOutput();
  syncUi();
  try {
    if (mode === 'batch') {
      recorder = new AudioRecorder();
      await recorder.start({
        onLevel: (r) => { micLevel.value = Math.min(0.25, r); },
        onProgress: (sec) => { runState.textContent = `Recording (${sec.toFixed(1)}s)...`; },
      });
    } else {
      session = client.createSession({ ...readSessionOptions(mode), onUpdate: renderUpdate });
      mic = new MicrophoneCapture();
      const { nativeSampleRate } = await mic.start({
        onLevel: (r) => { micLevel.value = Math.min(0.25, r); },
        onChunk: (pcm16k) => {
          const s = session;
          if (!s || !active) return;
          pushQueue = pushQueue.then(() => s.push(pcm16k)).catch((err) => {
            outStats.textContent = `Stream error: ${err instanceof Error ? err.message : String(err)}`;
          });
        },
      });
      runState.textContent = `${mode} mic (${nativeSampleRate}Hz -> 16kHz)...`;
    }
  } catch (err) {
    active = false;
    session = null;
    runState.textContent = `Mic error: ${err instanceof Error ? err.message : String(err)}`;
    syncUi();
  }
});

btnMicStop.addEventListener('click', async () => {
  if (!client || !active) return;
  simAbort = true;
  micLevel.value = 0;
  if (recorder?.isRecording) {
    const rec = await recorder.stop();
    recorder = null;
    active = false;
    syncUi();
    await runBuffer(rec.pcm, 'recorded clip');
    return;
  }
  active = false;
  try {
    if (mic) { await mic.stop(); mic = null; }
    await pushQueue;
    if (session) { renderUpdate(await session.finalize()); session = null; }
    runState.textContent = 'Done';
  } catch (err) {
    outStats.textContent = `Finalize error: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    syncUi();
  }
});

btnSample.addEventListener('click', async () => {
  const res = await fetch(sampleWavUrl);
  if (res.ok) await runBuffer((await decodeAudioFile(await res.arrayBuffer())).pcm, 'sample.wav');
});

fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0];
  fileInput.value = '';
  if (file) await runBuffer((await decodeAudioFile(file)).pcm, file.name);
});

$<HTMLButtonElement>('btn-clear').addEventListener('click', clearOutput);

syncPreset('balanced');
syncUi();
