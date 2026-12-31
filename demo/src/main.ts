import { AudioRecorder, MicrophoneCapture, SAMPLE_RATE, computeRms, decodeAudioFile, encodeWav } from 'warp-stt/audio';
import type {
  LatencyPreset,
  RecognitionSession,
  SessionOptions,
  TranscriptionMode,
  TranscriptUpdate,
  WordTiming,
} from 'warp-stt/engine';
import { WorkerClient } from 'warp-stt/worker';
import SttWorker from 'warp-stt/worker-host?worker';
import sampleWavUrl from './assets/sample.wav?url';

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

const enginePill = $<HTMLSpanElement>('engine-pill');
const langSelect = $<HTMLSelectElement>('language');
const btnTheme = $<HTMLButtonElement>('btn-theme');
const modeRadios = Array.from(document.querySelectorAll<HTMLInputElement>('input[name="mode"]'));
const modeDesc = $<HTMLParagraphElement>('mode-desc');
const tradeoffRow = $<HTMLDivElement>('tradeoff-row');
const qualitySlider = $<HTMLInputElement>('quality-slider');
const tradeoffLabel = $<HTMLOutputElement>('tradeoff-label');

const btnMic = $<HTMLButtonElement>('btn-mic');
const btnSample = $<HTMLButtonElement>('btn-sample');
const fileInput = $<HTMLInputElement>('file-input');
const btnClear = $<HTMLButtonElement>('btn-clear');
const meterWrap = $<HTMLDivElement>('meter-wrap');
const micBar = $<HTMLDivElement>('mic-bar');
const outCommitted = $<HTMLSpanElement>('out-committed');
const outPending = $<HTMLSpanElement>('out-pending');
const playback = $<HTMLAudioElement>('playback');
const outWords = $<HTMLPreElement>('out-words');

const cardPrimary = $<HTMLDivElement>('card-primary');
const labelPrimary = $<HTMLSpanElement>('label-primary');
const mPrimary = $<HTMLOutputElement>('m-primary');
const mFinal = $<HTMLOutputElement>('m-final');
const mTtft = $<HTMLOutputElement>('m-ttft');
const mSpeed = $<HTMLOutputElement>('m-speed');

const PRESET_STOPS: readonly LatencyPreset[] = ['speed', 'balanced', 'quality'];
const PRESET_LABELS: Record<LatencyPreset, string> = {
  speed: 'Speed',
  balanced: 'Balanced',
  quality: 'Quality',
};
const MODE_DESC: Record<TranscriptionMode, string> = {
  'full-duplex': 'Stream audio chunks in and stream finalized + tentative text out live.',
  'half-duplex': 'Stream audio chunks in (front-loads work silently), hold text until stop, then finalize with zero quality loss.',
  batch: 'Send complete audio in, process once, and get full text out.',
};
const TOOLTIP_AVG_LATENCY =
  'Average delay from each word\'s speech end timestamp until it is finalized on screen, including compute.';
const TOOLTIP_COMMIT_START =
  'Wall-clock time from committing audio until transcription output begins.';

// High-contrast theme toggle backed by modern CSS `color-scheme`
const systemDark = () => window.matchMedia('(prefers-color-scheme: dark)').matches;
let theme: 'light' | 'dark' = systemDark() ? 'dark' : 'light';
const applyTheme = (next: 'light' | 'dark') => {
  theme = next;
  document.documentElement.dataset.theme = next;
  btnTheme.textContent = next === 'dark' ? 'Light' : 'Dark';
};
applyTheme(theme);
btnTheme.addEventListener('click', () => applyTheme(theme === 'dark' ? 'light' : 'dark'));

let client: WorkerClient | null = null;
let readyPillText = 'Loading…';
let mic: MicrophoneCapture | null = null;
let recorder: AudioRecorder | null = null;
let session: RecognitionSession | null = null;
let active = false;
let simAbort = false;
let pushQueue: Promise<unknown> = Promise.resolve();
let playbackUrl: string | null = null;
let commitAtMs = 0;

const getMode = (): TranscriptionMode =>
  (modeRadios.find((r) => r.checked)?.value as TranscriptionMode) ?? 'full-duplex';
const getPreset = (): LatencyPreset => PRESET_STOPS[Number(qualitySlider.value)] ?? 'balanced';

function setMetrics(primary: string, finalVal: string, ttft: string, speed: string): void {
  mPrimary.textContent = primary;
  mFinal.textContent = finalVal;
  mTtft.textContent = ttft;
  mSpeed.textContent = speed;
}

function clearOutput(): void {
  outCommitted.textContent = '';
  outPending.textContent = '';
  outWords.textContent = '';
  playback.hidden = true;
  setMetrics('—', '—', '—', '—');
}

function renderWords(words?: WordTiming[]): void {
  outWords.textContent = words?.length
    ? words.map((w) => `[${w.startSec.toFixed(2)}s -> ${w.endSec.toFixed(2)}s] ${w.text}`).join('\n')
    : '';
}

function setProcessingMeter(visible: boolean, rms = 0): void {
  meterWrap.hidden = !visible;
  micBar.style.width = visible ? `${Math.min(100, rms * 450)}%` : '0%';
}

function syncUi(): void {
  const mode = getMode();
  const ready = Boolean(client);
  const isFull = mode === 'full-duplex';

  modeDesc.textContent = MODE_DESC[mode];
  tradeoffRow.hidden = !isFull;
  tradeoffLabel.textContent = PRESET_LABELS[getPreset()];
  labelPrimary.textContent = isFull ? 'Avg Latency' : 'Commit → Start';
  cardPrimary.dataset.tooltip = isFull ? TOOLTIP_AVG_LATENCY : TOOLTIP_COMMIT_START;

  btnMic.disabled = !ready;
  btnMic.textContent = active ? (mode === 'batch' ? 'Stop & Transcribe' : 'Stop & Finalize') : 'Start Mic';
  btnSample.disabled = !ready || active;
  fileInput.disabled = !ready || active;
  for (const r of modeRadios) r.disabled = active;
  if (!active) setProcessingMeter(false);
}

function sessionOptions(mode: 'full-duplex' | 'half-duplex'): SessionOptions {
  return mode === 'half-duplex'
    ? { mode, language: langSelect.value }
    : { mode, preset: getPreset(), language: langSelect.value };
}

function renderStreamUpdate(u: TranscriptUpdate): void {
  const now = performance.now();
  outCommitted.textContent = u.committed;
  outPending.textContent = u.pending ? (u.committed ? ` ${u.pending}` : u.pending) : '';
  if (u.words.length > 0) renderWords(u.words);

  const s = u.stats;
  if (u.mode === 'full-duplex') {
    const avgLatStr = s.avgWordLatencyMs > 0 ? `${s.avgWordLatencyMs.toFixed(0)} ms` : '…';
    const commitToFinal = u.isFinal ? `${Math.max(0, now - commitAtMs).toFixed(1)} ms` : 'live';
    setMetrics(
      avgLatStr,
      commitToFinal,
      `${s.lastTtftMs.toFixed(1)} ms`,
      `${s.tokensPerSec} tok/s`,
    );
  } else if (u.isFinal) {
    const commitToFinal = Math.max(0, now - commitAtMs);
    const commitToStart = Math.max(0, Math.min(commitToFinal, commitToFinal - s.finalizeMs + s.lastTtftMs));
    setMetrics(
      `${commitToStart.toFixed(1)} ms`,
      `${commitToFinal.toFixed(1)} ms`,
      `${s.lastTtftMs.toFixed(1)} ms`,
      `${s.tokensPerSec} tok/s`,
    );
  }
}

for (const r of modeRadios) {
  r.addEventListener('change', () => {
    clearOutput();
    syncUi();
  });
}
qualitySlider.addEventListener('input', () => {
  tradeoffLabel.textContent = PRESET_LABELS[getPreset()];
  if (session && active && session.mode === 'full-duplex') {
    void session.updateOptions({ preset: getPreset() });
  }
});
langSelect.addEventListener('change', () => {
  if (session && active) void session.updateOptions({ language: langSelect.value });
});
btnClear.addEventListener('click', () => {
  clearOutput();
  if (client) enginePill.textContent = readyPillText;
});

// Auto-initialize engine on startup with baked-in model & WASM (zero path config)
async function initEngine(): Promise<void> {
  syncUi();
  try {
    client = await WorkerClient.create({
      createWorker: () => new SttWorker(),
      onProgress: ({ phase, loaded, total }) => {
        if (phase === 'init') {
          enginePill.textContent = 'Unpacking weights…';
        } else {
          const pct = total > 0 ? ` ${Math.round((loaded / total) * 100)}%` : '';
          enginePill.textContent = `Loading ${phase}${pct}`;
        }
      },
    });
    readyPillText = `${client.threads}T · ${(client.wasmByteLength / 1024).toFixed(0)} KB WASM`;
    enginePill.textContent = readyPillText;
  } catch (err) {
    enginePill.textContent = err instanceof Error ? `Init failed: ${err.message}` : 'Init failed';
  } finally {
    syncUi();
  }
}

async function runBuffer(pcm: Float32Array): Promise<void> {
  if (!client || active) return;
  const mode = getMode();
  active = true;
  simAbort = false;
  clearOutput();
  syncUi();
  setProcessingMeter(true, computeRms(pcm));

  if (playbackUrl) URL.revokeObjectURL(playbackUrl);
  playbackUrl = URL.createObjectURL(new Blob([encodeWav(pcm) as unknown as BlobPart], { type: 'audio/wav' }));
  playback.src = playbackUrl;
  playback.hidden = false;

  try {
    if (mode === 'batch') {
      commitAtMs = performance.now();
      let firstTokAt = 0;
      const res = await client.transcribe(pcm, {
        language: langSelect.value,
        timestamps: true,
        onToken: (ev) => {
          if (firstTokAt === 0) firstTokAt = performance.now();
          outCommitted.textContent = ev.text;
        },
      });
      const endAt = performance.now();
      outCommitted.textContent = res.text;
      renderWords(res.words);
      const c2Start = firstTokAt > 0 ? firstTokAt - commitAtMs : res.ttftMs;
      setMetrics(
        `${c2Start.toFixed(1)} ms`,
        `${(endAt - commitAtMs).toFixed(1)} ms`,
        `${res.ttftMs.toFixed(1)} ms`,
        `${res.tokensPerSec.toFixed(0)} tok/s · ${res.xRealtime.toFixed(0)}× RT`,
      );
      return;
    }

    // Half-Duplex or Full-Duplex simulated real-time stream
    const hopMs = 250;
    const hopSamples = Math.round((SAMPLE_RATE * hopMs) / 1000);
    commitAtMs = performance.now();

    session = client.createSession({ ...sessionOptions(mode), onUpdate: renderStreamUpdate });
    for (let off = 0; off < pcm.length && !simAbort; off += hopSamples) {
      const chunk = pcm.subarray(off, Math.min(pcm.length, off + hopSamples));
      setProcessingMeter(true, computeRms(chunk));
      const t0 = performance.now();
      await session.push(chunk);
      const dt = performance.now() - t0;
      if (dt < hopMs && !simAbort) await new Promise((r) => setTimeout(r, hopMs - dt));
    }
    commitAtMs = performance.now();
    renderStreamUpdate(await session.finalize());
  } catch (err) {
    enginePill.textContent = err instanceof Error ? `Error: ${err.message}` : String(err);
  } finally {
    session = null;
    active = false;
    setProcessingMeter(false);
    syncUi();
  }
}

btnMic.addEventListener('click', async () => {
  if (!client) return;

  // Stop & commit / finalize
  if (active) {
    simAbort = true;
    setProcessingMeter(false);
    if (recorder?.isRecording) {
      const rec = await recorder.stop();
      recorder = null;
      active = false;
      syncUi();
      await runBuffer(rec.pcm);
      return;
    }
    active = false;
    commitAtMs = performance.now();
    try {
      if (mic) { await mic.stop(); mic = null; }
      await pushQueue;
      if (session) {
        renderStreamUpdate(await session.finalize());
        session = null;
      }
    } catch (err) {
      enginePill.textContent = err instanceof Error ? `Error: ${err.message}` : String(err);
    } finally {
      syncUi();
    }
    return;
  }

  // Start mic capture
  const mode = getMode();
  active = true;
  clearOutput();
  syncUi();
  setProcessingMeter(true, 0);
  try {
    if (mode === 'batch') {
      recorder = new AudioRecorder();
      await recorder.start({
        onLevel: (rms) => setProcessingMeter(true, rms),
      });
      return;
    }

    commitAtMs = performance.now();
    session = client.createSession({ ...sessionOptions(mode), onUpdate: renderStreamUpdate });
    mic = new MicrophoneCapture();
    await mic.start({
      onLevel: (rms) => setProcessingMeter(true, rms),
      onChunk: (pcm16k) => {
        const s = session;
        if (!s || !active) return;
        pushQueue = pushQueue.then(() => s.push(pcm16k)).catch((err) => {
          enginePill.textContent = err instanceof Error ? `Stream error: ${err.message}` : String(err);
        });
      },
    });
  } catch (err) {
    active = false;
    session = null;
    setProcessingMeter(false);
    enginePill.textContent = err instanceof Error ? `Mic error: ${err.message}` : String(err);
    syncUi();
  }
});

btnSample.addEventListener('click', async () => {
  const res = await fetch(sampleWavUrl);
  if (res.ok) await runBuffer((await decodeAudioFile(await res.arrayBuffer())).pcm);
});

fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0];
  fileInput.value = '';
  if (file) await runBuffer((await decodeAudioFile(file)).pcm);
});

void initEngine();
