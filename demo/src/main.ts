import { AudioRecorder, MicrophoneCapture, SAMPLE_RATE, decodeAudioFile, encodeWav } from 'warp-stt/audio';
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
const micBar = $<HTMLDivElement>('mic-bar');
const runState = $<HTMLOutputElement>('run-state');
const legendEl = $<HTMLSpanElement>('legend');
const outCommitted = $<HTMLSpanElement>('out-committed');
const outPending = $<HTMLSpanElement>('out-pending');
const playback = $<HTMLAudioElement>('playback');
const outWords = $<HTMLPreElement>('out-words');

const mStart = $<HTMLOutputElement>('m-start');
const mEnd = $<HTMLOutputElement>('m-end');
const mTtft = $<HTMLOutputElement>('m-ttft');
const mSpeed = $<HTMLOutputElement>('m-speed');
const mDetail = $<HTMLOutputElement>('m-detail');

const PRESET_STOPS: readonly LatencyPreset[] = ['speed', 'balanced', 'quality'];
const PRESET_LABELS: Record<LatencyPreset, string> = {
  speed: 'Speed (~590 ms lag)',
  balanced: 'Balanced (~948 ms lag)',
  quality: 'Quality (~1,214 ms lag)',
};
const MODE_DESC: Record<TranscriptionMode, string> = {
  'full-duplex': 'Stream audio chunks in and stream finalized + tentative text out live.',
  'half-duplex': 'Stream audio chunks in (front-loads work silently), hold text until stop, then finalize with zero quality loss.',
  batch: 'Send complete audio in, process once, and get full text out.',
};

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
let mic: MicrophoneCapture | null = null;
let recorder: AudioRecorder | null = null;
let session: RecognitionSession | null = null;
let active = false;
let simAbort = false;
let pushQueue: Promise<unknown> = Promise.resolve();
let playbackUrl: string | null = null;

// Commit timing instrumentation (user commit -> transcription start & end)
let streamStartAtMs = 0;
let commitAtMs = 0;
let firstOutputAtMs = 0;

const getMode = (): TranscriptionMode =>
  (modeRadios.find((r) => r.checked)?.value as TranscriptionMode) ?? 'full-duplex';
const getPreset = (): LatencyPreset => PRESET_STOPS[Number(qualitySlider.value)] ?? 'balanced';

function setMetrics(start: string, end: string, ttft: string, speed: string, detail: string): void {
  mStart.textContent = start;
  mEnd.textContent = end;
  mTtft.textContent = ttft;
  mSpeed.textContent = speed;
  mDetail.textContent = detail;
}

function clearOutput(): void {
  outCommitted.textContent = '';
  outPending.textContent = '';
  outWords.textContent = '';
  playback.hidden = true;
  setMetrics('—', '—', '—', '—', '—');
}

function renderWords(words?: WordTiming[]): void {
  outWords.textContent = words?.length
    ? words.map((w) => `[${w.startSec.toFixed(2)}s -> ${w.endSec.toFixed(2)}s] ${w.text}`).join('\n')
    : '';
}

function syncUi(): void {
  const mode = getMode();
  const ready = Boolean(client);
  modeDesc.textContent = MODE_DESC[mode];
  tradeoffRow.hidden = mode !== 'full-duplex';
  legendEl.hidden = mode !== 'full-duplex';
  tradeoffLabel.textContent = PRESET_LABELS[getPreset()];

  btnMic.disabled = !ready;
  btnMic.textContent = active ? (mode === 'batch' ? 'Stop & Transcribe' : 'Stop & Finalize') : 'Start Mic';
  btnSample.disabled = !ready || active;
  fileInput.disabled = !ready || active;
  for (const r of modeRadios) r.disabled = active;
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
    if (firstOutputAtMs === 0 && u.text.length > 0) firstOutputAtMs = now;
    const commitToEnd = u.isFinal ? Math.max(0, now - commitAtMs) : 0;
    const startStr = firstOutputAtMs > 0
      ? (u.isFinal && firstOutputAtMs >= commitAtMs
        ? `${Math.max(0, Math.min(commitToEnd, commitToEnd - s.finalizeMs + s.lastTtftMs)).toFixed(1)} ms`
        : `${Math.max(0, firstOutputAtMs - streamStartAtMs).toFixed(0)} ms (live)`)
      : '…';
    const endStr = u.isFinal ? `${commitToEnd.toFixed(1)} ms` : 'live';
    setMetrics(
      startStr,
      endStr,
      `${s.lastTtftMs.toFixed(1)} ms`,
      `${s.tokensPerSec} tok/s`,
      `mean ${s.meanPassMs}ms · ${s.realtimeMisses} misses`,
    );
  } else if (u.isFinal) {
    const commitToEnd = Math.max(0, now - commitAtMs);
    const commitToStart = Math.max(0, Math.min(commitToEnd, commitToEnd - s.finalizeMs + s.lastTtftMs));
    setMetrics(
      `${commitToStart.toFixed(1)} ms`,
      `${commitToEnd.toFixed(1)} ms`,
      `${s.lastTtftMs.toFixed(1)} ms`,
      `${s.tokensPerSec} tok/s`,
      s.frontloadedPasses > 0
        ? `front-loaded ${s.frontloadedPasses}× (${s.frontloadedMs}ms)`
        : '0% loss · single pass',
    );
  }
}

for (const r of modeRadios) r.addEventListener('change', syncUi);
qualitySlider.addEventListener('input', () => {
  tradeoffLabel.textContent = PRESET_LABELS[getPreset()];
  if (session && active && session.mode === 'full-duplex') {
    void session.updateOptions({ preset: getPreset() });
  }
});
langSelect.addEventListener('change', () => {
  if (session && active) void session.updateOptions({ language: langSelect.value });
});
btnClear.addEventListener('click', () => { clearOutput(); runState.textContent = 'Ready'; });

// Auto-initialize engine on startup with baked-in model & WASM (zero path config!)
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
    enginePill.textContent = `Ready · ${client.threads}T · ${(client.wasmByteLength / 1024).toFixed(0)} KB WASM`;
    runState.textContent = 'Ready';
  } catch (err) {
    enginePill.textContent = 'Init failed';
    runState.textContent = err instanceof Error ? err.message : String(err);
  } finally {
    syncUi();
  }
}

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
  playback.hidden = false;

  try {
    if (mode === 'batch') {
      runState.textContent = `Transcribing ${label}…`;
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
        `audio ${res.audioSec.toFixed(1)}s · 5-beam`,
      );
      runState.textContent = 'Done';
      return;
    }

    // Half-Duplex or Full-Duplex simulated real-time stream
    const hopMs = 250;
    const hopSamples = Math.round((SAMPLE_RATE * hopMs) / 1000);
    streamStartAtMs = performance.now();
    commitAtMs = streamStartAtMs;
    firstOutputAtMs = 0;
    runState.textContent = mode === 'half-duplex'
      ? `Streaming ${label} (holding text until finish)…`
      : `Streaming ${label} live…`;

    session = client.createSession({ ...sessionOptions(mode), onUpdate: renderStreamUpdate });
    for (let off = 0; off < pcm.length && !simAbort; off += hopSamples) {
      const t0 = performance.now();
      await session.push(pcm.subarray(off, Math.min(pcm.length, off + hopSamples)));
      const dt = performance.now() - t0;
      if (dt < hopMs && !simAbort) await new Promise((r) => setTimeout(r, hopMs - dt));
    }
    if (mode === 'half-duplex' || mode === 'full-duplex') commitAtMs = performance.now();
    renderStreamUpdate(await session.finalize());
    runState.textContent = 'Done';
  } catch (err) {
    runState.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    session = null;
    active = false;
    syncUi();
  }
}

btnMic.addEventListener('click', async () => {
  if (!client) return;

  // Stop & commit / finalize
  if (active) {
    simAbort = true;
    micBar.style.width = '0%';
    if (recorder?.isRecording) {
      const rec = await recorder.stop();
      recorder = null;
      active = false;
      syncUi();
      await runBuffer(rec.pcm, 'recording');
      return;
    }
    active = false;
    commitAtMs = performance.now();
    runState.textContent = 'Finalizing…';
    try {
      if (mic) { await mic.stop(); mic = null; }
      await pushQueue;
      if (session) {
        renderStreamUpdate(await session.finalize());
        session = null;
      }
      runState.textContent = 'Done';
    } catch (err) {
      runState.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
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
  try {
    if (mode === 'batch') {
      recorder = new AudioRecorder();
      await recorder.start({
        onLevel: (rms) => { micBar.style.width = `${Math.min(100, rms * 450)}%`; },
        onProgress: (sec) => { runState.textContent = `Recording ${sec.toFixed(1)}s…`; },
      });
      return;
    }

    streamStartAtMs = performance.now();
    commitAtMs = streamStartAtMs;
    firstOutputAtMs = 0;
    session = client.createSession({ ...sessionOptions(mode), onUpdate: renderStreamUpdate });
    mic = new MicrophoneCapture();
    await mic.start({
      onLevel: (rms) => { micBar.style.width = `${Math.min(100, rms * 450)}%`; },
      onChunk: (pcm16k) => {
        const s = session;
        if (!s || !active) return;
        pushQueue = pushQueue.then(() => s.push(pcm16k)).catch((err) => {
          runState.textContent = `Stream error: ${err instanceof Error ? err.message : String(err)}`;
        });
      },
    });
    runState.textContent = mode === 'half-duplex' ? 'Listening (holding text until stop)…' : 'Listening live…';
  } catch (err) {
    active = false;
    session = null;
    runState.textContent = `Mic error: ${err instanceof Error ? err.message : String(err)}`;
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

void initEngine();
