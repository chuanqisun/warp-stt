import { AudioRecorder, MicrophoneCapture, SAMPLE_RATE, computeRms, decodeAudioFile, encodeWav } from "warp-stt/audio";
import {
  MODEL_BYTE_LENGTH,
  deleteCachedModel,
  downloadModel,
  hasCachedModel,
  type LatencyPreset,
  type RecognitionSession,
  type SessionOptions,
  type TranscriptionMode,
  type TranscriptUpdate,
  type WordTiming,
} from "warp-stt/engine";
import { WorkerClient } from "warp-stt/worker";
import SttWorker from "warp-stt/worker-host?worker";
import sampleWavUrl from "./assets/sample.wav?url";

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

const langSelect = $<HTMLSelectElement>("language");
const btnTheme = $<HTMLButtonElement>("btn-theme");

const modelCard = $<HTMLElement>("model-card");
const btnDownload = $<HTMLButtonElement>("btn-download");
const dlProgress = $<HTMLDivElement>("dl-progress");
const dlBarWrap = $<HTMLDivElement>("dl-bar-wrap");
const dlBar = $<HTMLDivElement>("dl-bar");
const dlText = $<HTMLOutputElement>("dl-text");
const btnDeleteModel = $<HTMLButtonElement>("btn-delete-model");
const errorBanner = $<HTMLParagraphElement>("error-banner");

const modeRadios = Array.from(document.querySelectorAll<HTMLInputElement>('input[name="mode"]'));
const modeDesc = $<HTMLParagraphElement>("mode-desc");
const tradeoffRow = $<HTMLDivElement>("tradeoff-row");
const qualitySlider = $<HTMLInputElement>("quality-slider");
const tradeoffLabel = $<HTMLOutputElement>("tradeoff-label");

const btnMic = $<HTMLButtonElement>("btn-mic");
const btnSample = $<HTMLButtonElement>("btn-sample");
const fileInput = $<HTMLInputElement>("file-input");
const btnClear = $<HTMLButtonElement>("btn-clear");
const meterWrap = $<HTMLDivElement>("meter-wrap");
const micBar = $<HTMLDivElement>("mic-bar");
const outCommitted = $<HTMLSpanElement>("out-committed");
const outPending = $<HTMLSpanElement>("out-pending");
const playback = $<HTMLAudioElement>("playback");
const outWords = $<HTMLPreElement>("out-words");

const cardPrimary = $<HTMLDivElement>("card-primary");
const labelPrimary = $<HTMLSpanElement>("label-primary");
const mPrimary = $<HTMLOutputElement>("m-primary");
const mFinal = $<HTMLOutputElement>("m-final");
const mTtft = $<HTMLOutputElement>("m-ttft");
const mSpeed = $<HTMLOutputElement>("m-speed");

const MODEL_MB = (MODEL_BYTE_LENGTH / 1e6).toFixed(1);
const PRESET_STOPS: readonly LatencyPreset[] = ["speed", "balanced", "quality"];
const PRESET_LABELS: Record<LatencyPreset, string> = {
  speed: "Speed",
  balanced: "Balanced",
  quality: "Quality",
};
const MODE_DESC: Record<TranscriptionMode, string> = {
  "full-duplex": "Stream audio chunks in and stream finalized + tentative text out live.",
  "half-duplex": "Stream audio chunks in (front-loads work silently), hold text until stop, then finalize with zero quality loss.",
  batch: "Send complete audio in, process once, and get full text out.",
};
const TOOLTIP_AVG_LATENCY = "Average delay from each word's speech end timestamp until it is finalized on screen, including compute.";
const TOOLTIP_COMMIT_START = "Wall-clock time from committing audio until transcription output begins.";

// High-contrast theme toggle backed by modern CSS `color-scheme`
const systemDark = () => window.matchMedia("(prefers-color-scheme: dark)").matches;
let theme: "light" | "dark" = systemDark() ? "dark" : "light";
const applyTheme = (next: "light" | "dark") => {
  theme = next;
  document.documentElement.dataset.theme = next;
  btnTheme.textContent = next === "dark" ? "Light" : "Dark";
};
applyTheme(theme);
btnTheme.addEventListener("click", () => applyTheme(theme === "dark" ? "light" : "dark"));

let client: WorkerClient | null = null;
let downloading = false;
let mic: MicrophoneCapture | null = null;
let recorder: AudioRecorder | null = null;
let session: RecognitionSession | null = null;
let active = false;
let simAbort = false;
let pushQueue: Promise<unknown> = Promise.resolve();
let playbackUrl: string | null = null;
let commitAtMs = 0;

const getMode = (): TranscriptionMode => (modeRadios.find((r) => r.checked)?.value as TranscriptionMode) ?? "full-duplex";
const getPreset = (): LatencyPreset => PRESET_STOPS[Number(qualitySlider.value)] ?? "balanced";

function setError(message: string | null): void {
  errorBanner.textContent = message ?? "";
  errorBanner.hidden = !message;
}

function formatError(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function setMetrics(primary: string, finalVal: string, ttft: string, speed: string): void {
  mPrimary.textContent = primary;
  mFinal.textContent = finalVal;
  mTtft.textContent = ttft;
  mSpeed.textContent = speed;
}

function clearOutput(): void {
  outCommitted.textContent = "";
  outPending.textContent = "";
  outWords.textContent = "";
  playback.hidden = true;
  setMetrics("—", "—", "—", "—");
}

function renderWords(words?: WordTiming[]): void {
  outWords.textContent = words?.length ? words.map((w) => `[${w.startSec.toFixed(2)}s -> ${w.endSec.toFixed(2)}s] ${w.text}`).join("\n") : "";
}

function setProcessingMeter(visible: boolean, rms = 0): void {
  meterWrap.hidden = !visible;
  micBar.style.width = visible ? `${Math.min(100, rms * 450)}%` : "0%";
}

function setDownloadProgress(loaded: number, total: number, label?: string): void {
  const denom = total > 0 ? total : MODEL_BYTE_LENGTH;
  const pct = Math.min(100, Math.round((loaded / denom) * 100));
  dlBar.style.width = `${pct}%`;
  dlBarWrap.setAttribute("aria-valuenow", String(pct));
  dlText.textContent = label ?? `${(loaded / 1e6).toFixed(1)} / ${(denom / 1e6).toFixed(1)} MB · ${pct}%`;
}

function syncUi(): void {
  const mode = getMode();
  const ready = Boolean(client);
  const isFull = mode === "full-duplex";

  modeDesc.textContent = MODE_DESC[mode];
  tradeoffRow.classList.toggle("is-disabled", !isFull);
  qualitySlider.disabled = !isFull;
  tradeoffLabel.textContent = PRESET_LABELS[getPreset()];
  labelPrimary.textContent = isFull ? "Avg Latency" : "Commit → Start";
  cardPrimary.dataset.tooltip = isFull ? TOOLTIP_AVG_LATENCY : TOOLTIP_COMMIT_START;

  modelCard.hidden = ready;
  btnDownload.disabled = downloading;
  btnDownload.textContent = downloading ? "Downloading…" : `Download Model (${MODEL_MB} MB)`;
  dlProgress.hidden = !downloading;

  btnDeleteModel.hidden = !ready;
  btnDeleteModel.disabled = active;

  btnMic.disabled = !ready;
  btnMic.textContent = active ? (mode === "batch" ? "Stop & Transcribe" : "Stop & Finalize") : "Start Mic";
  btnSample.disabled = !ready || active;
  fileInput.disabled = !ready || active;
  for (const r of modeRadios) r.disabled = active;
  if (!active) setProcessingMeter(false);
}

function sessionOptions(mode: "full-duplex" | "half-duplex"): SessionOptions {
  return mode === "half-duplex" ? { mode, language: langSelect.value } : { mode, preset: getPreset(), language: langSelect.value };
}

function renderStreamUpdate(u: TranscriptUpdate): void {
  const now = performance.now();
  outCommitted.textContent = u.committed;
  outPending.textContent = u.pending ? (u.committed ? ` ${u.pending}` : u.pending) : "";
  if (u.words.length > 0) renderWords(u.words);

  const s = u.stats;
  if (u.mode === "full-duplex") {
    const avgLatStr = s.avgWordLatencyMs > 0 ? `${s.avgWordLatencyMs.toFixed(0)} ms` : "…";
    const commitToFinal = u.isFinal ? `${Math.max(0, now - commitAtMs).toFixed(1)} ms` : "live";
    setMetrics(avgLatStr, commitToFinal, `${s.lastTtftMs.toFixed(1)} ms`, `${s.tokensPerSec} tok/s`);
  } else if (u.isFinal) {
    const commitToFinal = Math.max(0, now - commitAtMs);
    const commitToStart = Math.max(0, Math.min(commitToFinal, commitToFinal - s.finalizeMs + s.lastTtftMs));
    setMetrics(`${commitToStart.toFixed(1)} ms`, `${commitToFinal.toFixed(1)} ms`, `${s.lastTtftMs.toFixed(1)} ms`, `${s.tokensPerSec} tok/s`);
  }
}

for (const r of modeRadios) {
  r.addEventListener("change", () => {
    clearOutput();
    syncUi();
  });
}
qualitySlider.addEventListener("input", () => {
  tradeoffLabel.textContent = PRESET_LABELS[getPreset()];
  if (session && active && session.mode === "full-duplex") {
    void session.updateOptions({ preset: getPreset() });
  }
});
langSelect.addEventListener("change", () => {
  if (session && active) void session.updateOptions({ language: langSelect.value });
});
btnClear.addEventListener("click", () => {
  clearOutput();
});

async function loadAndInitEngine(fromCacheOnly = false): Promise<void> {
  if (client || downloading) return;
  downloading = true;
  setError(null);
  setDownloadProgress(0, MODEL_BYTE_LENGTH, fromCacheOnly ? "Loading from cache…" : undefined);
  syncUi();

  try {
    const modelBytes = await downloadModel({
      onProgress: ({ loaded, total }) => {
        setDownloadProgress(loaded, total);
      },
    });
    setDownloadProgress(modelBytes.byteLength, modelBytes.byteLength, "Unpacking weights…");

    client = await WorkerClient.create({
      createWorker: () => new SttWorker(),
      modelBytes,
    });
  } catch (err) {
    console.error("warp-stt init failed:", err);
    setError(`Initialization failed: ${formatError(err)}`);
  } finally {
    downloading = false;
    syncUi();
  }
}

btnDownload.addEventListener("click", () => void loadAndInitEngine(false));

btnDeleteModel.addEventListener("click", async () => {
  if (active) return;
  btnDeleteModel.disabled = true;
  if (client) {
    await client.dispose();
    client = null;
  }
  await deleteCachedModel();
  clearOutput();
  syncUi();
});

// Respect user bandwidth: only auto-load if already cached locally; otherwise ask first
async function checkCacheOnStartup(): Promise<void> {
  syncUi();
  if (await hasCachedModel()) {
    await loadAndInitEngine(true);
  }
}

async function runBuffer(pcm: Float32Array): Promise<void> {
  if (!client || active) return;
  const mode = getMode();
  active = true;
  simAbort = false;
  setError(null);
  clearOutput();
  syncUi();
  setProcessingMeter(true, computeRms(pcm));

  if (playbackUrl) URL.revokeObjectURL(playbackUrl);
  playbackUrl = URL.createObjectURL(new Blob([encodeWav(pcm) as unknown as BlobPart], { type: "audio/wav" }));
  playback.src = playbackUrl;
  playback.hidden = false;

  try {
    if (mode === "batch") {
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
    console.error("warp-stt error:", err);
    setError(`Transcription failed: ${formatError(err)}`);
  } finally {
    session = null;
    active = false;
    setProcessingMeter(false);
    syncUi();
  }
}

btnMic.addEventListener("click", async () => {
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
      if (mic) {
        await mic.stop();
        mic = null;
      }
      await pushQueue;
      if (session) {
        renderStreamUpdate(await session.finalize());
        session = null;
      }
    } catch (err) {
      console.error("warp-stt finalize error:", err);
      setError(`Finalize failed: ${formatError(err)}`);
    } finally {
      syncUi();
    }
    return;
  }

  // Start mic capture
  const mode = getMode();
  active = true;
  setError(null);
  clearOutput();
  syncUi();
  setProcessingMeter(true, 0);
  try {
    if (mode === "batch") {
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
        pushQueue = pushQueue
          .then(() => s.push(pcm16k))
          .catch((err) => {
            console.error("warp-stt stream error:", err);
          });
      },
    });
  } catch (err) {
    active = false;
    session = null;
    setProcessingMeter(false);
    console.error("warp-stt mic error:", err);
    setError(`Microphone error: ${formatError(err)}`);
    syncUi();
  }
});

btnSample.addEventListener("click", async () => {
  const res = await fetch(sampleWavUrl);
  if (res.ok) await runBuffer((await decodeAudioFile(await res.arrayBuffer())).pcm);
});

fileInput.addEventListener("change", async () => {
  const file = fileInput.files?.[0];
  fileInput.value = "";
  if (file) await runBuffer((await decodeAudioFile(file)).pcm);
});

void checkCacheOnStartup();
