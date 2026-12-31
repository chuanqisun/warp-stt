// SPDX-License-Identifier: Apache-2.0
// Unified Streaming Session for `warp-stt/engine`:
// - `'full-duplex'`: SimulAlign (AlignAtt + StabilitySpan + TailGuard) + StreamAtt bounded-window live text
// - `'half-duplex'`: Zero-loss background StreamAtt front-loading while holding text until `finalize()`

import { nowMs } from "./capabilities.js";
import type { Transcriber } from "./engine.js";
import {
  STT_SAMPLE_RATE,
  type AudioInput,
  type LatencyPreset,
  type RecognitionSession,
  type SessionOptions,
  type SessionStats,
  type SpeechTranscriber,
  type StreamMode,
  type TranscriptUpdate,
  type TranscriptWord,
} from "./types.js";

export interface ResolvedSessionConfig {
  mode: StreamMode;
  preset: LatencyPreset;
  language: string;
  beamSize: number;
  hopMs: number;
  commitLagMs: number;
  stabilitySpanMs: number;
  tailGuardWords: number;
  tailPadFrames: number;
  minStartMs: number;
  maxWindowMs: number;
  keepContextMs: number;
  endpointSilenceMs: number;
  silenceRmsThreshold: number;
}

export const LATENCY_PRESETS: Record<
  LatencyPreset,
  Pick<
    ResolvedSessionConfig,
    "preset" | "hopMs" | "commitLagMs" | "stabilitySpanMs" | "tailGuardWords" | "tailPadFrames" | "minStartMs" | "maxWindowMs" | "keepContextMs"
  >
> = {
  speed: {
    preset: "speed",
    hopMs: 250,
    commitLagMs: 480,
    stabilitySpanMs: 250,
    tailGuardWords: 0,
    tailPadFrames: 0,
    minStartMs: 0,
    maxWindowMs: 12_000,
    keepContextMs: 3_000,
  },
  balanced: {
    preset: "balanced",
    hopMs: 250,
    commitLagMs: 640,
    stabilitySpanMs: 750,
    tailGuardWords: 1,
    tailPadFrames: 6,
    minStartMs: 1_500,
    maxWindowMs: 14_000,
    keepContextMs: 3_500,
  },
  quality: {
    preset: "quality",
    hopMs: 250,
    commitLagMs: 960,
    stabilitySpanMs: 1_000,
    tailGuardWords: 2,
    tailPadFrames: 6,
    minStartMs: 1_500,
    maxWindowMs: 14_000,
    keepContextMs: 3_500,
  },
};

export function resolveSessionConfig(options: SessionOptions = {}): ResolvedSessionConfig {
  const mode: StreamMode = options.mode ?? "full-duplex";
  const preset: LatencyPreset = options.preset ?? "balanced";
  const base = LATENCY_PRESETS[preset] ?? LATENCY_PRESETS.balanced;
  const t = options.tuning;
  const isHalf = mode === "half-duplex";
  return {
    mode,
    preset,
    language: options.language ?? "en",
    beamSize: Math.max(1, Math.min(5, Math.round(options.beamSize ?? 5))),
    hopMs: Math.max(80, t?.hopMs ?? base.hopMs),
    commitLagMs: Math.max(160, t?.commitLagMs ?? (isHalf ? 1_600 : base.commitLagMs)),
    stabilitySpanMs: Math.max(0, t?.stabilitySpanMs ?? base.stabilitySpanMs),
    tailGuardWords: Math.max(0, t?.tailGuardWords ?? base.tailGuardWords),
    tailPadFrames: Math.max(0, t?.tailPadFrames ?? base.tailPadFrames),
    minStartMs: Math.max(0, t?.minStartMs ?? base.minStartMs),
    maxWindowMs: Math.min(28_000, Math.max(6_000, t?.maxWindowMs ?? (isHalf ? 24_000 : base.maxWindowMs))),
    keepContextMs: Math.max(1_000, t?.keepContextMs ?? (isHalf ? 4_000 : base.keepContextMs)),
    endpointSilenceMs: Math.max(0, options.endpointSilenceMs ?? 0),
    silenceRmsThreshold: t?.silenceRmsThreshold ?? 0.008,
  };
}

function rms(pcm: Float32Array): number {
  if (pcm.length === 0) return 0;
  let s = 0;
  for (let i = 0; i < pcm.length; i++) s += pcm[i] * pcm[i];
  return Math.sqrt(s / pcm.length);
}

/** 3rd-highest 20 ms-block RMS (zero-alloc): ignores 20-40 ms clicks and is invariant to leading silence. */
function speechPeakRms(pcm: Float32Array): number {
  const nBlocks = Math.floor(pcm.length / 320);
  if (nBlocks < 3) return rms(pcm);
  let b1 = 0;
  let b2 = 0;
  let b3 = 0;
  for (let c = 0; c < nBlocks; c++) {
    let s = 0;
    const base = c * 320;
    for (let i = 0; i < 320; i++) s += pcm[base + i] * pcm[base + i];
    const r = Math.sqrt(s / 320);
    if (r >= b1) {
      b3 = b2;
      b2 = b1;
      b1 = r;
    } else if (r >= b2) {
      b3 = b2;
      b2 = r;
    } else if (r > b3) {
      b3 = r;
    }
  }
  return b3;
}

function joinText(segments: readonly string[], extra = ""): string {
  const parts = extra ? [...segments, extra] : segments;
  return parts
    .filter((s) => s.length > 0)
    .join(" ")
    .replace(/\s+/g, " ")
    .trim();
}

function createMetrics() {
  return {
    passes: 0,
    frontloadedPasses: 0,
    frontloadedMs: 0,
    finalizeMs: 0,
    totalComputeMs: 0,
    totalDecodeMs: 0,
    totalTokens: 0,
    lastPassMs: 0,
    lastTtftMs: 0,
    lastTokensPerSec: 0,
    wordLatencySumMs: 0,
    wordLatencyCount: 0,
    maxPassMs: 0,
    trimCount: 0,
    realtimeMisses: 0,
  };
}

export class TranscriptionSession implements RecognitionSession {
  private readonly engine: Transcriber;
  private config: ResolvedSessionConfig;
  private onUpdate?: (update: TranscriptUpdate) => void;

  private pcmBuf = new Float32Array(30 * STT_SAMPLE_RATE);
  private pcmLen = 0;
  private samplesSincePass = 0;
  private windowOriginSamples = 0;
  private totalIngestedSamples = 0;

  private archivedSegments: string[] = [];
  private activeCommittedIds: number[] = [];
  private activeCommittedFrames: number[] = [];
  private committedWords: TranscriptWord[] = [];
  private lastEmittedCommitted = "";
  private passHistory: Array<{ windowAudioMs: number; ids: number[] }> = [];
  private trailingSilenceSamples = 0;
  private m = createMetrics();

  constructor(engine: Transcriber, options: SessionOptions = {}) {
    this.engine = engine;
    this.config = resolveSessionConfig(options);
    this.onUpdate = options.onUpdate;
  }

  get mode(): StreamMode {
    return this.config.mode;
  }

  get currentConfig(): Readonly<ResolvedSessionConfig> {
    return this.config;
  }

  update(options: Partial<SessionOptions>): void {
    const baseTuning = options.preset
      ? undefined
      : {
          hopMs: this.config.hopMs,
          commitLagMs: this.config.commitLagMs,
          stabilitySpanMs: this.config.stabilitySpanMs,
          tailGuardWords: this.config.tailGuardWords,
          tailPadFrames: this.config.tailPadFrames,
          minStartMs: this.config.minStartMs,
          maxWindowMs: this.config.maxWindowMs,
          keepContextMs: this.config.keepContextMs,
          silenceRmsThreshold: this.config.silenceRmsThreshold,
        };
    this.config = resolveSessionConfig({
      mode: this.config.mode,
      preset: options.preset ?? this.config.preset,
      language: options.language ?? this.config.language,
      beamSize: options.beamSize ?? this.config.beamSize,
      endpointSilenceMs: options.endpointSilenceMs ?? this.config.endpointSilenceMs,
      tuning: { ...baseTuning, ...options.tuning },
    });
    if (options.onUpdate !== undefined) this.onUpdate = options.onUpdate;
  }

  reset(): void {
    this.pcmLen = this.samplesSincePass = this.windowOriginSamples = this.totalIngestedSamples = this.trailingSilenceSamples = 0;
    this.archivedSegments = [];
    this.activeCommittedIds = [];
    this.activeCommittedFrames = [];
    this.committedWords = [];
    this.lastEmittedCommitted = "";
    this.passHistory = [];
    this.m = createMetrics();
  }

  dispose(): void {
    this.reset();
    this.onUpdate = undefined;
    this.pcmBuf = new Float32Array(0);
  }

  push(pcmChunk: Float32Array, forcePass = false): TranscriptUpdate | null {
    if (pcmChunk.length === 0 && !forcePass) return null;

    if (this.config.mode === "half-duplex") {
      const maxWinSamples = Math.round((STT_SAMPLE_RATE * this.config.maxWindowMs) / 1000);
      let off = 0;
      while (off < pcmChunk.length) {
        const take = Math.min(pcmChunk.length - off, maxWinSamples - this.pcmLen);
        this.pcmBuf.set(pcmChunk.subarray(off, off + take), this.pcmLen);
        this.pcmLen += take;
        this.totalIngestedSamples += take;
        off += take;
        if (this.pcmLen >= maxWinSamples) this.runHalfDuplexFrontload();
      }
      return null;
    }

    const hopSamples = Math.round((STT_SAMPLE_RATE * this.config.hopMs) / 1000);
    const maxCap = this.pcmBuf.length;
    let off = 0;
    let lastUpdate: TranscriptUpdate | null = null;

    while (off < pcmChunk.length) {
      const take = Math.min(pcmChunk.length - off, maxCap - this.pcmLen, Math.max(1, hopSamples - this.samplesSincePass));
      const sub = pcmChunk.subarray(off, off + take);
      this.pcmBuf.set(sub, this.pcmLen);
      this.pcmLen += take;
      this.samplesSincePass += take;
      this.totalIngestedSamples += take;
      off += take;
      this.trailingSilenceSamples = rms(sub) < this.config.silenceRmsThreshold ? this.trailingSilenceSamples + take : 0;

      if (this.samplesSincePass >= hopSamples || this.pcmLen >= maxCap) {
        this.samplesSincePass = 0;
        lastUpdate = this.runFullDuplexPass(false);
      }
    }

    if (forcePass && !lastUpdate && this.pcmLen > 0) {
      this.samplesSincePass = 0;
      lastUpdate = this.runFullDuplexPass(false);
    }
    return lastUpdate;
  }

  private decodeWindow(slice: Float32Array) {
    return this.engine.transcribe(slice, {
      language: this.config.language,
      beamSize: this.config.beamSize,
      prefixIds: this.activeCommittedIds,
      timestamps: true,
    });
  }

  private commitPrefix(ids: readonly number[], frames: readonly number[] | undefined, newEnd: number, passComputeMs: number): void {
    if (newEnd <= this.activeCommittedIds.length) return;
    this.appendCommittedWords(ids, frames, this.activeCommittedIds.length, newEnd, passComputeMs);
    this.activeCommittedIds = ids.slice(0, newEnd);
    this.activeCommittedFrames = frames ? frames.slice(0, newEnd) : new Array(newEnd).fill(0);
  }

  finalize(): TranscriptUpdate {
    if (this.pcmLen === 0) return this.buildUpdate("", true);
    const t0 = nowMs();
    const res = this.decodeWindow(this.pcmBuf.subarray(0, this.pcmLen));
    this.m.finalizeMs = nowMs() - t0;
    this.recordPass(res, true);
    this.commitPrefix(res.tokenIds, res.tokenFrames, res.tokenIds.length, this.m.finalizeMs);
    return this.buildUpdate("", true);
  }

  private runHalfDuplexFrontload(): void {
    const res = this.decodeWindow(this.pcmBuf.subarray(0, this.pcmLen));
    this.recordPass(res, true);
    this.m.frontloadedPasses++;
    this.m.frontloadedMs += res.totalMs;

    const tokenFrames = res.tokenFrames ?? new Array<number>(res.tokenIds.length).fill(0);
    const spans = this.engine.tokenizer.splitWordSpans(res.tokenIds, tokenFrames);
    const lagFrames = Math.max(20, Math.round(this.config.commitLagMs / 80));
    const T = res.encode.encoderFrames;

    let safeEnd = this.activeCommittedIds.length;
    for (const sp of spans) {
      if (sp.endIdx <= this.activeCommittedIds.length) continue;
      if (T - 1 - sp.endFrame >= lagFrames) safeEnd = sp.endIdx;
      else break;
    }
    this.commitPrefix(res.tokenIds, tokenFrames, safeEnd, res.totalMs);
    this.performStreamAttTrim(T);
  }

  private runFullDuplexPass(isFinal: boolean): TranscriptUpdate {
    const slice = this.pcmBuf.subarray(0, this.pcmLen);
    const windowAudioMs = (this.pcmLen / STT_SAMPLE_RATE) * 1000;

    if (!isFinal && this.activeCommittedIds.length === 0 && speechPeakRms(slice) < this.config.silenceRmsThreshold * 0.2) {
      const maxWinSamples = Math.round((STT_SAMPLE_RATE * this.config.maxWindowMs) / 1000);
      if (this.pcmLen >= maxWinSamples) this.trimTailKeepContext(false, false);
      return this.buildUpdate("", false);
    }

    const res = this.decodeWindow(slice);
    this.recordPass(res, isFinal);

    const tokenFrames = res.tokenFrames ?? new Array<number>(res.tokenIds.length).fill(0);
    const spans = this.engine.tokenizer.splitWordSpans(res.tokenIds, tokenFrames);
    this.passHistory.push({ windowAudioMs, ids: res.tokenIds });
    if (this.passHistory.length > 32) this.passHistory.shift();

    const lagFrames = Math.max(2, Math.round(this.config.commitLagMs / 80));
    const canCommit = windowAudioMs >= this.config.minStartMs || this.activeCommittedIds.length > 0 || this.archivedSegments.length > 0;

    if (canCommit && spans.length > 0) {
      let agreeLimit = res.tokenIds.length;
      if (this.config.stabilitySpanMs > 0) {
        let refPass: { windowAudioMs: number; ids: number[] } | null = null;
        for (let i = this.passHistory.length - 2; i >= 0; i--) {
          if (windowAudioMs - this.passHistory[i].windowAudioMs >= this.config.stabilitySpanMs) {
            refPass = this.passHistory[i];
            break;
          }
        }
        if (!refPass) {
          agreeLimit = this.activeCommittedIds.length;
        } else {
          let k = 0;
          const maxT = Math.min(refPass.ids.length, res.tokenIds.length);
          while (k < maxT && refPass.ids[k] === res.tokenIds[k]) k++;
          agreeLimit = k;
        }
      }

      const T = res.encode.encoderFrames;
      let newCommitEnd = this.activeCommittedIds.length;
      for (let w = 0; w < spans.length; w++) {
        const sp = spans[w];
        if (sp.endIdx <= this.activeCommittedIds.length) continue;
        if (sp.endIdx > agreeLimit) break;
        const wordsAfter = spans.length - 1 - w;
        const punctExtra = /[.!?]$/.test(sp.text) && wordsAfter === 0 ? 4 : 0;
        const effLag = lagFrames + (wordsAfter < this.config.tailGuardWords ? this.config.tailPadFrames : 0) + punctExtra;
        if (T - 1 - sp.endFrame >= effLag) newCommitEnd = sp.endIdx;
        else break;
      }

      this.commitPrefix(res.tokenIds, tokenFrames, newCommitEnd, res.totalMs);
    }

    const pendingIds = res.tokenIds.slice(this.activeCommittedIds.length);
    const pendingText = this.engine.tokenizer.decode(pendingIds);

    const endpointSamples = Math.round((STT_SAMPLE_RATE * this.config.endpointSilenceMs) / 1000);
    if (endpointSamples > 0 && this.trailingSilenceSamples >= endpointSamples && pendingIds.length === 0 && this.activeCommittedIds.length > 0) {
      const seg = this.engine.tokenizer.decode(this.activeCommittedIds).trim();
      if (seg) this.archivedSegments.push(seg);
      const keepTail = Math.min(this.pcmLen, Math.round(0.32 * STT_SAMPLE_RATE));
      const drop = this.pcmLen - keepTail;
      if (drop > 0) {
        this.pcmBuf.copyWithin(0, drop, this.pcmLen);
        this.pcmLen = keepTail;
        this.windowOriginSamples += drop;
      }
      this.activeCommittedIds = [];
      this.activeCommittedFrames = [];
      this.passHistory = [];
      this.m.trimCount++;
    } else if (this.pcmLen >= Math.round((STT_SAMPLE_RATE * this.config.maxWindowMs) / 1000)) {
      this.performStreamAttTrim(res.encode.encoderFrames);
    }

    return this.buildUpdate(pendingText, false);
  }

  private trimTailKeepContext(archiveActive: boolean, countTrim = true): void {
    if (archiveActive && this.activeCommittedIds.length > 0) {
      const text = this.engine.tokenizer.decode(this.activeCommittedIds).trim();
      if (text) this.archivedSegments.push(text);
    }
    const keep = Math.min(Math.max(0, this.pcmLen - 1600), Math.round((STT_SAMPLE_RATE * this.config.keepContextMs) / 1000));
    const drop = this.pcmLen - keep;
    if (drop <= 0) return;
    this.pcmBuf.copyWithin(0, drop, this.pcmLen);
    this.pcmLen -= drop;
    this.windowOriginSamples += drop;
    if (archiveActive) {
      this.activeCommittedIds = [];
      this.activeCommittedFrames = [];
    }
    this.passHistory = [];
    if (countTrim) this.m.trimCount++;
  }

  private performStreamAttTrim(tEnc: number): void {
    if (this.activeCommittedIds.length === 0) {
      this.trimTailKeepContext(false);
      return;
    }

    const commSpans = this.engine.tokenizer.splitWordSpans(this.activeCommittedIds, this.activeCommittedFrames);
    const maxCutFr = Math.max(10, tEnc - Math.round(this.config.keepContextMs / 80));

    if (commSpans.length >= 2) {
      let bestW = -1;
      let bestScore = -1e9;
      for (let w = 0; w < commSpans.length - 1; w++) {
        const endFr = commSpans[w].endFrame;
        const nextStartFr = commSpans[w + 1].startFrame;
        if (endFr < 20 || nextStartFr > maxCutFr) continue;
        const gapFr = Math.max(0, nextStartFr - endFr);
        const punctBonus = /[.!?]$/.test(commSpans[w].text) ? 8.0 : /[,;:]$/.test(commSpans[w].text) ? 2.0 : 0.0;
        const score = gapFr + punctBonus + (endFr / maxCutFr) * 2.0;
        if (score > bestScore) {
          bestScore = score;
          bestW = w;
        }
      }
      if (bestW === -1) bestW = Math.floor((commSpans.length - 1) / 2);

      const endFr = commSpans[bestW].endFrame;
      const nextStartFr = commSpans[bestW + 1].startFrame;
      const cutFr = Math.max(1, Math.min(nextStartFr - 1, Math.round(0.5 * (endFr + nextStartFr))));
      const cutSamples = Math.min(this.pcmLen - 1600, Math.round(cutFr * 0.08 * STT_SAMPLE_RATE));
      if (cutSamples > 0) {
        const cutTokIdx = commSpans[bestW].endIdx;
        const droppedText = this.engine.tokenizer.decode(this.activeCommittedIds.slice(0, cutTokIdx)).trim();
        if (droppedText) this.archivedSegments.push(droppedText);

        this.pcmBuf.copyWithin(0, cutSamples, this.pcmLen);
        this.pcmLen -= cutSamples;
        this.windowOriginSamples += cutSamples;
        this.activeCommittedIds = this.activeCommittedIds.slice(cutTokIdx);
        this.activeCommittedFrames = this.activeCommittedFrames.slice(cutTokIdx).map((f) => Math.max(0, f - cutFr));
        this.passHistory = [{ windowAudioMs: (this.pcmLen / STT_SAMPLE_RATE) * 1000, ids: this.activeCommittedIds.slice() }];
        this.m.trimCount++;
        return;
      }
    }

    if ((commSpans.length === 1 && commSpans[0].endFrame <= maxCutFr) || commSpans.length === 0 || this.pcmLen >= this.pcmBuf.length) {
      this.trimTailKeepContext(true);
    }
  }

  private recordPass(
    res: { totalMs: number; decodeMs: number; ttftMs: number; tokensPerSec: number; tokenIds: readonly number[] },
    isBackgroundOrFinal: boolean,
  ): void {
    const m = this.m;
    m.passes++;
    m.lastPassMs = res.totalMs;
    m.lastTtftMs = res.ttftMs;
    m.lastTokensPerSec = res.tokensPerSec;
    m.totalComputeMs += res.totalMs;
    m.totalDecodeMs += res.decodeMs;
    m.totalTokens += res.tokenIds.length + 1;
    if (res.totalMs > m.maxPassMs) m.maxPassMs = res.totalMs;
    if (!isBackgroundOrFinal && res.totalMs > this.config.hopMs) m.realtimeMisses++;
  }

  private appendCommittedWords(
    ids: readonly number[],
    tokenFrames: readonly number[] | undefined,
    fromIdx: number,
    toIdx: number,
    passComputeMs: number,
  ): void {
    if (toIdx <= fromIdx) return;
    const originSec = this.windowOriginSamples / STT_SAMPLE_RATE;
    const streamNowMs = (this.totalIngestedSamples / STT_SAMPLE_RATE) * 1000;
    const spans = this.engine.tokenizer.splitWordSpans(ids.slice(fromIdx, toIdx), tokenFrames ? tokenFrames.slice(fromIdx, toIdx) : null);
    for (const sp of spans) {
      const startSec = +(originSec + sp.startFrame * 0.08).toFixed(3);
      const endSec = +(originSec + (sp.endFrame + 1) * 0.08).toFixed(3);
      this.m.wordLatencySumMs += Math.max(0, streamNowMs - endSec * 1000) + passComputeMs;
      this.m.wordLatencyCount++;
      this.committedWords.push({ text: sp.text, startSec, endSec, startTokenIndex: fromIdx + sp.startIdx, endTokenIndex: fromIdx + sp.endIdx });
    }
  }

  private snapshotStats(): SessionStats {
    const m = this.m;
    const totalAudioMs = (this.totalIngestedSamples / STT_SAMPLE_RATE) * 1000;
    const avgTps = m.totalDecodeMs > 0 ? m.totalTokens / (m.totalDecodeMs / 1000) : m.lastTokensPerSec;
    return {
      passes: m.passes,
      frontloadedPasses: m.frontloadedPasses,
      frontloadedMs: +m.frontloadedMs.toFixed(1),
      finalizeMs: +m.finalizeMs.toFixed(1),
      lastPassMs: +m.lastPassMs.toFixed(1),
      lastTtftMs: +m.lastTtftMs.toFixed(1),
      avgWordLatencyMs: m.wordLatencyCount > 0 ? +(m.wordLatencySumMs / m.wordLatencyCount).toFixed(1) : 0,
      tokensPerSec: Math.round(avgTps),
      totalTokens: m.totalTokens,
      meanPassMs: m.passes > 0 ? +(m.totalComputeMs / m.passes).toFixed(1) : 0,
      maxPassMs: +m.maxPassMs.toFixed(1),
      activeWindowSec: +(this.pcmLen / STT_SAMPLE_RATE).toFixed(2),
      totalAudioSec: +(this.totalIngestedSamples / STT_SAMPLE_RATE).toFixed(2),
      trimCount: m.trimCount,
      cpuPercent: totalAudioMs > 0 ? +((m.totalComputeMs / totalAudioMs) * 100).toFixed(1) : 0,
      realtimeMisses: m.realtimeMisses,
    };
  }

  private buildUpdate(pending: string, isFinal: boolean): TranscriptUpdate {
    const committed = joinText(this.archivedSegments, this.engine.tokenizer.decode(this.activeCommittedIds));
    const committedDelta = committed.length > this.lastEmittedCommitted.length ? committed.slice(this.lastEmittedCommitted.length).trim() : "";
    this.lastEmittedCommitted = committed;
    const update: TranscriptUpdate = {
      mode: this.config.mode,
      committed,
      committedDelta,
      pending,
      text: joinText([committed], pending),
      words: [...this.committedWords],
      isFinal,
      stats: this.snapshotStats(),
    };
    this.onUpdate?.(update);
    return update;
  }
}

/** Shared streaming helper for `Transcriber.stream()` and `WorkerTranscriber.stream()`. */
export async function* streamAudio(
  recognizer: SpeechTranscriber,
  input: AudioInput,
  options: SessionOptions = {},
): AsyncGenerator<TranscriptUpdate, void, void> {
  const session = recognizer.createSession(options);
  try {
    if (typeof (input as ReadableStream<Float32Array>).getReader === "function") {
      const reader = (input as ReadableStream<Float32Array>).getReader();
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          const update = await session.push(value);
          if (update) yield update;
        }
      } finally {
        reader.releaseLock();
      }
    } else {
      for await (const chunk of input as AsyncIterable<Float32Array>) {
        const update = await session.push(chunk);
        if (update) yield update;
      }
    }
    yield await session.finalize();
  } finally {
    await session.dispose();
  }
}
