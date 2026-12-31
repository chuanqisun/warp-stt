// SPDX-License-Identifier: Apache-2.0
// Unified Streaming Session for `warp-stt/engine`:
// - `'full-duplex'`: SimulAlign (AlignAtt + StabilitySpan + TailGuard) + StreamAtt bounded-window live text
// - `'half-duplex'`: Zero-loss background StreamAtt front-loading while holding text until `finalize()`

import type { SpeechEngine } from "./engine.js";
import {
  SAMPLE_RATE,
  type LatencyPreset,
  type RecognitionSession,
  type SessionOptions,
  type SessionStats,
  type StreamMode,
  type TranscriptUpdate,
  type WordTiming,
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
  const isHalf = mode === "half-duplex";
  return {
    mode,
    preset,
    language: options.language ?? "en",
    beamSize: Math.max(1, Math.min(5, Math.round(options.beamSize ?? 5))),
    hopMs: Math.max(80, options.hopMs ?? base.hopMs),
    commitLagMs: Math.max(160, options.commitLagMs ?? (isHalf ? 1_600 : base.commitLagMs)),
    stabilitySpanMs: Math.max(0, options.stabilitySpanMs ?? base.stabilitySpanMs),
    tailGuardWords: Math.max(0, options.tailGuardWords ?? base.tailGuardWords),
    tailPadFrames: Math.max(0, options.tailPadFrames ?? base.tailPadFrames),
    minStartMs: Math.max(0, options.minStartMs ?? base.minStartMs),
    maxWindowMs: Math.min(28_000, Math.max(6_000, options.maxWindowMs ?? (isHalf ? 24_000 : base.maxWindowMs))),
    keepContextMs: Math.max(1_000, options.keepContextMs ?? (isHalf ? 4_000 : base.keepContextMs)),
    endpointSilenceMs: Math.max(0, options.endpointSilenceMs ?? 0),
    silenceRmsThreshold: options.silenceRmsThreshold ?? 0.008,
  };
}

function rms(pcm: Float32Array): number {
  if (pcm.length === 0) return 0;
  let s = 0;
  for (let i = 0; i < pcm.length; i++) s += pcm[i] * pcm[i];
  return Math.sqrt(s / pcm.length);
}

function joinText(segments: readonly string[], extra = ""): string {
  const parts = extra ? [...segments, extra] : segments;
  return parts
    .filter((s) => s.length > 0)
    .join(" ")
    .replace(/\s+/g, " ")
    .trim();
}

export class TranscriptionSession implements RecognitionSession {
  private readonly engine: SpeechEngine;
  private config: ResolvedSessionConfig;
  private onUpdate?: (update: TranscriptUpdate) => void;

  private pcmBuf = new Float32Array(30 * SAMPLE_RATE);
  private pcmLen = 0;
  private samplesSincePass = 0;
  private windowOriginSamples = 0;
  private totalIngestedSamples = 0;

  private archivedSegments: string[] = [];
  private activeCommittedIds: number[] = [];
  private activeCommittedFrames: number[] = [];
  private committedWords: WordTiming[] = [];
  private lastEmittedCommitted = "";
  private passHistory: Array<{ windowAudioMs: number; ids: number[] }> = [];
  private trailingSilenceSamples = 0;

  private passes = 0;
  private frontloadedPasses = 0;
  private frontloadedMs = 0;
  private finalizeMs = 0;
  private totalComputeMs = 0;
  private totalDecodeMs = 0;
  private totalTokens = 0;
  private lastPassMs = 0;
  private lastTtftMs = 0;
  private lastTokensPerSec = 0;
  private wordLatencySumMs = 0;
  private wordLatencyCount = 0;
  private maxPassMs = 0;
  private trimCount = 0;
  private realtimeMisses = 0;

  constructor(engine: SpeechEngine, options: SessionOptions = {}) {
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

  updateOptions(options: Partial<SessionOptions>): void {
    const base = options.preset
      ? {
          mode: this.config.mode,
          language: this.config.language,
          beamSize: this.config.beamSize,
          endpointSilenceMs: this.config.endpointSilenceMs,
          silenceRmsThreshold: this.config.silenceRmsThreshold,
        }
      : this.config;
    this.config = resolveSessionConfig({ ...base, ...options, mode: this.config.mode });
    if (options.onUpdate !== undefined) this.onUpdate = options.onUpdate;
  }

  reset(): void {
    this.pcmLen = 0;
    this.samplesSincePass = 0;
    this.windowOriginSamples = 0;
    this.totalIngestedSamples = 0;
    this.archivedSegments = [];
    this.activeCommittedIds = [];
    this.activeCommittedFrames = [];
    this.committedWords = [];
    this.lastEmittedCommitted = "";
    this.passHistory = [];
    this.trailingSilenceSamples = 0;
    this.passes = 0;
    this.frontloadedPasses = 0;
    this.frontloadedMs = 0;
    this.finalizeMs = 0;
    this.totalComputeMs = 0;
    this.totalDecodeMs = 0;
    this.totalTokens = 0;
    this.lastPassMs = 0;
    this.lastTtftMs = 0;
    this.lastTokensPerSec = 0;
    this.wordLatencySumMs = 0;
    this.wordLatencyCount = 0;
    this.maxPassMs = 0;
    this.trimCount = 0;
    this.realtimeMisses = 0;
  }

  /**
   * Append 16 kHz mono Float32 PCM audio.
   * - In `'full-duplex'`: runs `SimulAlign` every `hopMs` and emits live `TranscriptUpdate`s.
   * - In `'half-duplex'`: buffers audio and silently front-loads attention-guided `StreamAtt`
   *   window passes at `maxWindowMs` (zero quality loss) while returning `null` until `finalize()`.
   */
  push(pcmChunk: Float32Array, forcePass = false): TranscriptUpdate | null {
    if (pcmChunk.length === 0 && !forcePass) return null;

    if (this.config.mode === "half-duplex") {
      const maxWinSamples = Math.round((SAMPLE_RATE * this.config.maxWindowMs) / 1000);
      let off = 0;
      while (off < pcmChunk.length) {
        const take = Math.min(pcmChunk.length - off, maxWinSamples - this.pcmLen);
        this.pcmBuf.set(pcmChunk.subarray(off, off + take), this.pcmLen);
        this.pcmLen += take;
        this.totalIngestedSamples += take;
        off += take;
        if (this.pcmLen >= maxWinSamples) {
          this.runHalfDuplexFrontload();
        }
      }
      return null;
    }

    const hopSamples = Math.round((SAMPLE_RATE * this.config.hopMs) / 1000);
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

  private commitPrefix(ids: readonly number[], frames: readonly number[] | undefined, newEnd: number, passComputeMs: number): void {
    if (newEnd <= this.activeCommittedIds.length) return;
    this.appendCommittedWords(ids, frames, this.activeCommittedIds.length, newEnd, passComputeMs);
    this.activeCommittedIds = ids.slice(0, newEnd);
    this.activeCommittedFrames = frames ? frames.slice(0, newEnd) : new Array(newEnd).fill(0);
  }

  /** Finish audio input, decode the remaining tail, and return the complete final transcript. */
  finalize(): TranscriptUpdate {
    if (this.pcmLen === 0) return this.buildUpdate("", true);
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const res = this.engine.transcribe(this.pcmBuf.subarray(0, this.pcmLen), {
      language: this.config.language,
      beamSize: this.config.beamSize,
      prefixIds: this.activeCommittedIds,
      timestamps: true,
    });
    this.finalizeMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
    this.recordPass(res, true);
    this.commitPrefix(res.tokenIds, res.tokenFrames, res.tokenIds.length, this.finalizeMs);
    return this.buildUpdate("", true);
  }

  /** Half-duplex background window pass: decodes full window, commits deep-lag tokens, trims via StreamAtt. */
  private runHalfDuplexFrontload(): void {
    const res = this.engine.transcribe(this.pcmBuf.subarray(0, this.pcmLen), {
      language: this.config.language,
      beamSize: this.config.beamSize,
      prefixIds: this.activeCommittedIds,
      timestamps: true,
    });
    this.recordPass(res, true);
    this.frontloadedPasses++;
    this.frontloadedMs += res.totalMs;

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
    const windowAudioMs = (this.pcmLen / SAMPLE_RATE) * 1000;

    if (!isFinal && this.activeCommittedIds.length === 0 && rms(slice) < this.config.silenceRmsThreshold * 0.5) {
      return this.buildUpdate("", false);
    }

    const res = this.engine.transcribe(slice, {
      language: this.config.language,
      beamSize: this.config.beamSize,
      prefixIds: this.activeCommittedIds,
      timestamps: true,
    });
    this.recordPass(res, isFinal);

    const tokenFrames = res.tokenFrames ?? new Array<number>(res.tokenIds.length).fill(0);
    const spans = this.engine.tokenizer.splitWordSpans(res.tokenIds, tokenFrames);
    this.passHistory.push({ windowAudioMs, ids: res.tokenIds });
    if (this.passHistory.length > 32) this.passHistory.shift();

    // 1. SimulAlign Commit Policy (AlignAtt + StabilitySpan + TailGuard)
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

    // 2. Conversational Pause Endpointing OR StreamAtt Bounded-Window Trimming
    const endpointSamples = Math.round((SAMPLE_RATE * this.config.endpointSilenceMs) / 1000);
    if (endpointSamples > 0 && this.trailingSilenceSamples >= endpointSamples && pendingIds.length === 0 && this.activeCommittedIds.length > 0) {
      const seg = this.engine.tokenizer.decode(this.activeCommittedIds).trim();
      if (seg) this.archivedSegments.push(seg);
      const keepTail = Math.min(this.pcmLen, Math.round(0.32 * SAMPLE_RATE));
      const drop = this.pcmLen - keepTail;
      if (drop > 0) {
        this.pcmBuf.copyWithin(0, drop, this.pcmLen);
        this.pcmLen = keepTail;
        this.windowOriginSamples += drop;
      }
      this.activeCommittedIds = [];
      this.activeCommittedFrames = [];
      this.passHistory = [];
      this.trimCount++;
    } else if (this.pcmLen >= Math.round((SAMPLE_RATE * this.config.maxWindowMs) / 1000)) {
      this.performStreamAttTrim(res.encode.encoderFrames);
    }

    return this.buildUpdate(pendingText, false);
  }

  /** StreamAtt attention-guided trim at best inter-word pause / sentence boundary. */
  private performStreamAttTrim(tEnc: number): void {
    if (this.activeCommittedIds.length === 0) {
      const drop = Math.floor(this.pcmLen / 2);
      this.pcmBuf.copyWithin(0, drop, this.pcmLen);
      this.pcmLen -= drop;
      this.windowOriginSamples += drop;
      this.passHistory = [];
      this.trimCount++;
      return;
    }

    const commSpans = this.engine.tokenizer.splitWordSpans(this.activeCommittedIds, this.activeCommittedFrames);
    const maxCutFr = Math.max(10, tEnc - Math.round(this.config.keepContextMs / 80));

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
    if (bestW === -1 && commSpans.length >= 2) bestW = Math.floor(commSpans.length / 2);
    if (bestW < 0) return;

    const cutTokIdx = commSpans[bestW].endIdx;
    const droppedText = this.engine.tokenizer.decode(this.activeCommittedIds.slice(0, cutTokIdx)).trim();
    if (droppedText) this.archivedSegments.push(droppedText);

    const endFr = commSpans[bestW].endFrame;
    const nextStartFr = commSpans[bestW + 1].startFrame;
    const cutFr = Math.max(1, Math.min(nextStartFr - 1, Math.round(0.5 * (endFr + nextStartFr))));
    const cutSamples = Math.min(this.pcmLen - 1600, Math.round(cutFr * 0.08 * SAMPLE_RATE));
    if (cutSamples <= 0) return;

    this.pcmBuf.copyWithin(0, cutSamples, this.pcmLen);
    this.pcmLen -= cutSamples;
    this.windowOriginSamples += cutSamples;
    this.activeCommittedIds = this.activeCommittedIds.slice(cutTokIdx);
    this.activeCommittedFrames = this.activeCommittedFrames.slice(cutTokIdx).map((f) => Math.max(0, f - cutFr));
    this.passHistory = [{ windowAudioMs: (this.pcmLen / SAMPLE_RATE) * 1000, ids: this.activeCommittedIds.slice() }];
    this.trimCount++;
  }

  private recordPass(
    res: { totalMs: number; decodeMs: number; ttftMs: number; tokensPerSec: number; tokenIds: readonly number[] },
    isBackgroundOrFinal: boolean,
  ): void {
    this.passes++;
    this.lastPassMs = res.totalMs;
    this.lastTtftMs = res.ttftMs;
    this.lastTokensPerSec = res.tokensPerSec;
    this.totalComputeMs += res.totalMs;
    this.totalDecodeMs += res.decodeMs;
    this.totalTokens += res.tokenIds.length + 1;
    if (res.totalMs > this.maxPassMs) this.maxPassMs = res.totalMs;
    if (!isBackgroundOrFinal && res.totalMs > this.config.hopMs) this.realtimeMisses++;
  }

  private appendCommittedWords(
    ids: readonly number[],
    tokenFrames: readonly number[] | undefined,
    fromIdx: number,
    toIdx: number,
    passComputeMs: number,
  ): void {
    if (toIdx <= fromIdx) return;
    const originSec = this.windowOriginSamples / SAMPLE_RATE;
    const streamNowMs = (this.totalIngestedSamples / SAMPLE_RATE) * 1000;
    const spans = this.engine.tokenizer.splitWordSpans(ids.slice(fromIdx, toIdx), tokenFrames ? tokenFrames.slice(fromIdx, toIdx) : null);
    for (const sp of spans) {
      const startSec = +(originSec + sp.startFrame * 0.08).toFixed(3);
      const endSec = +(originSec + (sp.endFrame + 1) * 0.08).toFixed(3);
      this.wordLatencySumMs += Math.max(0, streamNowMs - endSec * 1000) + passComputeMs;
      this.wordLatencyCount++;
      this.committedWords.push({
        text: sp.text,
        startSec,
        endSec,
        startTokenIndex: fromIdx + sp.startIdx,
        endTokenIndex: fromIdx + sp.endIdx,
      });
    }
  }

  private snapshotStats(): SessionStats {
    const totalAudioMs = (this.totalIngestedSamples / SAMPLE_RATE) * 1000;
    const avgTps = this.totalDecodeMs > 0 ? this.totalTokens / (this.totalDecodeMs / 1000) : this.lastTokensPerSec;
    return {
      passes: this.passes,
      frontloadedPasses: this.frontloadedPasses,
      frontloadedMs: +this.frontloadedMs.toFixed(1),
      finalizeMs: +this.finalizeMs.toFixed(1),
      lastPassMs: +this.lastPassMs.toFixed(1),
      lastTtftMs: +this.lastTtftMs.toFixed(1),
      avgWordLatencyMs: this.wordLatencyCount > 0 ? +(this.wordLatencySumMs / this.wordLatencyCount).toFixed(1) : 0,
      tokensPerSec: Math.round(avgTps),
      totalTokens: this.totalTokens,
      meanPassMs: this.passes > 0 ? +(this.totalComputeMs / this.passes).toFixed(1) : 0,
      maxPassMs: +this.maxPassMs.toFixed(1),
      activeWindowSec: +(this.pcmLen / SAMPLE_RATE).toFixed(2),
      totalAudioSec: +(this.totalIngestedSamples / SAMPLE_RATE).toFixed(2),
      trimCount: this.trimCount,
      cpuPercent: totalAudioMs > 0 ? +((this.totalComputeMs / totalAudioMs) * 100).toFixed(1) : 0,
      realtimeMisses: this.realtimeMisses,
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
