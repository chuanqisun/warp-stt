import { afterEach, describe, expect, it } from "vitest";
import { Microphone, Recorder, STT_SAMPLE_RATE, computeRms, decodeWav, downmixToMono, encodeWav, resamplePcm } from "../src/audio.js";
import { computeWhistleGain } from "../src/engine.js";

describe("warp-stt/audio", () => {
  it("roundtrips 16-bit PCM WAV accurately", () => {
    const n = 1600;
    const pcm = new Float32Array(n);
    for (let i = 0; i < n; i++) pcm[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / STT_SAMPLE_RATE);

    const wav = encodeWav(pcm, STT_SAMPLE_RATE);
    expect(wav.byteLength).toBe(44 + n * 2);

    const decoded = decodeWav(wav);
    expect(decoded.sampleRate).toBe(STT_SAMPLE_RATE);
    expect(decoded.channels).toBe(1);
    expect(decoded.pcm.length).toBe(n);

    let maxErr = 0;
    for (let i = 0; i < n; i++) maxErr = Math.max(maxErr, Math.abs(decoded.pcm[i] - pcm[i]));
    expect(maxErr).toBeLessThan(1e-4);
  });

  it("resamples 48 kHz sine wave to 16 kHz preserving frequency and amplitude", () => {
    const srcRate = 48_000;
    const dur = 0.2;
    const src = new Float32Array(Math.round(srcRate * dur));
    for (let i = 0; i < src.length; i++) src[i] = 0.8 * Math.sin((2 * Math.PI * 500 * i) / srcRate);

    const dst = resamplePcm(src, srcRate, STT_SAMPLE_RATE);
    expect(dst.length).toBe(Math.round(STT_SAMPLE_RATE * dur));

    let maxErr = 0;
    for (let i = 100; i < dst.length - 100; i++) {
      maxErr = Math.max(maxErr, Math.abs(dst[i] - 0.8 * Math.sin((2 * Math.PI * 500 * i) / STT_SAMPLE_RATE)));
    }
    expect(maxErr).toBeLessThan(0.02);
  });

  it("downmixes stereo channels to mono and computes RMS & Whistle p99 gain", () => {
    const mono = downmixToMono([new Float32Array(1600).fill(0.4), new Float32Array(1600).fill(0.0)]);
    expect(computeRms(mono)).toBeCloseTo(0.2, 4);
    expect(computeWhistleGain(mono)).toBeCloseTo(0.5, 4);
  });
});

interface MockWorkletPort {
  onmessage: ((e: MessageEvent<{ type?: string; pcm?: Float32Array }>) => void) | null;
  postMessage: (msg: unknown) => void;
}

interface MockWorkletNodeInstance {
  port: MockWorkletPort;
  connectedTo: unknown[];
  disconnected: boolean;
  connect: (dest: unknown) => void;
  disconnect: () => void;
}

interface MockAudioContextHandle {
  ctx: AudioContext;
  addModuleCalls: string[];
  resumeCalls: number;
  closeCalls: number;
  setState: (next: AudioContextState | "interrupted") => void;
  stateChangeListenerCount: () => number;
}

function createMockAudioContext(
  events: string[],
  options: { sampleRate?: number; initialState?: AudioContextState | "interrupted"; failBlobUrl?: boolean; label?: string } = {},
): MockAudioContextHandle {
  const label = options.label ?? "ctx";
  let state: AudioContextState | "interrupted" = options.initialState ?? "running";
  const addModuleCalls: string[] = [];
  let resumeCalls = 0;
  let closeCalls = 0;
  const listeners = new Set<() => void>();

  const ctx = {
    sampleRate: options.sampleRate ?? 48_000,
    get state() {
      return state;
    },
    destination: { label: `${label}:destination` },
    resume: async () => {
      resumeCalls++;
      events.push(`${label}.resume`);
      if (state !== "closed") state = "running";
    },
    close: async () => {
      closeCalls++;
      state = "closed";
      events.push(`${label}.close`);
    },
    addEventListener: (type: string, fn: () => void) => {
      if (type === "statechange") listeners.add(fn);
    },
    removeEventListener: (type: string, fn: () => void) => {
      if (type === "statechange") listeners.delete(fn);
    },
    audioWorklet: {
      addModule: async (url: string) => {
        addModuleCalls.push(url);
        events.push(`${label}.addModule`);
        if (options.failBlobUrl && url.startsWith("blob:")) {
          throw new Error("WebKit rejected blob worklet URL");
        }
      },
    },
    createMediaStreamSource: (stream: unknown) => ({
      context: ctx,
      stream,
      connect: () => {},
      disconnect: () => {
        events.push(`${label}.mediaStreamSource.disconnect`);
      },
    }),
    createGain: () => ({
      gain: { value: 1 },
      connect: () => {},
      disconnect: () => {
        events.push(`${label}.gain.disconnect`);
      },
    }),
  } as unknown as AudioContext;

  return {
    ctx,
    addModuleCalls,
    get resumeCalls() {
      return resumeCalls;
    },
    get closeCalls() {
      return closeCalls;
    },
    setState(next: AudioContextState) {
      state = next;
      for (const fn of [...listeners]) fn();
    },
    stateChangeListenerCount: () => listeners.size,
  };
}

function createMockStream(events: string[], label = "stream"): { stream: MediaStream; stopCount: () => number } {
  let stops = 0;
  const track = {
    stop: () => {
      stops++;
      events.push(`${label}.track.stop`);
    },
  };
  return {
    stream: {
      getTracks: () => [track],
    } as unknown as MediaStream,
    stopCount: () => stops,
  };
}

interface MockBrowserEnv {
  events: string[];
  createdContexts: MockAudioContextHandle[];
  createdWorklets: MockWorkletNodeInstance[];
  getUserMediaCalls: number;
  setAudioSession: (initialType: string, opts?: { readOnly?: boolean }) => { getType: () => string; setTypeExternal: (next: string) => void };
  setGetUserMedia: (impl: () => Promise<MediaStream>) => void;
  restore: () => void;
}

function setupMockBrowserEnv(): MockBrowserEnv {
  const g = globalThis as Record<string, unknown>;
  const nav = globalThis.navigator as Navigator & { mediaDevices?: unknown; audioSession?: unknown };

  const hadAudioContext = "AudioContext" in g;
  const prevAudioContext = g.AudioContext;
  const hadWorkletNode = "AudioWorkletNode" in g;
  const prevWorkletNode = g.AudioWorkletNode;
  const prevCreateUrl = URL.createObjectURL;
  const prevRevokeUrl = URL.revokeObjectURL;

  const prevMediaDevicesDesc = Object.getOwnPropertyDescriptor(nav, "mediaDevices");
  const prevAudioSessionDesc = Object.getOwnPropertyDescriptor(nav, "audioSession");

  const events: string[] = [];
  const createdContexts: MockAudioContextHandle[] = [];
  const createdWorklets: MockWorkletNodeInstance[] = [];
  let getUserMediaCalls = 0;
  let customGetUserMedia: (() => Promise<MediaStream>) | null = null;

  class MockAudioContextCtor {
    constructor() {
      const handle = createMockAudioContext(events, { label: `ctx${createdContexts.length + 1}` });
      createdContexts.push(handle);
      return handle.ctx as unknown as MockAudioContextCtor;
    }
  }

  class MockAudioWorkletNode {
    port: MockWorkletPort = {
      onmessage: null,
      postMessage: (msg: unknown) => {
        events.push(`worklet.postMessage:${(msg as { type?: string })?.type ?? "unknown"}`);
      },
    };
    connectedTo: unknown[] = [];
    disconnected = false;
    constructor() {
      createdWorklets.push(this);
    }
    connect(dest: unknown) {
      this.connectedTo.push(dest);
    }
    disconnect() {
      this.disconnected = true;
    }
  }

  g.AudioContext = MockAudioContextCtor;
  g.AudioWorkletNode = MockAudioWorkletNode;
  URL.createObjectURL = () => "blob:mock-stt-worklet";
  URL.revokeObjectURL = () => {};

  Object.defineProperty(nav, "mediaDevices", {
    configurable: true,
    writable: true,
    value: {
      getUserMedia: async () => {
        getUserMediaCalls++;
        events.push("getUserMedia");
        if (customGetUserMedia) return customGetUserMedia();
        return createMockStream(events, `gum${getUserMediaCalls}`).stream;
      },
    },
  });

  const restoreProp = (target: object, key: string, desc: PropertyDescriptor | undefined) => {
    if (desc) Object.defineProperty(target, key, desc);
    else delete (target as Record<string, unknown>)[key];
  };

  return {
    events,
    createdContexts,
    createdWorklets,
    get getUserMediaCalls() {
      return getUserMediaCalls;
    },
    setAudioSession(initialType: string, opts: { readOnly?: boolean } = {}) {
      let current = initialType;
      const session = {
        get type() {
          return current;
        },
        set type(next: string) {
          if (opts.readOnly) throw new TypeError("audioSession.type is read-only");
          current = next;
          events.push(`audioSession:${next}`);
        },
      };
      Object.defineProperty(nav, "audioSession", {
        configurable: true,
        writable: true,
        value: session,
      });
      return {
        getType: () => current,
        setTypeExternal: (next: string) => {
          current = next;
        },
      };
    },
    setGetUserMedia(impl) {
      customGetUserMedia = impl;
    },
    restore() {
      if (hadAudioContext) g.AudioContext = prevAudioContext;
      else delete g.AudioContext;
      if (hadWorkletNode) g.AudioWorkletNode = prevWorkletNode;
      else delete g.AudioWorkletNode;
      URL.createObjectURL = prevCreateUrl;
      URL.revokeObjectURL = prevRevokeUrl;
      restoreProp(nav, "mediaDevices", prevMediaDevicesDesc);
      restoreProp(nav, "audioSession", prevAudioSessionDesc);
    },
  };
}

describe("Microphone (iOS audioSession, eigen composability & full-duplex)", () => {
  let env: MockBrowserEnv | null = null;

  afterEach(() => {
    env?.restore();
    env = null;
  });

  it("leaves navigator.audioSession.type untouched when 'auto' or 'play-and-record'", async () => {
    env = setupMockBrowserEnv();

    for (const initial of ["auto", "play-and-record"]) {
      env.events.length = 0;
      const session = env.setAudioSession(initial);
      const mic = new Microphone();
      await mic.start({ onChunk: () => {} });
      expect(session.getType()).toBe(initial);
      expect(env.events.filter((e) => e.startsWith("audioSession:"))).toEqual([]);
      await mic.stop();
      expect(session.getType()).toBe(initial);
      expect(env.events.filter((e) => e.startsWith("audioSession:"))).toEqual([]);
    }
  });

  it("promotes output-only audioSession categories before getUserMedia and restores after track.stop + ctx.close", async () => {
    env = setupMockBrowserEnv();

    for (const initial of ["playback", "ambient"]) {
      env.events.length = 0;
      const session = env.setAudioSession(initial);
      const mic = new Microphone();

      await mic.start({ onChunk: () => {} });
      expect(session.getType()).toBe("play-and-record");
      const promoteIdx = env.events.indexOf("audioSession:play-and-record");
      const gumIdx = env.events.indexOf("getUserMedia");
      expect(promoteIdx).toBeGreaterThanOrEqual(0);
      expect(promoteIdx).toBeLessThan(gumIdx);

      await mic.stop();
      expect(session.getType()).toBe(initial);

      const trackStopIdx = env.events.findIndex((e) => e.endsWith(".track.stop"));
      const ctxCloseIdx = env.events.findIndex((e) => e.endsWith(".close"));
      const restoreIdx = env.events.lastIndexOf(`audioSession:${initial}`);
      expect(trackStopIdx).toBeGreaterThan(gumIdx);
      expect(ctxCloseIdx).toBeGreaterThan(trackStopIdx);
      expect(restoreIdx).toBeGreaterThan(ctxCloseIdx);
    }
  });

  it("rolls back promoted audioSession cleanly when getUserMedia rejects", async () => {
    env = setupMockBrowserEnv();
    const session = env.setAudioSession("playback");
    env.setGetUserMedia(async () => {
      throw new Error("Permission denied");
    });

    const mic = new Microphone();
    await expect(mic.start({ onChunk: () => {} })).rejects.toThrow("Permission denied");
    expect(mic.active).toBe(false);
    expect(mic.context).toBeNull();
    expect(session.getType()).toBe("playback");
    expect(env.createdContexts[0].closeCalls).toBe(1);
  });

  it("does not clobber explicit app-level audioSession changes made while recording", async () => {
    env = setupMockBrowserEnv();
    const session = env.setAudioSession("playback");

    const mic = new Microphone();
    await mic.start({ onChunk: () => {} });
    expect(session.getType()).toBe("play-and-record");

    session.setTypeExternal("auto");
    await mic.stop();
    expect(session.getType()).toBe("auto");
  });

  it("handles read-only audioSession.type without failing capture", async () => {
    env = setupMockBrowserEnv();
    const session = env.setAudioSession("playback", { readOnly: true });

    const mic = new Microphone();
    await mic.start({ onChunk: () => {} });
    expect(mic.active).toBe(true);
    expect(session.getType()).toBe("playback");
    await mic.stop();
    expect(session.getType()).toBe("playback");
  });

  it("refcounts overlapping Microphone instances and restores audioSession only when all stop", async () => {
    env = setupMockBrowserEnv();
    const session = env.setAudioSession("playback");

    const mic1 = new Microphone();
    const mic2 = new Microphone();

    await mic1.start({ onChunk: () => {} });
    expect(session.getType()).toBe("play-and-record");

    await mic2.start({ onChunk: () => {} });
    expect(session.getType()).toBe("play-and-record");

    await mic1.stop();
    expect(session.getType()).toBe("play-and-record");

    await mic2.stop();
    expect(session.getType()).toBe("playback");
  });

  it("reuses a shared AudioContext across start/stop cycles without re-registering worklet or closing context", async () => {
    env = setupMockBrowserEnv();
    const shared = createMockAudioContext(env.events, { label: "shared", failBlobUrl: true });

    const mic = new Microphone({ audioContext: shared.ctx });
    expect(mic.context).toBeNull();

    await mic.start({ onChunk: () => {} });
    expect(mic.context).toBe(shared.ctx);
    expect(shared.addModuleCalls.length).toBe(2);
    expect(shared.addModuleCalls[0].startsWith("blob:")).toBe(true);
    expect(shared.addModuleCalls[1].startsWith("data:text/javascript;charset=utf-8,")).toBe(true);

    await mic.stop();
    expect(mic.context).toBeNull();
    expect(shared.closeCalls).toBe(0);
    expect(shared.stateChangeListenerCount()).toBe(0);

    await mic.start({ onChunk: () => {} });
    expect(shared.addModuleCalls.length).toBe(2);
    await mic.stop();
    expect(shared.closeCalls).toBe(0);
  });

  it("captures from a caller-owned MediaStream without calling getUserMedia, touching audioSession, or stopping tracks", async () => {
    env = setupMockBrowserEnv();
    const session = env.setAudioSession("playback");
    const external = createMockStream(env.events, "webrtc");

    const mic = new Microphone({ stream: external.stream });
    await mic.start({ onChunk: () => {} });

    expect(env.getUserMediaCalls).toBe(0);
    expect(session.getType()).toBe("playback");

    await mic.stop();
    expect(external.stopCount()).toBe(0);
    expect(session.getType()).toBe("playback");
  });

  it("taps a caller-owned AudioNode using source.context and disconnects only the worklet target on stop", async () => {
    env = setupMockBrowserEnv();
    const session = env.setAudioSession("playback");
    const appCtx = createMockAudioContext(env.events, { label: "app" });

    const connectedTargets: unknown[] = [];
    const disconnectedArgs: unknown[][] = [];
    const externalSource = {
      context: appCtx.ctx,
      connect: (dest: unknown) => {
        connectedTargets.push(dest);
      },
      disconnect: (...args: unknown[]) => {
        disconnectedArgs.push(args);
      },
    } as unknown as AudioNode;

    const mic = new Microphone({ source: externalSource });
    await mic.start({ onChunk: () => {} });

    expect(env.getUserMediaCalls).toBe(0);
    expect(session.getType()).toBe("playback");
    expect(mic.context).toBe(appCtx.ctx);
    expect(connectedTargets.length).toBe(1);
    const workletNode = connectedTargets[0];

    await mic.stop();
    expect(appCtx.closeCalls).toBe(0);
    expect(disconnectedArgs).toEqual([[workletNode]]);
    expect(session.getType()).toBe("playback");
  });

  it("supports soft mute via setMuted() / muted without stopping capture and resets muted on stop()", async () => {
    env = setupMockBrowserEnv();
    const chunks: Float32Array[] = [];
    const levels: number[] = [];

    const mic = new Microphone();
    await mic.start({
      onChunk: (pcm) => chunks.push(pcm),
      onLevel: (rms) => levels.push(rms),
    });

    const worklet = env.createdWorklets[0];
    const emit = (val: number) =>
      worklet.port.onmessage?.({ data: { type: "chunk", pcm: new Float32Array(1280).fill(val) } } as MessageEvent<{ type?: string; pcm?: Float32Array }>);

    emit(0.2);
    expect(chunks.length).toBe(1);
    expect(levels.length).toBe(1);

    mic.setMuted(true);
    expect(mic.muted).toBe(true);
    expect(mic.active).toBe(true);
    emit(0.4);
    expect(chunks.length).toBe(1);
    expect(levels.length).toBe(1);

    mic.muted = false;
    expect(mic.muted).toBe(false);
    emit(0.6);
    expect(chunks.length).toBe(2);
    expect(levels.length).toBe(2);

    mic.setMuted(true);
    await mic.stop();
    expect(mic.muted).toBe(false);
  });

  it("guards against concurrent start() calls and auto-resumes suspended AudioContext while active", async () => {
    env = setupMockBrowserEnv();
    const session = env.setAudioSession("playback");
    const shared = createMockAudioContext(env.events, { label: "shared" });

    let resolveStream!: (s: MediaStream) => void;
    env.setGetUserMedia(
      () =>
        new Promise<MediaStream>((resolve) => {
          resolveStream = resolve;
        }),
    );

    const mic = new Microphone({ audioContext: shared.ctx });
    const firstStart = mic.start({ onChunk: () => {} });
    await expect(mic.start({ onChunk: () => {} })).rejects.toThrow("Microphone is already active");

    resolveStream(createMockStream(env.events, "gum").stream);
    await firstStart;
    expect(mic.active).toBe(true);
    expect(session.getType()).toBe("play-and-record");

    shared.setState("suspended");
    expect(shared.resumeCalls).toBe(1);

    shared.setState("interrupted");
    expect(shared.resumeCalls).toBe(2);

    shared.setState("suspended");
    await mic.resume();
    expect(shared.ctx.state).toBe("running");

    const resumesBeforeStop = shared.resumeCalls;
    await mic.stop();
    expect(session.getType()).toBe("playback");

    shared.setState("suspended");
    expect(shared.resumeCalls).toBe(resumesBeforeStop);
  });

  it("streams 16 kHz PCM chunks as an AsyncIterable until stop(), respecting soft mute", async () => {
    env = setupMockBrowserEnv();
    const mic = new Microphone();
    await mic.start();

    const worklet = env.createdWorklets[0];
    const emit = (val: number) =>
      worklet.port.onmessage?.({ data: { type: "chunk", pcm: new Float32Array(1280).fill(val) } } as MessageEvent<{ type?: string; pcm?: Float32Array }>);

    const collected: number[] = [];
    const reader = (async () => {
      for await (const chunk of mic) {
        collected.push(chunk[0]);
      }
    })();

    await Promise.resolve();
    emit(0.1);
    mic.setMuted(true);
    emit(0.2);
    mic.setMuted(false);
    emit(0.3);
    await mic.dispose();
    await reader;

    expect(collected.map((v) => Number(v.toFixed(2)))).toEqual([0.1, 0.3]);
  });

  it("forwards MicrophoneOptions cleanly through Recorder", async () => {
    env = setupMockBrowserEnv();
    const shared = createMockAudioContext(env.events, { label: "rec" });
    const recorder = new Recorder({ audioContext: shared.ctx });

    await recorder.start();
    expect(recorder.active).toBe(true);
    expect(recorder.context).toBe(shared.ctx);

    const worklet = env.createdWorklets[0];
    worklet.port.onmessage?.({ data: { type: "chunk", pcm: new Float32Array(1280).fill(0.25) } } as MessageEvent<{ type?: string; pcm?: Float32Array }>);

    const recorded = await recorder.stop();
    expect(recorded.pcm.length).toBe(1280);
    expect(recorded.durationSec).toBeCloseTo(1280 / STT_SAMPLE_RATE, 6);
    expect(shared.closeCalls).toBe(0);
  });
});
