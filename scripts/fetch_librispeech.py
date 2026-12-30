#!/usr/bin/env python3
"""
Reproduce the 24-clip LibriSpeech 16 kHz mono WAV benchmark & Vitest suite
under `data/librispeech/` (12 `test-clean` + 12 `test-other`, 158.1 s total).

Sources:
  - HuggingFace Datasets Server API: `openslr/librispeech_asr` (`clean`/`test` and `other`/`test`)

Prerequisites:
  - Python 3 (stdlib only, no pip packages required)
  - `ffmpeg` on PATH

Usage:
  python3 scripts/fetch_librispeech.py
"""
import json
import os
import subprocess
import urllib.request
import wave
from pathlib import Path

OUT_DIR = Path("data/librispeech")


def fetch_split(config: str, split: str, count: int, tag: str, offset: int = 0) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset=openslr/librispeech_asr&config={config}&split={split}"
        f"&offset={offset}&length={count * 2}"
    )
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = json.loads(resp.read())

    entries: list[dict] = []
    got = 0
    for r in data.get("rows", []):
        row = r["row"]
        audio = row.get("audio")
        text = (row.get("text") or "").strip()
        if not audio or not text:
            continue
        src = audio[0]["src"] if isinstance(audio, list) else audio.get("src")
        if not src:
            continue
        fname = f"{tag}_{got:02d}.wav"
        fpath = OUT_DIR / fname
        try:
            with urllib.request.urlopen(src, timeout=30) as audio_resp:
                raw_bytes = audio_resp.read()
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", "pipe:0",
                    "-ar", "16000", "-ac", "1", "-f", "wav",
                    str(fpath),
                ],
                input=raw_bytes,
                check=True,
            )
            with wave.open(str(fpath), "rb") as w:
                sr = w.getframerate()
                dur = w.getnframes() / sr
            if dur < 1.5 or dur > 28.0:
                fpath.unlink(missing_ok=True)
                continue
            entries.append({
                "id": f"{tag}_{got:02d}",
                "split": tag,
                "file": fname,
                "sr": sr,
                "dur": round(dur, 2),
                "text": text,
            })
            got += 1
            if got >= count:
                break
        except Exception as err:
            fpath.unlink(missing_ok=True)
            print(f"  [skip {fname}] {err}")
    return entries


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clean = fetch_split("clean", "test", 12, "clean", offset=0)
    other = fetch_split("other", "test", 12, "other", offset=0)
    manifest = clean + other
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_dur = sum(m["dur"] for m in manifest)
    print(f"Downloaded clean={len(clean)}, other={len(other)}, total={len(manifest)} clips ({total_dur:.1f}s) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
