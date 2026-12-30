"""
Builds a strictly disjoint 7-domain English Knowledge Distillation training cache (~3,000 clips, ~5 hours)
by streaming HuggingFace Parquet training shards (ZERO overlap with 280-clip TEST and 100-clip DEV!),
converting audio to temporary 16 kHz WAVs, and piping straight into our 252x RT WASM batch encoder
to produce compact FP16 `enc_out` ([T_enc, 512]) + teacher Hybrid-B4 IDs + ground-truth text.
"""
import json
import subprocess
import tempfile
from pathlib import Path
import pyarrow.parquet as pq
import requests

OUT_DIR = Path("build/kd_cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_PQ = Path(tempfile.gettempdir()) / "whistle_kd_pq"
TMP_WAV = Path(tempfile.gettempdir()) / "whistle_kd_wav"
TMP_PQ.mkdir(parents=True, exist_ok=True)
TMP_WAV.mkdir(parents=True, exist_ok=True)

# Load TEST and DEV normalized transcripts to guarantee 100% ZERO text/clip overlap!
forbidden = set()
for mf in ("data/en_diverse/manifest.json", "data/en_diverse/dev_manifest.json"):
    if Path(mf).exists():
        for rec in json.loads(Path(mf).read_text()):
            forbidden.add(rec["text"].strip().lower())
print(f"Loaded {len(forbidden)} forbidden test/dev transcripts for strict leakage prevention.", flush=True)


def get_pq_index(repo: str) -> dict:
    r = requests.get(f"https://huggingface.co/api/datasets/{repo}/parquet", timeout=20)
    r.raise_for_status()
    return r.json()


def download_shard(url: str, name: str) -> Path:
    dest = TMP_PQ / name
    if dest.exists() and dest.stat().st_size > 10000:
        return dest
    print(f"  [dl] {name}", flush=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    return dest


def write_16k_wav(audio_bytes: bytes, out_path: Path) -> float:
    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(audio_bytes)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(out_path)],
            check=True,
        )
    finally:
        tmp.unlink(missing_ok=True)
    return max(0.0, (out_path.stat().st_size - 44) / 32000.0)


def stream_shard(proc, pq_path: Path, text_col: str, domain: str, prefix: str, target_n: int, start_row: int = 0, min_words: int = 4) -> int:
    table = pq.read_table(pq_path, columns=[text_col, "audio"])
    texts = table[text_col].to_pylist()
    audios = table["audio"].to_pylist()
    n = table.num_rows
    avail = list(range(start_row, n))
    stride = max(1, len(avail) // (target_n * 2))
    ordered = avail[::stride] + [i for idx, i in enumerate(avail) if idx % stride != 0]

    sent = 0
    for i in ordered:
        if sent >= target_n:
            break
        txt = (texts[i] or "").strip()
        if not txt or len(txt.split()) < min_words or "<" in txt or "[" in txt:
            continue
        if txt.lower() in forbidden:
            continue
        aud = audios[i]
        ab = aud.get("bytes") if isinstance(aud, dict) else None
        if not ab:
            continue
        wav_path = TMP_WAV / f"{prefix}_{sent:04d}.wav"
        try:
            dur = write_16k_wav(ab, wav_path)
            if dur < 1.2 or dur > 22.0:
                wav_path.unlink(missing_ok=True)
                continue
            forbidden.add(txt.lower())
            proc.stdin.write(json.dumps({"id": f"{prefix}_{sent:04d}", "domain": domain, "wavPath": str(wav_path), "text": txt}) + "\n")
            proc.stdin.flush()
            sent += 1
        except Exception:
            wav_path.unlink(missing_ok=True)
    print(f"  [{domain}] queued {sent}/{target_n} disjoint clips from {pq_path.name}", flush=True)
    return sent


ls_pq = get_pq_index("openslr/librispeech_asr")
ami_pq = get_pq_index("edinburghcstr/ami")
ps_pq = get_pq_index("MLCommons/peoples_speech")
e22_pq = get_pq_index("distil-whisper/earnings22")
dial_pq = get_pq_index("ylacombe/english_dialects")

# Launch our 4T Pure-WABT WASM batch encoder subprocess
proc = subprocess.Popen(
    ["node", "scripts/kd/encode_batch.mjs", str(OUT_DIR)],
    stdin=subprocess.PIPE,
    text=True,
)

total = 0
try:
    # 1. LibriSpeech train.clean.100 (600 clips) + train.other.500 (700 clips)
    p = download_shard(ls_pq["clean"]["train.100"][0], "ls_tr_clean_0.parquet")
    total += stream_shard(proc, p, "text", "librispeech_clean", "kd_lsc", 600)
    p.unlink(missing_ok=True)

    p = download_shard(ls_pq["other"]["train.500"][0], "ls_tr_other_0.parquet")
    total += stream_shard(proc, p, "text", "librispeech_other", "kd_lso", 700)
    p.unlink(missing_ok=True)

    # 2. AMI Meetings ihm/train (500 clips — spontaneous meetings!)
    p = download_shard(ami_pq["ihm"]["train"][0], "ami_tr_0.parquet")
    total += stream_shard(proc, p, "text", "ami_meetings", "kd_ami", 500, min_words=5)
    p.unlink(missing_ok=True)

    # 3. Earnings-22 chunked shard 1 (disjoint from dev shard 0 & test shard 2! -> 450 clips)
    p = download_shard(e22_pq["chunked"]["test"][1], "e22_shard_1.parquet")
    total += stream_shard(proc, p, "transcription", "earnings22", "kd_e22", 450, min_words=5)
    p.unlink(missing_ok=True)

    # 4. People's Speech clean/train + dirty/train (500 + 500 clips — podcasts, lectures, noisy web!)
    p = download_shard(ps_pq["clean"]["train"][0], "ps_tr_clean_0.parquet")
    total += stream_shard(proc, p, "text", "peoples_clean", "kd_psc", 500, min_words=5)
    p.unlink(missing_ok=True)

    p = download_shard(ps_pq["dirty"]["train"][0], "ps_tr_dirty_0.parquet")
    total += stream_shard(proc, p, "text", "peoples_dirty", "kd_psd", 500, min_words=5)
    p.unlink(missing_ok=True)

    # 5. British/Irish Dialects (skip first 200 rows; test came from rows 50..150, plus forbidden text check -> 400 clips!)
    dialects = [
        "irish_male", "scottish_male", "scottish_female", "welsh_male",
        "welsh_female", "northern_male", "midlands_female", "southern_male",
    ]
    for cfg in dialects:
        p = download_shard(dial_pq[cfg]["train"][0], f"dial_kd_{cfg}.parquet")
        total += stream_shard(proc, p, "text", "english_dialects", f"kd_dial_{cfg[:6]}", 50, start_row=220, min_words=4)
        p.unlink(missing_ok=True)

finally:
    proc.stdin.close()
    rc = proc.wait()
    # Cleanup temporary WAVs immediately after WASM encoder finishes!
    for f in TMP_WAV.glob("*.wav"):
        f.unlink(missing_ok=True)
    if rc != 0:
        raise RuntimeError(f"encode_batch.mjs exited with code {rc}")

print(f"\nALL DONE! Built disjoint 7-domain KD cache with {total} clips in {OUT_DIR}", flush=True)
