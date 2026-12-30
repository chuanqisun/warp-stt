import json
import os
import subprocess
import tempfile
from pathlib import Path
import pyarrow.parquet as pq
import requests

OUT_DIR = Path("data/en_diverse")
TEST_DIR = OUT_DIR / "test_wavs"
DEV_DIR = OUT_DIR / "dev_wavs"
TMP_DIR = Path(tempfile.gettempdir()) / "whistle_parquet_cache"
for d in (TEST_DIR, DEV_DIR, TMP_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Clean any prior test/dev wavs
for d in (TEST_DIR, DEV_DIR):
    for f in d.glob("*.wav"):
        f.unlink()


def download_parquet(url: str, name: str) -> Path:
    dest = TMP_DIR / name
    if dest.exists() and dest.stat().st_size > 10000:
        return dest
    print(f"  [dl] {name} <- {url}", flush=True)
    with requests.get(url, stream=True, timeout=60) as r:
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
        if tmp.exists():
            tmp.unlink()
    sz = out_path.stat().st_size
    return max(0.0, (sz - 44) / 32000.0)


def extract_from_parquet(
    pq_path: Path,
    text_col: str,
    domain: str,
    wav_dir: Path,
    prefix: str,
    target_n: int,
    min_words: int = 5,
    max_dur: float = 24.0,
    min_dur: float = 1.8,
    skip_rows: int = 0,
    extra_meta: dict | None = None,
    collect_extra_texts: list[str] | None = None,
) -> list[dict]:
    table = pq.read_table(pq_path, columns=[text_col, "audio"])
    n_rows = table.num_rows
    texts = table[text_col].to_pylist()
    audios = table["audio"].to_pylist()

    if collect_extra_texts is not None:
        for t in texts:
            if t and isinstance(t, str) and len(t.strip()) > 5:
                collect_extra_texts.append(t.strip())

    # Spread sampling evenly across the shard for speaker/topic diversity
    avail = list(range(skip_rows, n_rows))
    stride = max(1, len(avail) // (target_n * 3))
    ordered = avail[::stride] + [i for idx, i in enumerate(avail) if idx % stride != 0]

    out = []
    used_texts = set()
    for i in ordered:
        if len(out) >= target_n:
            break
        txt = (texts[i] or "").strip()
        if not txt or len(txt.split()) < min_words or "<" in txt or "[" in txt:
            continue
        norm_key = txt.lower()
        if norm_key in used_texts:
            continue
        aud = audios[i]
        ab = aud.get("bytes") if isinstance(aud, dict) else None
        if not ab:
            continue
        wav_path = wav_dir / f"{prefix}_{len(out):02d}.wav"
        try:
            dur = write_16k_wav(ab, wav_path)
            if dur < min_dur or dur > max_dur:
                wav_path.unlink(missing_ok=True)
                continue
            used_texts.add(norm_key)
            rec = {
                "id": f"{prefix}_{len(out):02d}",
                "domain": domain,
                "file": str(wav_path.relative_to(OUT_DIR)),
                "dur": round(dur, 3),
                "text": txt,
            }
            if extra_meta:
                rec.update(extra_meta)
            out.append(rec)
        except Exception:
            wav_path.unlink(missing_ok=True)
    tot_s = sum(r["dur"] for r in out)
    print(f"  [{domain}{':' + extra_meta['subdialect'] if extra_meta and 'subdialect' in extra_meta else ''}] {len(out)}/{target_n} clips ({tot_s:.1f}s) from {n_rows} rows", flush=True)
    return out


def get_parquet_urls(repo: str) -> dict:
    r = requests.get(f"https://huggingface.co/api/datasets/{repo}/parquet", timeout=20)
    r.raise_for_status()
    return r.json()


print("=== Fetching Parquet index metadata ===", flush=True)
ls_pq = get_parquet_urls("openslr/librispeech_asr")
e22_pq = get_parquet_urls("distil-whisper/earnings22")
ps_pq = get_parquet_urls("MLCommons/peoples_speech")
ami_pq = get_parquet_urls("edinburghcstr/ami")
dial_pq = get_parquet_urls("ylacombe/english_dialects")

test_manifest = []
dev_manifest = []
en_corpus_texts = []

print("\n=== 1. LibriSpeech test-clean & test-other (40 + 40 test, 20 + 20 dev) ===", flush=True)
p_lsc = download_parquet(ls_pq["clean"]["test"][0], "ls_clean_test_0.parquet")
test_manifest += extract_from_parquet(p_lsc, "text", "librispeech_clean", TEST_DIR, "ls_clean", 40)
p_lso = download_parquet(ls_pq["other"]["test"][0], "ls_other_test_0.parquet")
test_manifest += extract_from_parquet(p_lso, "text", "librispeech_other", TEST_DIR, "ls_other", 40)

p_lsdc = download_parquet(ls_pq["clean"]["validation"][0], "ls_clean_val_0.parquet")
dev_manifest += extract_from_parquet(p_lsdc, "text", "ls_dev_clean", DEV_DIR, "dev_lsc", 20, collect_extra_texts=en_corpus_texts)
p_lsdo = download_parquet(ls_pq["other"]["validation"][0], "ls_other_val_0.parquet")
dev_manifest += extract_from_parquet(p_lsdo, "text", "ls_dev_other", DEV_DIR, "dev_lso", 20, collect_extra_texts=en_corpus_texts)

print("\n=== 2. AMI Meetings ihm (spontaneous multi-speaker meetings: 40 test, 20 dev) ===", flush=True)
p_ami_t = download_parquet(ami_pq["ihm"]["test"][0], "ami_ihm_test_0.parquet")
test_manifest += extract_from_parquet(p_ami_t, "text", "ami_meetings", TEST_DIR, "ami_ihm", 40, min_words=6)
p_ami_v = download_parquet(ami_pq["ihm"]["validation"][0], "ami_ihm_val_0.parquet")
dev_manifest += extract_from_parquet(p_ami_v, "text", "ami_dev", DEV_DIR, "dev_ami", 20, min_words=6, collect_extra_texts=en_corpus_texts)

print("\n=== 3. Earnings-22 (real corporate financial calls: 40 test, shard 0 -> dev corpus, shard 2 -> test) ===", flush=True)
p_e22_t = download_parquet(e22_pq["chunked"]["test"][min(2, len(e22_pq["chunked"]["test"]) - 1)], "e22_test_2.parquet")
test_manifest += extract_from_parquet(p_e22_t, "transcription", "earnings22", TEST_DIR, "earn22", 40, min_words=6)
p_e22_d = download_parquet(e22_pq["chunked"]["test"][0], "e22_test_0.parquet")
dev_manifest += extract_from_parquet(p_e22_d, "transcription", "earnings22_dev", DEV_DIR, "dev_e22", 20, min_words=6, collect_extra_texts=en_corpus_texts)

print("\n=== 4. People's Speech clean & dirty (podcasts/lectures/noisy web: 40 + 40 test, 20 dev) ===", flush=True)
p_psc = download_parquet(ps_pq["clean"]["test"][0], "ps_clean_test_0.parquet")
test_manifest += extract_from_parquet(p_psc, "text", "peoples_clean", TEST_DIR, "ps_clean", 40, min_words=6)
p_psd = download_parquet(ps_pq["dirty"]["test"][0], "ps_dirty_test_0.parquet")
test_manifest += extract_from_parquet(p_psd, "text", "peoples_dirty", TEST_DIR, "ps_dirty", 40, min_words=6)
p_psv = download_parquet(ps_pq["validation"]["validation"][0], "ps_val_0.parquet")
dev_manifest += extract_from_parquet(p_psv, "text", "ps_dev", DEV_DIR, "dev_ps", 20, min_words=6, collect_extra_texts=en_corpus_texts)

print("\n=== 5. British & Irish English Dialects (8 accents x 5 = 40 test) ===", flush=True)
dialects = [
    "irish_male", "scottish_male", "scottish_female", "welsh_male",
    "welsh_female", "northern_male", "midlands_female", "southern_male",
]
for cfg in dialects:
    p_d = download_parquet(dial_pq[cfg]["train"][0], f"dial_{cfg}_0.parquet")
    test_manifest += extract_from_parquet(
        p_d, "text", "english_dialects", TEST_DIR, f"dial_{cfg[:6]}", 5,
        min_words=5, extra_meta={"subdialect": cfg},
    )

# Also add FLEURS en_us train+dev text to disjoint calibration corpus
for sp in ("train", "dev"):
    try:
        r = requests.get(f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/en_us/{sp}.tsv", timeout=15)
        if r.ok:
            for line in r.text.splitlines():
                cols = line.split("\t")
                if len(cols) > 2 and cols[2].strip():
                    en_corpus_texts.append(cols[2].strip())
    except Exception:
        pass

(OUT_DIR / "manifest.json").write_text(json.dumps(test_manifest, indent=2))
(OUT_DIR / "dev_manifest.json").write_text(json.dumps(dev_manifest, indent=2))
(OUT_DIR / "en_corpus.txt").write_text("\n".join(en_corpus_texts))

tot_test_s = sum(r["dur"] for r in test_manifest)
tot_test_w = sum(len(r["text"].split()) for r in test_manifest)
tot_dev_s = sum(r["dur"] for r in dev_manifest)
print(f"\nDONE! TEST={len(test_manifest)} clips ({tot_test_s/60:.1f} min, ~{tot_test_w} words across 7 domains)")
print(f"      DEV ={len(dev_manifest)} clips ({tot_dev_s/60:.1f} min across 5 domains)")
print(f"      CORPUS={len(en_corpus_texts)} disjoint English calibration sentences")
