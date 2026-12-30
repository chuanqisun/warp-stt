"""
English-Only Knowledge Distillation + Exact Hadamard CQ2/CQ4 QAT for Whistle!
Trains compact, faster English-only Student Decoders (e.g. 6L+1Engram, 4L+1Engram, 4L+0Engram)
from the 8L Multilingual Whistle Teacher on 3,600+ strictly disjoint 7-domain English clips,
preserving Layer-4 Head-4 AlignAtt monotonicity, and exports directly to compact `whistle-en-v2` `.cact`!
"""
import argparse
import json
import math
import re
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from whistle_torch import (
    CACT_MAGIC,
    WhistleDecoder,
    pack_cq_bytes,
    parse_cact,
)

CACT_EN_MAGIC = 0x05E12A85  # Compact English-only v2 archive magic


def parse_tokenizer_blob(blob: bytes) -> dict:
    n, pad, eos, bos, unk = struct.unpack_from("<5I", blob, 0)
    add_dummy = bool(blob[20])
    pieces, scores, types = [], [], []
    off = 24
    for _ in range(n):
        sc, tp, ln = struct.unpack_from("<fBH", blob, off)
        off += 7
        pieces.append(blob[off:off + ln].decode("utf-8", errors="replace"))
        scores.append(sc)
        types.append(tp)
        off += ln
    return dict(n=n, pad=pad, eos=eos, bos=bos, unk=unk, add_dummy=add_dummy, pieces=pieces, scores=scores, types=types)


def pack_pruned_tokenizer_blob(orig_tok: dict, keep_ids: list[int]) -> bytes:
    """Pack a compact SentencePiece tokenizer blob containing ONLY `keep_ids` + `<|en|>`."""
    sel = list(keep_ids) + [8192]
    buf = bytearray()
    buf += struct.pack("<5IB3x", len(sel), 0, 1, 2, 3, 1 if orig_tok["add_dummy"] else 0)
    for oid in sel:
        pb = orig_tok["pieces"][oid].encode("utf-8")
        buf += struct.pack("<fBH", orig_tok["scores"][oid], orig_tok["types"][oid], len(pb))
        buf += pb
    return bytes(buf)


def build_bpe_encoder(tok: dict, allowed_ids: set[int] | None = None):
    piece_to_id = {}
    byte_to_id = {}
    for i in range(8192):
        if allowed_ids is not None and i not in allowed_ids:
            continue
        if tok["types"][i] == 0:
            piece_to_id[tok["pieces"][i]] = i
        elif tok["types"][i] == 4:
            b = int(tok["pieces"][i][3:5], 16)
            byte_to_id[b] = i

    def encode(text: str) -> list[int]:
        norm = ("▁" if tok["add_dummy"] else "") + text.replace(" ", "▁")
        syms = []
        for ch in norm:
            if ch in piece_to_id:
                syms.append(ch)
            else:
                for b in ch.encode("utf-8"):
                    if b in byte_to_id:
                        syms.append(tok["pieces"][byte_to_id[b]])
        while len(syms) > 1:
            best_sc, best_i, best_m = -1e30, -1, ""
            for i in range(len(syms) - 1):
                m = syms[i] + syms[i + 1]
                tid = piece_to_id.get(m)
                if tid is not None and tok["scores"][tid] > best_sc:
                    best_sc, best_i, best_m = tok["scores"][tid], i, m
            if best_i == -1:
                break
            syms[best_i:best_i + 2] = [best_m]
        out = []
        for s in syms:
            tid = piece_to_id.get(s)
            if tid is not None:
                out.append(tid)
            elif s.startswith("<0x"):
                b = int(s[3:5], 16)
                out.append(byte_to_id.get(b, 3))
            else:
                out.append(3)
        return out

    return encode


def build_clean_english_vocab(tok: dict, corpus_counts: np.ndarray | None = None, target_v: int = 0) -> list[int]:
    """
    Prunes provably non-English/JSON/LLM-tool/non-ASCII tokens using ONLY external US+UK dictionaries
    + disjoint English corpus counts (preserves English quote-punct like `,"` `."` and all ASCII chars).
    """
    dict_words = set()
    for p in ("/usr/share/dict/american-english", "/usr/share/dict/british-english"):
        if Path(p).exists():
            for line in Path(p).read_text(encoding="utf-8", errors="ignore").splitlines():
                w = line.strip()
                if w and re.fullmatch(r"[a-zA-Z'-]+", w):
                    dict_words.add(w.lower())
    ng4 = set()
    for w in dict_words:
        for i in range(len(w) - 3):
            ng4.add(w[i:i + 4])

    must_keep = {0, 1, 2, 3}
    scored = []
    for i in range(4, 8192):
        tp = tok["types"][i]
        p = tok["pieces"][i]
        if tp == 3:
            continue  # drop LLM tool tags (<think>, <tools>, etc.)
        if tp == 4:
            b = int(p[3:5], 16)
            if 0x20 <= b <= 0x7E:
                must_keep.add(i)  # keep printable ASCII bytes
            continue
        clean = p.replace("▁", "")
        if any(ord(c) > 127 for c in clean):
            continue  # drop non-ASCII diacritics
        if re.search(r"[{}\[\]\\<>|`~^_=]", clean):
            continue  # drop JSON/code brackets & symbols
        if re.search(r'":|:"|","|\'\.","|":\[|\]"|->', clean):
            continue  # drop JSON delimiters while keeping normal English ," ." ?" !"
        if len(clean) <= 1 or re.fullmatch(r"▁?[a-zA-Z0-9.,?!;:'\"%-]{1,2}", p):
            must_keep.add(i)
            continue

        low = clean.lower()
        is_dict = low in dict_words
        is_sub = is_dict
        if not is_sub and re.fullmatch(r"[a-z]+", low) and len(low) >= 3:
            if len(low) == 3:
                if p.startswith("▁"):
                    is_sub = any(w.startswith(low) for w in dict_words)
                else:
                    is_sub = any(low in w for w in dict_words)
            elif low[:4] in ng4:
                if p.startswith("▁"):
                    is_sub = any(w.startswith(low) for w in dict_words)
                else:
                    is_sub = any(low in w for w in dict_words)
        elif not re.fullmatch(r"[a-z]+", low):
            is_sub = True  # numbers, contractions, etc.

        cnt = float(corpus_counts[i]) if corpus_counts is not None else 0.0
        if not is_sub and cnt == 0:
            continue  # strictly foreign word (Dutch/German/French/Spanish/Italian/Polish) with 0 English hits!

        score = math.log1p(cnt) * 10.0 + (15.0 if is_dict else (4.0 if is_sub else 0.0))
        scored.append((score, i))

    scored.sort(reverse=True)
    keep = list(must_keep)
    limit = target_v if target_v > 0 else 8192
    for _sc, tid in scored:
        if len(keep) >= limit:
            break
        keep.append(tid)
    # Keep exact multiple of 4 for SIMD LM-head alignment
    rem = len(keep) % 4
    if rem != 0:
        keep = keep[:-rem]
    keep.sort()
    return keep


def normalize_for_wer(s: str) -> str:
    s = s.lower().replace("\u2018", "'").replace("\u2019", "'")
    s = re.sub(r"(\w)-(\w)", r"\1 \2", s)
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"\b(uh|um|mm|hm|uhm)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def format_gt_for_asr(gt: str, teacher_text: str) -> str:
    """
    If teacher already matches ground-truth words exactly (ignoring case/punct), keep teacher's
    native casing & punctuation! Otherwise clean ALL-CAPS LibriSpeech/AMI into natural sentence case
    so English-only student learns the RIGHT words without losing natural capitalization.
    """
    if normalize_for_wer(gt) == normalize_for_wer(teacher_text) and teacher_text.strip():
        return teacher_text.strip()
    t = gt.strip()
    # Fix ALL-CAPS corpora (LibriSpeech / AMI) into natural sentence case
    alpha = [c for c in t if c.isalpha()]
    if alpha and sum(c.isupper() for c in alpha) / len(alpha) > 0.85:
        t = t.lower()
        t = re.sub(r"\bi\b", "I", t)
        t = re.sub(r"\bi'([a-z]+)\b", r"I'\1", t)
        if t:
            t = t[0].upper() + t[1:]
        if t and t[-1] not in ".?!":
            t += "."
    return t


def export_whistle_en_cact(
    orig_cact: dict,
    student: WhistleDecoder,
    orig_tok: dict,
    out_path: Path,
):
    """
    Export compact English-only `.cact` v2 archive (`magic = 0x05e12a85`) containing:
      - Exact frozen Encoder + Stem + Mel filterbank + HadaMLP perm tables from `orig_cact`
      - Distilled, QAT-quantized English-only Student Decoder (only active layers, active Engrams, pruned English `emb`!)
      - Pruned English SentencePiece tokenizer blob
      - Self-describing JSON architecture manifest (so WASM & TS engine load ANY student depth/engram/vocab cleanly!)
    """
    cb = orig_cact["cb"]
    cb2 = orig_cact["cb2"]
    cb4 = orig_cact["cb4"]
    raw = orig_cact["raw"]
    recs_orig = orig_cact["recs"]

    # Build new sequential tensor list: (name, dtype, shape, group, bits, bytes_payload)
    # dtype: 1=fp16, 2=fp32, 3=cq, 4=tokenizer, 5=json_manifest
    tensors: list[tuple[str, int, list[int], int, int, bytes]] = []

    def add_orig(name: str, idx: int):
        r = recs_orig[idx]
        tensors.append((name, r["dtype"], r["shape"], r["group"], r["bits"], raw[r["toff"]:r["toff"] + r["nbytes"]]))

    def add_fp16(name: str, t: torch.Tensor, sub_one: bool = False):
        arr = t.detach().float().cpu().numpy()
        if sub_one:
            arr = arr - 1.0
        b = arr.astype("<f2").tobytes()
        tensors.append((name, 1, list(arr.shape), 0, 0, b))

    def add_cq_mod(name: str, mod):
        b = mod.export_cq_bytes(cb2 if mod.bits == 2 else cb4)
        tensors.append((name, 3, list(mod.weight.shape), 128, mod.bits, b))

    def add_cq(name: str, w: torch.Tensor, bits: int):
        b = pack_cq_bytes(w, bits, cb2 if bits == 2 else cb4)
        tensors.append((name, 3, list(w.shape), 128, bits, b))

    def add_hada_mlp(prefix: str, hm):
        add_fp16(f"{prefix}.d1", hm.d1)
        add_fp16(f"{prefix}.d2", hm.d2)
        add_fp16(f"{prefix}.b2", hm.b2)
        add_fp16(f"{prefix}.d3", hm.d3)
        add_fp16(f"{prefix}.d4", hm.d4)
        add_fp16(f"{prefix}.w1a", hm.w1a)
        add_fp16(f"{prefix}.w1b", hm.w1b)
        add_fp16(f"{prefix}.w2a", hm.w2a)
        add_fp16(f"{prefix}.w2b", hm.w2b)
        add_fp16(f"{prefix}.w3a", hm.w3a)
        add_fp16(f"{prefix}.w3b", hm.w3b)
        add_fp16(f"{prefix}.cond_v", hm.cond_v)
        add_fp16(f"{prefix}.cond_u", hm.cond_u)

    # 0. Pruned English Tied Embedding / LM Head [V_en + 1, 512] CQ4
    add_cq_mod("dec.emb", student.emb)

    # 1. Shared permutation tables (p1, p2) + dec final norm
    add_orig("shared.p1", 226)
    add_orig("shared.p2", 227)
    add_fp16("dec.final_norm", student.final_norm, sub_one=True)

    # 2. Active Decoder Layers (each bundles self-attn, cross-attn + enc-side CK/CV, HadaMLP, and mHC!)
    num_dec = len(student.layers)
    a_pre = torch.stack([l.a_pre for l in student.layers])
    a_post = torch.stack([l.a_post for l in student.layers])
    a_res = torch.stack([l.a_res for l in student.layers])
    b_pre = torch.stack([l.b_pre for l in student.layers]).reshape(num_dec * 4)
    b_post = torch.stack([l.b_post for l in student.layers]).reshape(num_dec * 4)
    b_res = torch.stack([l.b_res for l in student.layers]).reshape(num_dec * 16)
    phi_pre = torch.cat([l.phi_pre.quant_weight() for l in student.layers], dim=0)
    phi_post = torch.cat([l.phi_post.quant_weight() for l in student.layers], dim=0)
    phi_res = torch.cat([l.phi_res.quant_weight() for l in student.layers], dim=0)

    add_fp16("dec.mhc.a_pre", a_pre)
    add_fp16("dec.mhc.a_post", a_post)
    add_fp16("dec.mhc.a_res", a_res)
    add_fp16("dec.mhc.b_pre", b_pre)
    add_fp16("dec.mhc.b_post", b_post)
    add_fp16("dec.mhc.b_res", b_res)
    add_cq("dec.mhc.phi_pre", phi_pre, 4)
    add_cq("dec.mhc.phi_post", phi_post, 4)
    add_cq("dec.mhc.phi_res", phi_res, 4)

    for li, lay in enumerate(student.layers):
        p = f"dec.l{li}"
        add_fp16(f"{p}.snorm", lay.snorm, sub_one=True)
        add_cq_mod(f"{p}.sq", lay.sq)
        add_cq_mod(f"{p}.sk", lay.sk)
        add_cq_mod(f"{p}.sv", lay.sv)
        add_fp16(f"{p}.qtaps", lay.qtaps)
        add_fp16(f"{p}.ktaps", lay.ktaps)
        add_fp16(f"{p}.vtaps", lay.vtaps)
        add_fp16(f"{p}.qnorm", lay.qnorm, sub_one=True)
        add_fp16(f"{p}.knorm", lay.knorm, sub_one=True)
        add_cq_mod(f"{p}.sg", lay.sg)
        add_cq_mod(f"{p}.so", lay.so)
        add_fp16(f"{p}.sonorm", lay.sonorm, sub_one=True)
        add_fp16(f"{p}.sgate", lay.sgate_logit.reshape(1))
        add_fp16(f"{p}.fnorm", lay.fnorm, sub_one=True)
        add_hada_mlp(f"{p}.hada", lay.hada)
        # Cross-attention + encoder-side CK/CV
        add_fp16(f"{p}.cnorm", lay.cnorm, sub_one=True)
        add_cq_mod(f"{p}.cq", lay.cq)
        add_cq_mod(f"{p}.ck", lay.ck_proj)
        add_cq_mod(f"{p}.cv", lay.cv_proj)
        add_cq_mod(f"{p}.cg", lay.cg)
        add_cq_mod(f"{p}.co", lay.co)
        add_fp16(f"{p}.cqnorm", lay.cqnorm, sub_one=True)
        add_fp16(f"{p}.cknorm", lay.cknorm, sub_one=True)
        add_fp16(f"{p}.conorm", lay.conorm, sub_one=True)
        add_fp16(f"{p}.cgate", lay.cgate_logit.reshape(1))

    # 3. Active Engram sites only!
    engram_site_order = sorted(int(k) for k in student.engrams.keys())
    for s_idx, site in enumerate(engram_site_order):
        eg = student.engrams[str(site)]
        if isinstance(eg.table, torch.nn.Parameter):
            add_cq(f"dec.engram{s_idx}.table", eg.table, 2)
        else:
            # Frozen table: copy bit-exact original CQ2 bytes directly!
            add_orig(f"dec.engram{s_idx}.table", eg.base_idx)
        add_cq_mod(f"dec.engram{s_idx}.key_proj", eg.key_proj)
        add_cq_mod(f"dec.engram{s_idx}.val_proj", eg.val_proj)
        add_fp16(f"dec.engram{s_idx}.taps", eg.taps)

    # 4. Frozen 8L Conformer Encoder + Stem + Mel Filterbank (copied byte-exact from orig_cact recs[318..679]!)
    enc_start_idx = len(tensors)
    for orig_idx in range(318, 680):
        add_orig(f"enc_orig_{orig_idx}", orig_idx)

    # 5. Pruned English Tokenizer blob
    keep_ids = student.vocab_keep_ids if student.vocab_keep_ids is not None else list(range(8192))
    tok_blob = pack_pruned_tokenizer_blob(orig_tok, keep_ids)
    tensors.append(("tokenizer", 4, [len(tok_blob)], 0, 0, tok_blob))

    # 6. JSON Architecture Manifest (self-describing!)
    align_local_idx = next((i for i, l in enumerate(student.layers) if l.orig_l == 4), num_dec // 2)
    engram_local_layers = []
    for s_idx, site in enumerate(engram_site_order):
        l_idx = next((i for i, l in enumerate(student.layers) if l.engram_slot == site), -1)
        engram_local_layers.append(l_idx)
    manifest = {
        "format": "whistle-en-v2",
        "encLayers": 8,
        "decLayers": num_dec,
        "decOrigLayers": [l.orig_l for l in student.layers],
        "decLaneIndices": [l.lane_idx for l in student.layers],
        "alignLayerIdx": align_local_idx,
        "engramSiteLayers": engram_local_layers,
        "vocabSize": len(keep_ids),
        "langEnLocalId": len(keep_ids),
        "origTokenIds": list(keep_ids) + [8192],
        "draftLayers": [0, num_dec - 1],
        "encStartTensorIdx": enc_start_idx,
        "tensorIndex": {name: i for i, (name, *_rest) in enumerate(tensors)},
    }
    mf_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    tensors.append(("manifest", 5, [len(mf_bytes)], 0, 0, mf_bytes))

    # Serialize binary archive (same 196-byte header + cb + 44-byte tensor records + 64-byte aligned payloads!)
    num_tensors = len(tensors)
    header = bytearray(196)
    struct.pack_into("<III", header, 0, CACT_EN_MAGIC, num_tensors, len(cb))
    struct.pack_into("<II", header, 16, num_dec, len(keep_ids) + 1)
    cb_bytes = cb.astype("<f4").tobytes()
    table_start = 196 + len(cb_bytes)
    payload_start = (table_start + num_tensors * 44 + 63) & ~63

    out = bytearray(payload_start)
    out[0:196] = header
    out[196:table_start] = cb_bytes

    cur_off = payload_start
    for i, (_name, dtype, shape, group, bits, payload) in enumerate(tensors):
        cur_off = (cur_off + 63) & ~63
        if len(out) < cur_off:
            out.extend(b"\x00" * (cur_off - len(out)))
        toff = cur_off
        out.extend(payload)
        cur_off += len(payload)
        rec_off = table_start + i * 44
        s4 = (shape + [0, 0, 0, 0])[:4]
        struct.pack_into("<BB2x4IQQII", out, rec_off, dtype, len(shape), s4[0], s4[1], s4[2], s4[3], toff, len(payload), group, bits)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(out))
    return len(out), manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--keep-layers", required=True, help="Comma-separated original decoder layers, e.g. 0,1,3,4,5,7")
    ap.add_argument("--engrams", default="7", help="Comma-separated orig layers keeping Engram (3,7 or 7 or empty)")
    ap.add_argument("--target-v", type=int, default=0, help="Target pruned vocab size (0 = natural strict English cutoff ~6736)")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ce-weight", type=float, default=0.10)
    ap.add_argument("--kl-weight", type=float, default=0.90)
    ap.add_argument("--kd-temp", type=float, default=1.5)
    ap.add_argument("--align-weight", type=float, default=0.15)
    ap.add_argument("--draft-weight", type=float, default=0.05, help="2L self-speculative early-exit KL weight (every 2nd step)")
    ap.add_argument("--train-emb", action="store_true", help="Unfreeze 6472x512 CQ4 embeddings (default: frozen to prevent rare-word forgetting!)")
    ap.add_argument("--freeze-cq-codes", action="store_true", help="Freeze 100k-hr 2-bit/4-bit CQ codes; train ONLY FP16 layers + CQ per-group FP16 scales!")
    ap.add_argument("--train-only-orig-layers", default="", help="Optional comma-separated orig layer indices to train (freeze all other layers! e.g. '5,7' or '3,4')")
    ap.add_argument("--cq-lr-mult", type=float, default=0.20, help="Relative LR multiplier for CQ2/CQ4 linear weights when not frozen")
    ap.add_argument("--l2-anchor", type=float, default=0.02, help="L2 anchor penalty toward pretrained W_init (prevents forgetting!)")
    ap.add_argument("--teacher-seq-only", action="store_true", help="Distill strictly on teacher's own fluent English trajectories (pure sequence-level + token-level KD)")
    ap.add_argument("--clean-hybrid-kd", action="store_true", help="Filter teacher early-EOS hallucinations; apply Pure-KL on clean teacher clips + corrective GT CE on genuine word-error clips (skipping digit/abbr style mismatches)")
    ap.add_argument("--train-engram-table", action="store_true", help="Unfreeze 73728x128 Engram tables (default: frozen for zero overfitting)")
    ap.add_argument("--qat-frac", type=float, default=0.70, help="Fraction of training with full QAT (after brief BF16 warmup + smooth ramp)")
    ap.add_argument("--qat-ramp", type=int, default=60, help="Smooth linear ramp steps from BF16 (0) to full CQ2/CQ4 QAT (1)")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cact = parse_cact("baseline/whistle.cact")
    tok_rec = cact["recs"][-1]
    orig_tok = parse_tokenizer_blob(cact["raw"][tok_rec["toff"]:tok_rec["toff"] + tok_rec["nbytes"]])

    # Load KD cache metadata + mmap FP16 encoder outputs
    cache_dir = Path("build/kd_cache")
    meta_lines = (cache_dir / "meta.jsonl").read_text().splitlines()
    metas = [json.loads(l) for l in meta_lines if l.strip()]
    enc_mm = np.memmap(cache_dir / "enc_fp16.bin", dtype=np.float16, mode="r")

    # Compute English token counts on disjoint training transcripts + en_corpus.txt
    full_encode = build_bpe_encoder(orig_tok)
    corpus_counts = np.zeros(8192, dtype=np.float64)
    for m in metas:
        for tid in m["teacherIds"]:
            if tid < 8192:
                corpus_counts[tid] += 1.0
    if Path("data/en_diverse/en_corpus.txt").exists():
        for line in Path("data/en_diverse/en_corpus.txt").read_text().splitlines()[:5000]:
            for tid in full_encode(line):
                if tid < 8192:
                    corpus_counts[tid] += 0.5

    keep_ids = build_clean_english_vocab(orig_tok, corpus_counts, target_v=args.target_v)
    orig_to_local = {oid: idx for idx, oid in enumerate(keep_ids)}
    lang_en_local = len(keep_ids)
    en_encode = build_bpe_encoder(orig_tok, allowed_ids=set(keep_ids))

    def word_edits_pair(a: str, b: str) -> tuple[int, int, int]:
        ra = normalize_for_wer(a).split()
        hb = normalize_for_wer(b).split()
        n, m = len(ra), len(hb)
        if n == 0:
            return m, 0, m
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            ndp = [i] + [0] * m
            for j in range(1, m + 1):
                ndp[j] = min(dp[j] + 1, ndp[j - 1] + 1, dp[j - 1] + (0 if ra[i - 1] == hb[j - 1] else 1))
            dp = ndp
        return dp[m], n, m

    # Build clean training examples (local token IDs + original token IDs for teacher!)
    examples = []
    n_corr = 0
    for m in metas:
        if m["tEnc"] < 8 or m["tEnc"] > 275:
            continue
        tgt_text = format_gt_for_asr(m["text"], m["teacherText"])
        eds, nw_gt, nw_tea = word_edits_pair(m["text"], m["teacherText"])
        tea_wer = eds / max(1, nw_gt)
        len_ratio = nw_tea / max(1, nw_gt)
        has_style_diff = bool(re.search(r"\d|\b(Mr|Mrs|Ms|Dr|St|Jr|Sr)\.", m["teacherText"]))
        use_ce = 1.0

        if args.clean_hybrid_kd:
            # 1) If teacher matched GT well (wer <= 0.15 & no early-EOS): Pure-KL on exact native teacherIds (ce=0 -> zero style conflict!)
            if tea_wer <= 0.15 and len_ratio >= 0.80 and m["teacherIds"] and all(tid in orig_to_local for tid in m["teacherIds"]):
                orig_seq = m["teacherIds"]
                use_ce = 0.0
            # 2) If teacher made genuine non-digit word errors or early-EOS'd (and GT isn't wildly mismatched >95%): supervise GT with CE + KL!
            elif (not has_style_diff) and 0.10 < tea_wer <= 0.95 and nw_gt >= 4:
                orig_seq = en_encode(tgt_text)
                use_ce = 1.0
                n_corr += 1
            else:
                continue  # skip digit/abbr formatting mismatches & teacher hallucinations
        elif args.teacher_seq_only:
            if len_ratio < 0.75 or tea_wer > 0.35:
                continue  # never imitate teacher early-EOS hallucinations!
            if m["teacherIds"] and all(tid in orig_to_local for tid in m["teacherIds"]):
                orig_seq = m["teacherIds"]
                use_ce = 0.0
            else:
                continue
        elif normalize_for_wer(m["text"]) == normalize_for_wer(m["teacherText"]) and all(tid in orig_to_local for tid in m["teacherIds"]):
            orig_seq = m["teacherIds"]
        else:
            orig_seq = en_encode(tgt_text)
        if not orig_seq or len(orig_seq) > 150:
            continue
        if not all(tid in orig_to_local for tid in orig_seq):
            orig_seq = en_encode(tgt_text)
            if not orig_seq or not all(tid in orig_to_local for tid in orig_seq):
                continue
        local_seq = [2, lang_en_local] + [orig_to_local[t] for t in orig_seq] + [1]
        teacher_seq = [2, 8192] + list(orig_seq) + [1]
        examples.append(dict(
            tEnc=m["tEnc"],
            encOff=m["encOffset"] // 2,  # float16 element offset
            local_seq=local_seq,
            teacher_seq=teacher_seq,
            domain=m["domain"],
            use_ce=use_ce,
        ))
    print(f"[{args.name}] Built {len(examples)} training examples (corrective_ce={n_corr}) | V_en={len(keep_ids)} (dropped {8192 - len(keep_ids)} non-English tokens)", flush=True)

    keep_layers = [int(x) for x in args.keep_layers.split(",") if x.strip()]
    engram_layers = [int(x) for x in args.engrams.split(",") if x.strip()]
    engram_map = {}
    for l in engram_layers:
        engram_map[l] = 0 if l == 3 else 1

    # Frozen 8L Multilingual Teacher Decoder (BF16 inference)
    teacher = WhistleDecoder(cact, keep_layers=[0, 1, 2, 3, 4, 5, 6, 7], engram_layer_map={3: 0, 7: 1}, freeze_engram_tables=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Trainable Compact English-Only Student Decoder
    student = WhistleDecoder(
        cact,
        keep_layers=keep_layers,
        engram_layer_map=engram_map,
        vocab_keep_ids=keep_ids,
        freeze_engram_tables=(not args.train_engram_table),
    )
    if not args.train_emb:
        student.emb.weight.requires_grad_(False)
    if args.train_only_orig_layers.strip():
        allow_orig = {int(x) for x in args.train_only_orig_layers.split(",") if x.strip()}
        for lay in student.layers:
            if lay.orig_l not in allow_orig:
                for p in lay.parameters():
                    p.requires_grad_(False)
    if args.freeze_cq_codes:
        student.freeze_cq_codes(include_emb=False)

    n_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(
        f"[{args.name}] Student: decLayers={keep_layers} engrams={engram_map} trainable={n_params/1e6:.2f}M "
        f"freeze_emb={not args.train_emb} freeze_cq_codes={args.freeze_cq_codes} l2_anchor={args.l2_anchor}",
        flush=True,
    )

    # Separate LR for FP16 adaptive layers (HadaMLP, mHC, norms, gates, CQ scales) vs CQ2/CQ4 full weights!
    fp16_params, cq_params = [], []
    init_snapshots = []
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        init_snapshots.append((p, p.detach().clone()))
        if any(tag in name for tag in (".sq.", ".sk.", ".sv.", ".sg.", ".so.", ".cq.", ".ck_proj.", ".cv_proj.", ".cg.", ".co.", ".key_proj.", ".val_proj.", ".phi_")) and name.endswith(".weight"):
            cq_params.append(p)
        else:
            fp16_params.append(p)
    param_groups = [{"params": fp16_params, "lr": args.lr, "weight_decay": 0.0, "base_lr": args.lr}]
    if cq_params:
        param_groups.append({"params": cq_params, "lr": args.lr * args.cq_lr_mult, "weight_decay": 0.0, "base_lr": args.lr * args.cq_lr_mult})
    opt = torch.optim.AdamW(param_groups)

    keep_ids_t = torch.tensor(keep_ids, dtype=torch.long)
    qat_full_step = max(1, int(args.steps * (1.0 - args.qat_frac)))
    qat_start = max(1, qat_full_step - args.qat_ramp)
    T_kd = args.kd_temp
    t0 = time.perf_counter()

    # Mildly domain-balanced sampling (1/sqrt(domain_count)) inside length buckets for minimal padding!
    dom_counts = {}
    for e in examples:
        dom_counts[e["domain"]] = dom_counts.get(e["domain"], 0) + 1
    ex_weights = np.array([1.0 / math.sqrt(dom_counts[e["domain"]]) for e in examples], dtype=np.float64)
    by_len = np.argsort([len(e["local_seq"]) for e in examples])
    n_ex = len(examples)
    nan_skips = 0

    warmup_steps = min(30, max(10, args.steps // 10))
    for step in range(1, args.steps + 1):
        if (not args.freeze_cq_codes) and step >= qat_start:
            alpha = 1.0 if args.qat_ramp <= 0 else min(1.0, (step - qat_start + 1) / float(args.qat_ramp))
            student.set_qat(True, alpha=alpha)
            if step == qat_start:
                print(f"  [step {step}] Starting smooth STE Hadamard CQ2/CQ4 QAT ramp (ramp={args.qat_ramp} steps -> full at step {qat_full_step})!", flush=True)
            elif step == qat_full_step and args.qat_ramp > 0:
                print(f"  [step {step}] Reached 100% full STE Hadamard CQ2/CQ4 QAT!", flush=True)

        # Cosine LR schedule with linear warmup
        if step <= warmup_steps:
            lr_mult = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        # Sample a length-similar mini-batch with mild domain balancing!
        center = np.random.randint(0, max(1, n_ex - args.batch * 5))
        pool = by_len[center:center + args.batch * 5]
        p_w = ex_weights[pool]
        p_w = p_w / p_w.sum()
        batch_idxs = np.random.choice(pool, size=min(args.batch, len(pool)), replace=False, p=p_w)
        batch = [examples[i] for i in batch_idxs]

        B = len(batch)
        max_s = max(len(b["local_seq"]) - 1 for b in batch)  # input seq length (targets shifted by +1)
        max_t = max(b["tEnc"] for b in batch)

        enc_b = torch.zeros(B, max_t, 512, dtype=torch.float32)
        enc_mask = torch.zeros(B, max_t, dtype=torch.bool)
        stu_in = torch.zeros(B, max_s, dtype=torch.long)
        stu_tgt = torch.full((B, max_s), -100, dtype=torch.long)
        tea_in = torch.zeros(B, max_s, dtype=torch.long)

        for bi, b in enumerate(batch):
            te_len = b["tEnc"]
            arr = np.array(enc_mm[b["encOff"]:b["encOff"] + te_len * 512], dtype=np.float32).reshape(te_len, 512)
            enc_b[bi, :te_len] = torch.from_numpy(arr)
            enc_mask[bi, :te_len] = True
            ls = b["local_seq"]
            ts = b["teacher_seq"]
            L = len(ls) - 1
            stu_in[bi, :L] = torch.tensor(ls[:-1], dtype=torch.long)
            tea_in[bi, :L] = torch.tensor(ts[:-1], dtype=torch.long)
            # Only supervise predictions starting at pos=1 (predicting first text token through EOS; pos=0 predicts LANG_EN)
            stu_tgt[bi, 1:L] = torch.tensor(ls[2:], dtype=torch.long)

        valid_mask = stu_tgt != -100

        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            t_logits_full, t_xa = teacher(tea_in, enc_b, enc_mask, align_orig_l=4)
            t_logits = t_logits_full.float().index_select(-1, keep_ids_t)
            t_probs_kd = F.softmax(t_logits[valid_mask] / T_kd, dim=-1)
            t_l4h4 = t_xa[:, 4].float().clamp_min(1e-7)  # [B, S, T_enc]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            s_logits, s_xa = student(stu_in, enc_b, enc_mask, align_orig_l=4)

        s_logits_f = s_logits.float()
        ce_mask = torch.zeros_like(valid_mask)
        for bi, b in enumerate(batch):
            if b.get("use_ce", 1.0) > 0.0:
                ce_mask[bi] = valid_mask[bi]
        if ce_mask.any():
            loss_ce = F.cross_entropy(s_logits_f[ce_mask], stu_tgt[ce_mask])
        else:
            loss_ce = torch.tensor(0.0)
        loss_kl = F.kl_div(
            F.log_softmax(s_logits_f[valid_mask] / T_kd, dim=-1),
            t_probs_kd,
            reduction="batchmean",
        ) * (T_kd * T_kd)

        loss_align = torch.tensor(0.0)
        if s_xa is not None and args.align_weight > 0:
            s_l4h4 = s_xa[:, 4].float().clamp_min(1e-7)
            # KL(t_l4h4 || s_l4h4) over valid target positions
            loss_align = F.kl_div(s_l4h4[valid_mask].log(), t_l4h4[valid_mask], reduction="batchmean")

        loss_draft = torch.tensor(0.0)
        if args.draft_weight > 0 and len(student.layers) > 2 and (step % 2 == 0):
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                d_logits = student.forward_draft2l(stu_in, enc_b, enc_mask)
            s_probs_det = F.softmax(s_logits_f[valid_mask].detach() / T_kd, dim=-1)
            loss_draft = F.kl_div(
                F.log_softmax(d_logits.float()[valid_mask] / T_kd, dim=-1),
                s_probs_det,
                reduction="batchmean",
            ) * (T_kd * T_kd)

        loss_l2 = torch.tensor(0.0)
        if args.l2_anchor > 0 and init_snapshots:
            l2_sum = torch.tensor(0.0)
            n_el = 0
            for p, p0 in init_snapshots:
                l2_sum = l2_sum + ((p.float() - p0.float()) ** 2).sum()
                n_el += p.numel()
            loss_l2 = l2_sum / max(1, n_el)

        loss = (
            args.ce_weight * loss_ce
            + args.kl_weight * loss_kl
            + args.align_weight * loss_align
            + args.draft_weight * loss_draft
            + args.l2_anchor * loss_l2
        )
        if not torch.isfinite(loss):
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            print(f"  [WARN step {step}] Non-finite loss skipped (total skips={nan_skips})", flush=True)
            continue
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        if not torch.isfinite(gnorm):
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            print(f"  [WARN step {step}] Non-finite grad norm skipped (total skips={nan_skips})", flush=True)
            continue
        opt.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = time.perf_counter() - t0
            qa = student.layers[0].sq.qat_alpha if student.layers[0].sq.qat else 0.0
            print(
                f"  step {step:4d}/{args.steps} | loss={loss.item():.4f} (ce={loss_ce.item():.4f} kl={loss_kl.item():.4f} align={loss_align.item():.4f} d2l={loss_draft.item():.3f}) "
                f"| qat={qa:.2f} | lr={opt.param_groups[0]['lr']:.2e} | {elapsed:.1f}s ({elapsed/step*1000:.0f}ms/st)",
                flush=True,
            )

    out_path = Path(args.out)
    nbytes, mf = export_whistle_en_cact(cact, student, orig_tok, out_path)
    print(
        f"\nEXPORTED {out_path}: {nbytes/1e6:.2f} MB (vs 16.92 MB multilingual = -{(1 - nbytes/16919407)*100:.1f}%) "
        f"| decLayers={mf['decLayers']} engrams={mf['engramSiteLayers']} V_en={mf['vocabSize']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
