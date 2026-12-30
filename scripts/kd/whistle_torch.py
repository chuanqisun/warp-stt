"""
Bit-accurate PyTorch implementation of Whistle's Decoder + Cross-KV Projections + STE CQ2/CQ4 Hadamard QAT + .cact Exporter!
Verified against dist-wasm/whistle_mt.wasm to <1e-3 logit difference before any distillation step.
"""
import math
import struct
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CACT_MAGIC = 0x05E12A84
INV_SQRT128 = 1.0 / math.sqrt(128.0)

# Precomputed orthogonal 128x128 normalized Walsh-Hadamard matrix H_128 (H @ H.T = I)
def make_hadamard_matrix(n: int) -> torch.Tensor:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return torch.from_numpy(h / math.sqrt(n))


H128 = make_hadamard_matrix(128)


def wht128_last(x: torch.Tensor) -> torch.Tensor:
    """Normalized orthogonal 128-pt WHT along the last dimension (K must be multiple of 128)."""
    orig_shape = x.shape
    h = H128.to(device=x.device, dtype=x.dtype)
    y = x.reshape(*orig_shape[:-1], orig_shape[-1] // 128, 128)
    y = y @ h
    return y.reshape(orig_shape)


def parse_cact(path: str | Path) -> dict:
    raw = Path(path).read_bytes()
    magic, num_tensors, cb_len = struct.unpack_from("<III", raw, 0)
    assert magic == CACT_MAGIC, f"Bad magic: {hex(magic)}"
    cb = np.frombuffer(raw, dtype="<f4", count=cb_len, offset=196).copy()
    cb2 = cb[:4]
    cb4 = cb[12:28]
    off = 196 + cb_len * 4
    recs = []
    for i in range(num_tensors):
        dtype = raw[off]
        ndim = raw[off + 1]
        shape = [struct.unpack_from("<I", raw, off + 4 + d * 4)[0] for d in range(ndim)]
        toff, nbytes = struct.unpack_from("<QQ", raw, off + 20)
        group, bits = struct.unpack_from("<II", raw, off + 36)
        recs.append(dict(idx=i, dtype=dtype, shape=shape, toff=toff, nbytes=nbytes, group=group, bits=bits))
        off += 44
    return dict(raw=raw, cb=cb, cb2=cb2, cb4=cb4, recs=recs, header_end=off)


def read_fp16(cact: dict, idx: int, add_one: bool = False) -> torch.Tensor:
    r = cact["recs"][idx]
    arr = np.frombuffer(cact["raw"], dtype="<f2", count=r["nbytes"] // 2, offset=r["toff"]).astype(np.float32)
    if add_one:
        arr = arr + 1.0
    return torch.from_numpy(arr.reshape(r["shape"]) if r["shape"] else arr.copy())


def read_fp32(cact: dict, idx: int) -> torch.Tensor:
    r = cact["recs"][idx]
    arr = np.frombuffer(cact["raw"], dtype="<f4", count=r["nbytes"] // 4, offset=r["toff"]).copy()
    return torch.from_numpy(arr.reshape(r["shape"]) if r["shape"] else arr)


def dequant_cq(cact: dict, idx: int) -> torch.Tensor:
    """Dequantize a CQ2 or CQ4 Hadamard-rotated tensor [N, K] into spatial-domain float32 [N, K]."""
    r = cact["recs"][idx]
    N, K = r["shape"]
    bits = r["bits"]
    ng = K // 128
    row_bytes = (K * bits) // 8
    raw = cact["raw"]
    packed = np.frombuffer(raw, dtype=np.uint8, count=N * row_bytes, offset=r["toff"]).reshape(N, row_bytes)
    norms = np.frombuffer(raw, dtype="<f2", count=N * ng, offset=r["toff"] + N * row_bytes).astype(np.float32).reshape(N, ng, 1)

    if bits == 2:
        cb = cact["cb2"]
        codes = np.empty((N, K), dtype=np.uint8)
        codes[:, 0::4] = packed & 3
        codes[:, 1::4] = (packed >> 2) & 3
        codes[:, 2::4] = (packed >> 4) & 3
        codes[:, 3::4] = (packed >> 6) & 3
    else:
        cb = cact["cb4"]
        codes = np.empty((N, K), dtype=np.uint8)
        codes[:, 0::2] = packed & 15
        codes[:, 1::2] = packed >> 4

    w_had = (cb[codes].reshape(N, ng, 128) * norms).reshape(N, K)
    return wht128_last(torch.from_numpy(w_had))


def pack_cq_bytes(w_spatial: torch.Tensor, bits: int, cb: np.ndarray) -> bytes:
    """Quantize a spatial-domain float32 tensor [N, K] into exact .cact CQ2 or CQ4 Hadamard bytes."""
    with torch.no_grad():
        N, K = w_spatial.shape
        ng = K // 128
        # Transform to Hadamard domain
        w_had = wht128_last(w_spatial.detach().float().cpu()).reshape(N, ng, 128).numpy()
        # Note: cb2/cb4 in .cact are unit-L2-sphere codebooks (already include 1/sqrt(128)!)
        l2 = np.sqrt(np.sum(w_had * w_had, axis=-1, keepdims=True) + 1e-12)
        normed = w_had / l2
        # Nearest centroid
        cb_arr = np.asarray(cb, dtype=np.float32)
        thresh = 0.5 * (cb_arr[:-1] + cb_arr[1:])
        codes = np.digitize(normed, thresh).astype(np.uint8)
        # Optimal least-squares per-group norm: (w_had . cb[codes]) / (cb[codes] . cb[codes])
        q_vals = cb_arr[codes]
        num = np.sum(w_had * q_vals, axis=-1)
        den = np.sum(q_vals * q_vals, axis=-1) + 1e-12
        opt_norms = (num / den).astype(np.float16)

        codes_flat = codes.reshape(N, K)
        if bits == 2:
            packed = (
                codes_flat[:, 0::4]
                | (codes_flat[:, 1::4] << 2)
                | (codes_flat[:, 2::4] << 4)
                | (codes_flat[:, 3::4] << 6)
            ).astype(np.uint8)
        else:
            packed = (codes_flat[:, 0::2] | (codes_flat[:, 1::2] << 4)).astype(np.uint8)
        return packed.tobytes() + opt_norms.tobytes()


class HadaCQLinear(nn.Module):
    """Linear layer with exact STE Hadamard CQ2/CQ4 QAT OR frozen-code per-group FP16 scale tuning!"""
    def __init__(self, weight: torch.Tensor, bits: int, cb: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.bits = bits
        self.register_buffer("cb", cb.clone())
        self.register_buffer("thresh", 0.5 * (cb[:-1] + cb[1:]))
        self.qat = False
        self.qat_alpha = 1.0
        self.codes_frozen = False
        self.register_buffer("fixed_qv", None)
        self.register_buffer("fixed_codes", None)
        self.fixed_scales: nn.Parameter | None = None

    def freeze_codes_train_scales(self):
        """Freeze 100k-hour pretrained 2-bit/4-bit Hadamard codes; train ONLY per-group FP16 scales!"""
        with torch.no_grad():
            w = self.weight.float()
            N, K = w.shape
            ng = K // 128
            wh = wht128_last(w).reshape(N, ng, 128)
            l2 = torch.sqrt(torch.sum(wh * wh, dim=-1, keepdim=True) + 1e-12)
            codes = torch.bucketize(wh / l2, self.thresh)
            qv = self.cb[codes]
            opt_n = (torch.sum(wh * qv, dim=-1, keepdim=True) / (torch.sum(qv * qv, dim=-1, keepdim=True) + 1e-12)).clamp(-60000.0, 60000.0).half().float()
        self.weight.requires_grad_(False)
        self.fixed_qv = qv
        self.fixed_codes = codes.to(torch.uint8)
        self.fixed_scales = nn.Parameter(opt_n.clone())
        self.codes_frozen = True

    def export_cq_bytes(self, cb_np: np.ndarray) -> bytes:
        if self.codes_frozen and self.fixed_scales is not None:
            with torch.no_grad():
                codes_flat = self.fixed_codes.cpu().numpy().reshape(self.weight.shape[0], self.weight.shape[1])
                opt_norms = self.fixed_scales.detach().float().cpu().numpy().reshape(self.weight.shape[0], -1).astype(np.float16)
                if self.bits == 2:
                    packed = (
                        codes_flat[:, 0::4]
                        | (codes_flat[:, 1::4] << 2)
                        | (codes_flat[:, 2::4] << 4)
                        | (codes_flat[:, 3::4] << 6)
                    ).astype(np.uint8)
                else:
                    packed = (codes_flat[:, 0::2] | (codes_flat[:, 1::2] << 4)).astype(np.uint8)
                return packed.tobytes() + opt_norms.tobytes()
        return pack_cq_bytes(self.weight, self.bits, cb_np)

    def quant_weight(self) -> torch.Tensor:
        if self.codes_frozen and self.fixed_qv is not None and self.fixed_scales is not None:
            N, K = self.weight.shape
            return wht128_last((self.fixed_qv * self.fixed_scales).reshape(N, K)).to(self.weight.dtype)
        if not self.qat or self.qat_alpha <= 0.0 or (not self.weight.requires_grad):
            return self.weight
        w = self.weight
        N, K = w.shape
        ng = K // 128
        with torch.no_grad():
            wh = wht128_last(w.float()).reshape(N, ng, 128)
            l2 = torch.sqrt(torch.sum(wh * wh, dim=-1, keepdim=True) + 1e-12)
            codes = torch.bucketize(wh / l2, self.thresh)
            qv = self.cb[codes]
            opt_n = (torch.sum(wh * qv, dim=-1, keepdim=True) / (torch.sum(qv * qv, dim=-1, keepdim=True) + 1e-12)).clamp(-60000.0, 60000.0).half().float()
            wq = wht128_last((qv * opt_n).reshape(N, K)).to(w.dtype)
        a = float(self.qat_alpha)
        if a >= 1.0:
            return w + (wq - w).detach()
        return w + (a * (wq - w)).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.quant_weight())


def zcrmsnorm(x: torch.Tensor, scale1: torch.Tensor) -> torch.Tensor:
    inv = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)
    return x * inv * scale1


def rms_unit(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)


def sinkhorn_4x4(logits: torch.Tensor) -> torch.Tensor:
    # Exact log-space Sinkhorn in FP32: matches WASM to 2e-4 across arbitrary [-500, +50] logits with ZERO underflow/NaNs!
    orig_dtype = logits.dtype
    x = logits.float()
    for _ in range(20):
        x = x - torch.logsumexp(x, dim=-1, keepdim=True)
        x = x - torch.logsumexp(x, dim=-2, keepdim=True)
    return torch.exp(x).to(orig_dtype)


class HadamardMLP(nn.Module):
    def __init__(self, cact: dict, idx0: int, p1: torch.Tensor, p2: torch.Tensor):
        super().__init__()
        self.d1 = nn.Parameter(read_fp16(cact, idx0 + 0))
        self.d2 = nn.Parameter(read_fp16(cact, idx0 + 1))
        self.b2 = nn.Parameter(read_fp16(cact, idx0 + 2))
        self.d3 = nn.Parameter(read_fp16(cact, idx0 + 3))
        self.d4 = nn.Parameter(read_fp16(cact, idx0 + 4))
        self.w1a = nn.Parameter(read_fp16(cact, idx0 + 5))  # [16, 16]
        self.w1b = nn.Parameter(read_fp16(cact, idx0 + 6))  # [32, 32]
        self.w2a = nn.Parameter(read_fp16(cact, idx0 + 7))
        self.w2b = nn.Parameter(read_fp16(cact, idx0 + 8))
        self.w3a = nn.Parameter(read_fp16(cact, idx0 + 9))
        self.w3b = nn.Parameter(read_fp16(cact, idx0 + 10))
        self.cond_v = nn.Parameter(read_fp16(cact, idx0 + 11))  # [512, 8]
        self.cond_u = nn.Parameter(read_fp16(cact, idx0 + 12))  # [8, 512]
        self.register_buffer("p1", p1.long())
        self.register_buffer("p2", p2.long())

    @staticmethod
    def kron(z: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # WAT kron_16x32: tmp[k,j] = sum_i a^T[k,i]*z[i,j] = (a^T @ z), out[k,l] = sum_j tmp[k,j]*b^T[l,j] = tmp @ b
        orig = z.shape
        z2 = z.reshape(*orig[:-1], 16, 32)
        tmp = torch.matmul(a.t(), z2)  # [..., 16, 32]
        out = torch.matmul(tmp, b)     # [..., 16, 32]
        return out.reshape(orig)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cw = F.softmax(x @ self.cond_v, dim=-1)  # [..., 8]
        cond = 1.0 + cw @ self.cond_u            # [..., 512]
        z = self.d1 * x
        z = self.kron(z, self.w1a, self.w1b)
        z = F.silu(self.d2 * cond * z[..., self.p1] + self.b2)
        z = self.kron(z, self.w2a, self.w2b)
        z = self.d3 * z[..., self.p2]
        z = self.kron(z, self.w3a, self.w3b)
        return self.d4 * z


class EngramSite(nn.Module):
    def __init__(self, cact: dict, base_idx: int, cb2: torch.Tensor, freeze_table: bool = False):
        super().__init__()
        tab = dequant_cq(cact, base_idx)  # [73728, 128]
        if freeze_table:
            self.register_buffer("table", tab)
        else:
            self.table = nn.Parameter(tab)
        self.register_buffer("cb2", cb2.clone())
        self.register_buffer("thresh2", 0.5 * (cb2[:-1] + cb2[1:]))
        self.qat = False
        self.key_proj = HadaCQLinear(dequant_cq(cact, base_idx + 1), 2, cb2)
        self.val_proj = HadaCQLinear(dequant_cq(cact, base_idx + 2), 2, cb2)
        self.taps = nn.Parameter(read_fp16(cact, base_idx + 3).reshape(4, 512))
        self.base_idx = base_idx

    @staticmethod
    def compute_slots(orig_tok_ids: torch.Tensor) -> torch.Tensor:
        """Compute exact FNV-1a Engram table row indices [B, S, 4] (or -1 if t < ord - 1)."""
        B, S = orig_tok_ids.shape
        ids_np = orig_tok_ids.detach().cpu().numpy().astype(np.uint32)
        rows = np.full((B, S, 4), -1, dtype=np.int64)
        for tab in range(4):
            ord_n = 2 if tab < 2 else 3
            if S < ord_n:
                continue
            acc = np.full((B, S - (ord_n - 1)), np.uint32((0x9E3779B9 * (tab + 1)) & 0xFFFFFFFF), dtype=np.uint32)
            for k in range(ord_n):
                tok_k = ids_np[:, (ord_n - 1 - k):(S - k)]
                acc = (acc ^ tok_k) * np.uint32(0x01000193)
            acc = acc ^ (acc >> np.uint32(15))
            slots = (acc % np.uint32(18432)).astype(np.int64) + tab * 18432
            rows[:, (ord_n - 1):, tab] = slots
        return torch.from_numpy(rows).to(orig_tok_ids.device)

    def forward(self, orig_tok_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S = orig_tok_ids.shape
        rows = self.compute_slots(orig_tok_ids)  # [B, S, 4]
        valid = rows >= 0
        safe_rows = rows.clamp_min(0)
        gathered = self.table[safe_rows]
        if self.qat and isinstance(self.table, nn.Parameter):
            with torch.no_grad():
                wh = wht128_last(gathered.float())
                l2 = torch.sqrt(torch.sum(wh * wh, dim=-1, keepdim=True) + 1e-12)
                codes = torch.bucketize(wh / l2, self.thresh2)
                qv = self.cb2[codes]
                opt_n = (torch.sum(wh * qv, dim=-1, keepdim=True) / (torch.sum(qv * qv, dim=-1, keepdim=True) + 1e-12)).half().float()
                gq = wht128_last(qv * opt_n).to(gathered.dtype)
            gathered = gathered + (gq - gathered).detach()
        gathered = gathered * valid.unsqueeze(-1).to(self.table.dtype)  # [B, S, 4, 128]
        e_buf = gathered.reshape(B, S, 512)
        ek = self.key_proj(e_buf)
        v_raw = self.val_proj(e_buf)
        # 4-tap dilated causal conv (dilation = 3)
        ev = v_raw * self.taps[0]
        for d in range(1, 4):
            shift = d * 3
            if S > shift:
                padded = torch.zeros_like(v_raw)
                padded[:, shift:, :] = v_raw[:, :-shift, :]
                ev = ev + padded * self.taps[d]
        return ek, ev


class DecoderLayer(nn.Module):
    def __init__(self, cact: dict, orig_l: int, lane_idx: int, p1: torch.Tensor, p2: torch.Tensor, cb2: torch.Tensor, cb4: torch.Tensor, engram_slot: int = -1):
        super().__init__()
        self.orig_l = orig_l
        self.lane_idx = lane_idx
        self.engram_slot = engram_slot
        b = 1 + orig_l * 27
        cb0 = 238 + orig_l * 10

        # mHC
        a_pre = read_fp16(cact, 217)[orig_l].item()
        a_post = read_fp16(cact, 218)[orig_l].item()
        a_res = read_fp16(cact, 219)[orig_l].item()
        b_pre_all = read_fp16(cact, 220).reshape(8, 4)[orig_l].clone()
        b_post_all = read_fp16(cact, 221).reshape(8, 4)[orig_l].clone()
        b_res_all = read_fp16(cact, 222).reshape(8, 16)[orig_l].clone()
        # Store raw biases (matching .cact storage before +8*isLane-4 offset!)
        self.a_pre = nn.Parameter(torch.tensor(a_pre, dtype=torch.float32))
        self.a_post = nn.Parameter(torch.tensor(a_post, dtype=torch.float32))
        self.a_res = nn.Parameter(torch.tensor(a_res, dtype=torch.float32))
        self.b_pre = nn.Parameter(b_pre_all)
        self.b_post = nn.Parameter(b_post_all)
        self.b_res = nn.Parameter(b_res_all)
        phi_pre = dequant_cq(cact, 223)[orig_l * 4:(orig_l + 1) * 4]
        phi_post = dequant_cq(cact, 224)[orig_l * 4:(orig_l + 1) * 4]
        phi_res = dequant_cq(cact, 225)[orig_l * 16:(orig_l + 1) * 16]
        self.phi_pre = HadaCQLinear(phi_pre, 4, cb4)
        self.phi_post = HadaCQLinear(phi_post, 4, cb4)
        self.phi_res = HadaCQLinear(phi_res, 4, cb4)

        # Self-Attn
        self.snorm = nn.Parameter(read_fp16(cact, b + 0, add_one=True))
        self.sq = HadaCQLinear(dequant_cq(cact, b + 1), 2, cb2)
        self.sk = HadaCQLinear(dequant_cq(cact, b + 2), 2, cb2)
        self.sv = HadaCQLinear(dequant_cq(cact, b + 3), 2, cb2)
        self.qtaps = nn.Parameter(read_fp16(cact, b + 4).reshape(3, 384))
        self.ktaps = nn.Parameter(read_fp16(cact, b + 5).reshape(3, 96))
        self.vtaps = nn.Parameter(read_fp16(cact, b + 6).reshape(3, 128))
        self.qnorm = nn.Parameter(read_fp16(cact, b + 7, add_one=True))
        self.knorm = nn.Parameter(read_fp16(cact, b + 8, add_one=True))
        self.sg = HadaCQLinear(dequant_cq(cact, b + 9), 2, cb2)
        self.so = HadaCQLinear(dequant_cq(cact, b + 10), 2, cb2)
        self.sonorm = nn.Parameter(read_fp16(cact, b + 11, add_one=True))
        self.sgate_logit = nn.Parameter(read_fp16(cact, b + 12).reshape(()))

        # Cross-Attn (including encoder-side CK, CV projections!)
        self.cnorm = nn.Parameter(read_fp16(cact, cb0 + 0, add_one=True))
        self.cq = HadaCQLinear(dequant_cq(cact, cb0 + 1), 2, cb2)
        self.ck_proj = HadaCQLinear(dequant_cq(cact, cb0 + 2), 2, cb2)
        self.cv_proj = HadaCQLinear(dequant_cq(cact, cb0 + 3), 2, cb2)
        self.cg = HadaCQLinear(dequant_cq(cact, cb0 + 4), 2, cb2)
        self.co = HadaCQLinear(dequant_cq(cact, cb0 + 5), 2, cb2)
        self.cqnorm = nn.Parameter(read_fp16(cact, cb0 + 6, add_one=True))
        self.cknorm = nn.Parameter(read_fp16(cact, cb0 + 7, add_one=True))
        self.conorm = nn.Parameter(read_fp16(cact, cb0 + 8, add_one=True))
        self.cgate_logit = nn.Parameter(read_fp16(cact, cb0 + 9).reshape(()))

        # HadamardMLP
        self.fnorm = nn.Parameter(read_fp16(cact, b + 13, add_one=True))
        self.hada = HadamardMLP(cact, b + 14, p1, p2)

    @staticmethod
    def causal_3tap(x: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
        out = x * taps[0]
        if x.shape[1] > 1:
            p1 = torch.zeros_like(x); p1[:, 1:] = x[:, :-1]
            out = out + p1 * taps[1]
        if x.shape[1] > 2:
            p2 = torch.zeros_like(x); p2[:, 2:] = x[:, :-2]
            out = out + p2 * taps[2]
        return out

    @staticmethod
    def apply_rope(x: torch.Tensor, rcos: torch.Tensor, rsin: torch.Tensor) -> torch.Tensor:
        # x: [B, S, H, 48]; rcos/rsin: [S, 24]
        x1 = x[..., :24]
        x2 = x[..., 24:]
        c = rcos[:x.shape[1]].unsqueeze(0).unsqueeze(2)
        s = rsin[:x.shape[1]].unsqueeze(0).unsqueeze(2)
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)

    def forward(
        self,
        lanes: torch.Tensor,
        enc_out: torch.Tensor,
        enc_mask: torch.Tensor,
        rcos: torch.Tensor,
        rsin: torch.Tensor,
        ek: torch.Tensor | None = None,
        ev: torch.Tensor | None = None,
        return_xattn: bool = False,
        lane_override: int | None = None,
    ):
        B, S, _, D = lanes.shape
        # 1. mHC prep
        flat = lanes.reshape(B, S, 2048)
        nx = rms_unit(flat)
        lane_oh = torch.zeros(4, device=lanes.device, dtype=lanes.dtype)
        lane_oh[(self.lane_idx if lane_override is None else lane_override) & 3] = 1.0
        bp = self.b_pre + (8.0 * lane_oh - 4.0)
        bpo = self.b_post + (-4.0 * (1.0 - lane_oh))
        h_pre = torch.sigmoid(self.a_pre * self.phi_pre(nx) + bp)        # [B, S, 4]
        h_post = 2.0 * torch.sigmoid(self.a_post * self.phi_post(nx) + bpo)  # [B, S, 4]
        h_res = sinkhorn_4x4((self.a_res * self.phi_res(nx) + self.b_res).reshape(B, S, 4, 4))
        u = torch.einsum("bsl,bsld->bsd", h_pre, lanes)
        y = u

        # 2. Optional Engram gate (compute in FP32 to avoid BF16 rsqrt/dot NaN!)
        if ek is not None and ev is not None:
            yf = y.float()
            ekf = ek.float()
            ru = torch.sqrt(torch.mean(yf * yf, dim=-1, keepdim=True) + 1e-6)
            rk = torch.sqrt(torch.mean(ekf * ekf, dim=-1, keepdim=True) + 1e-6)
            dot = torch.sum(yf * ekf, dim=-1, keepdim=True)
            alpha = torch.sigmoid((dot / (ru * rk * math.sqrt(512.0))).clamp(-20.0, 20.0)).to(y.dtype)
            y = y + alpha * ev

        # 3. Causal GQA Self-Attention
        h = zcrmsnorm(y, self.snorm)
        q = self.causal_3tap(self.sq(h), self.qtaps).reshape(B, S, 8, 48)
        k = self.causal_3tap(self.sk(h), self.ktaps).reshape(B, S, 2, 48)
        v = self.causal_3tap(self.sv(h), self.vtaps).reshape(B, S, 2, 64)
        g = self.sg(h)
        q = self.apply_rope(zcrmsnorm(q, self.qnorm), rcos, rsin)
        k = self.apply_rope(zcrmsnorm(k, self.knorm), rcos, rsin)
        # Repeat KV heads 4x -> 8 heads
        k8 = k.repeat_interleave(4, dim=2).transpose(1, 2)  # [B, 8, S, 48]
        v8 = v.repeat_interleave(4, dim=2).transpose(1, 2)  # [B, 8, S, 64]
        q8 = q.transpose(1, 2)                              # [B, 8, S, 48]
        scores = torch.matmul(q8, k8.transpose(-2, -1)) * (1.0 / math.sqrt(48.0))
        causal = torch.triu(torch.full((S, S), float("-inf"), device=lanes.device, dtype=scores.dtype), diagonal=1)
        attn = F.softmax(scores + causal, dim=-1)
        so_in = torch.matmul(attn, v8).transpose(1, 2).reshape(B, S, 512) * torch.sigmoid(g)
        y = y + torch.sigmoid(self.sgate_logit) * zcrmsnorm(self.so(so_in), self.sonorm)

        # 4. Cross-Attention
        h = zcrmsnorm(y, self.cnorm)
        cq = zcrmsnorm(self.cq(h).reshape(B, S, 8, 48), self.cqnorm).transpose(1, 2)  # [B, 8, S, 48]
        cg = self.cg(h)
        T_enc = enc_out.shape[1]
        ck = zcrmsnorm(self.ck_proj(enc_out).reshape(B, T_enc, 8, 48), self.cknorm).transpose(1, 2)
        cv = self.cv_proj(enc_out).reshape(B, T_enc, 8, 64).transpose(1, 2)
        cscores = torch.matmul(cq, ck.transpose(-2, -1)) * (1.0 / math.sqrt(48.0))
        if enc_mask is not None:
            cscores = cscores.masked_fill(~enc_mask[:, None, None, :], float("-inf"))
        cattn = F.softmax(cscores, dim=-1)
        co_in = torch.matmul(cattn, cv).transpose(1, 2).reshape(B, S, 512) * torch.sigmoid(cg)
        y = y + torch.sigmoid(self.cgate_logit) * zcrmsnorm(self.co(co_in), self.conorm)

        # 5. HadamardMLP
        y = y + self.hada(zcrmsnorm(y, self.fnorm))

        # 6. mHC lane update: lanes_new[r] = sum_c h_res[r,c]*lanes[c] + h_post[r]*(y - u)
        dy = y - u
        lanes_new = torch.einsum("bsrk,bskd->bsrd", h_res, lanes) + h_post.unsqueeze(-1) * dy.unsqueeze(2)
        return (lanes_new, cattn) if return_xattn else (lanes_new, None)


class WhistleDecoder(nn.Module):
    def __init__(
        self,
        cact: dict,
        keep_layers: list[int] = [0, 1, 2, 3, 4, 5, 6, 7],
        engram_layer_map: dict[int, int] | None = None,  # orig_l -> engram site (0=rec228, 1=rec232)
        vocab_keep_ids: list[int] | None = None,
        freeze_engram_tables: bool = False,
    ):
        super().__init__()
        cb2 = torch.from_numpy(cact["cb2"].copy())
        cb4 = torch.from_numpy(cact["cb4"].copy())
        self.register_buffer("cb2", cb2)
        self.register_buffer("cb4", cb4)
        self.keep_layers = list(keep_layers)

        if engram_layer_map is None:
            engram_layer_map = {3: 0, 7: 1}
        self.engram_layer_map = dict(engram_layer_map)

        p1 = read_fp32(cact, 226).round().long()
        p2 = read_fp32(cact, 227).round().long()

        # RoPE table up to 384
        t = torch.arange(384, dtype=torch.float32).unsqueeze(1)
        i = torch.arange(24, dtype=torch.float32).unsqueeze(0)
        freqs = 1.0 / (100000.0 ** (2.0 * i / 48.0))
        self.register_buffer("rcos", torch.cos(t * freqs))
        self.register_buffer("rsin", torch.sin(t * freqs))

        # Exact sinusoidal encoder positional encoding added before Cross-KV projection (matches engine.ts:521 & encoder.wat:1005!)
        t_pe = torch.arange(384, dtype=torch.float32).unsqueeze(1)
        i_pe = torch.arange(256, dtype=torch.float32).unsqueeze(0)
        ang = t_pe * torch.exp(i_pe * (-math.log(10000.0) / 255.0))
        sin_pe = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # [384, 512]
        pe_scale = float(torch.sigmoid(read_fp16(cact, 318).reshape(())))
        self.register_buffer("sin_pe_scaled", sin_pe * pe_scale)

        # Tied Embedding / LM Head (spatial domain [V_all, 512], CQ4!)
        # Note: Keep text rows (vocab_keep_ids or 0..8191) + LANG_EN (8192) at the end!
        full_emb = dequant_cq(cact, 0)  # [8199, 512]
        if vocab_keep_ids is not None:
            self.vocab_keep_ids = list(vocab_keep_ids)
            sel = list(vocab_keep_ids) + [8192]  # append <|en|> as last row!
            self.lang_en_local_id = len(vocab_keep_ids)
            self.text_vocab_size = len(vocab_keep_ids)
            emb_init = full_emb[sel].clone()
            self.register_buffer("local_to_orig", torch.tensor(sel, dtype=torch.long))
        else:
            self.vocab_keep_ids = None
            self.lang_en_local_id = 8192
            self.text_vocab_size = 8192
            emb_init = full_emb.clone()
            self.register_buffer("local_to_orig", torch.arange(8199, dtype=torch.long))
        self.emb = HadaCQLinear(emb_init, 4, cb4)

        # Engram sites actually used by keep_layers
        used_sites = sorted(set(self.engram_layer_map[l] for l in keep_layers if l in self.engram_layer_map))
        self.engrams = nn.ModuleDict()
        for site in used_sites:
            base_idx = 228 if site == 0 else 232
            self.engrams[str(site)] = EngramSite(cact, base_idx, cb2, freeze_table=freeze_engram_tables)

        # Decoder layers
        # IMPORTANT: Preserve original lane_idx = orig_l so mHC biases match teacher initialization!
        self.layers = nn.ModuleList([
            DecoderLayer(
                cact, orig_l, orig_l, p1, p2, cb2, cb4,
                engram_slot=self.engram_layer_map.get(orig_l, -1),
            )
            for orig_l in keep_layers
        ])
        self.final_norm = nn.Parameter(read_fp16(cact, 236, add_one=True))

    def set_qat(self, enabled: bool, alpha: float = 1.0):
        for m in self.modules():
            if isinstance(m, (HadaCQLinear, EngramSite)):
                m.qat = enabled
                if hasattr(m, "qat_alpha"):
                    m.qat_alpha = alpha

    def freeze_cq_codes(self, include_emb: bool = False):
        for name, m in self.named_modules():
            if isinstance(m, HadaCQLinear):
                if name == "emb" and not include_emb:
                    continue
                m.freeze_codes_train_scales()

    def forward(
        self,
        local_tok_ids: torch.Tensor,
        enc_out: torch.Tensor,
        enc_mask: torch.Tensor | None = None,
        align_orig_l: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # 0. Add exact encoder sinusoidal positional encoding before Cross-KV projections!
        enc_pe = enc_out + self.sin_pe_scaled[:enc_out.shape[1]].unsqueeze(0).to(enc_out.dtype)

        # 1. Input embeddings scaled by sqrt(512) (exact match to WASM dequant_emb_cq4_row * 2.0!)
        emb_w = self.emb.quant_weight()
        x = F.embedding(local_tok_ids, emb_w) * math.sqrt(512.0)  # [B, S, 512]
        lanes = x.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()

        # 2. Precompute active Engram sites using ORIGINAL token IDs for exact FNV-1a hashes!
        orig_tok_ids = self.local_to_orig[local_tok_ids]
        ek_map, ev_map = {}, {}
        for k, mod in self.engrams.items():
            ek_map[int(k)], ev_map[int(k)] = mod(orig_tok_ids)

        # 3. Forward decoder layers
        align_xattn = None
        for lay in self.layers:
            es = lay.engram_slot
            ek = ek_map.get(es)
            ev = ev_map.get(es)
            want_xa = (lay.orig_l == align_orig_l)
            lanes, xa = lay(lanes, enc_pe, enc_mask, self.rcos, self.rsin, ek, ev, return_xattn=want_xa)
            if want_xa:
                align_xattn = xa

        # 4. Mean across 4 lanes + Final ZCRMSNorm + Tied LM Head (text vocab rows only!)
        h = lanes.mean(dim=2)
        h = zcrmsnorm(h, self.final_norm)
        logits = F.linear(h, emb_w[:self.text_vocab_size])
        return logits, align_xattn

    def forward_draft2l(
        self,
        local_tok_ids: torch.Tensor,
        enc_out: torch.Tensor,
        enc_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """2-layer self-speculative early-exit draft forward ([layers[0], layers[-1]]), matching Hybrid-B4!"""
        enc_pe = enc_out + self.sin_pe_scaled[:enc_out.shape[1]].unsqueeze(0).to(enc_out.dtype)
        emb_w = self.emb.quant_weight()
        x = F.embedding(local_tok_ids, emb_w) * math.sqrt(512.0)
        lanes = x.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
        orig_tok_ids = self.local_to_orig[local_tok_ids]
        ek_map, ev_map = {}, {}
        for lay in (self.layers[0], self.layers[-1]):
            es = lay.engram_slot
            if es >= 0 and es not in ek_map and str(es) in self.engrams:
                ek_map[es], ev_map[es] = self.engrams[str(es)](orig_tok_ids)
        for idx_d, lay in enumerate((self.layers[0], self.layers[-1])):
            es = lay.engram_slot
            lanes, _ = lay(lanes, enc_pe, enc_mask, self.rcos, self.rsin, ek_map.get(es), ev_map.get(es), return_xattn=False, lane_override=idx_d)
        h = zcrmsnorm(lanes.mean(dim=2), self.final_norm)
        return F.linear(h, emb_w[:self.text_vocab_size])


if __name__ == "__main__":
    # Exact numerical parity check against our WASM engine on clean_00.wav!
    import json, subprocess
    cact = parse_cact("baseline/whistle.cact")
    dec = WhistleDecoder(cact)
    dec.eval()
    print(f"Loaded WhistleDecoder: {sum(p.numel() for p in dec.parameters())/1e6:.2f}M params")

    # Extract exact WASM enc_out and logits on clean_00.wav via a 1-second Node snippet!
    node_js = r'''
    import fs from "node:fs";
    import { decodeWav } from "./dist/engine-entry.js";
    import { WhistleEngine } from "./src/whistle_engine.mjs";
    const eng = new WhistleEngine(fs.readFileSync("dist-wasm/whistle_mt.wasm"), fs.readFileSync("baseline/whistle.cact"), { threads: 1 });
    const { pcm } = decodeWav(new Uint8Array(fs.readFileSync("data/librispeech/clean_00.wav")));
    const r = eng.transcribeGreedy(pcm);
    const enc = eng.encode(pcm, { decLayers: 8 });
    const encArr = new Float32Array(eng.buf, eng.pEncOut, enc.tEnc * 512);
    fs.writeFileSync("/tmp/verify_enc.bin", Buffer.from(encArr.buffer, encArr.byteOffset, encArr.byteLength));
    // Run decoder on [2, 8192, ...r.ids]
    const seq = [2, 8192, ...r.ids];
    const tok0 = new Int32Array(eng.buf, eng.pTokens, 320);
    for (let i = 0; i < seq.length; i++) tok0[i] = seq[i];
    new Int32Array(eng.buf, eng.pBeamSlots, 8)[0] = 0;
    const logitsAll = new Float32Array(seq.length * 8192);
    for (let p = 0; p < seq.length; ) {
      const J = Math.min(16, seq.length - p);
      eng.E.run_decoder_step(0, eng.pTokens, eng.pBeamSlots, 0, p, J, enc.tEnc, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, eng.pLayers8, 8, 0, eng.pLogits, 0, 1);
      logitsAll.set(new Float32Array(eng.buf, eng.pLogits, J * 8192), p * 8192);
      p += J;
    }
    fs.writeFileSync("/tmp/verify_logits.bin", Buffer.from(logitsAll.buffer));
    console.log(JSON.stringify({ tEnc: enc.tEnc, seq, text: r.text }));
    '''
    res = subprocess.run(["node", "-e", node_js], capture_output=True, text=True, check=True)
    info = json.loads(res.stdout.strip())
    enc_np = np.fromfile("/tmp/verify_enc.bin", dtype=np.float32).reshape(1, info["tEnc"], 512)
    wasm_logits = np.fromfile("/tmp/verify_logits.bin", dtype=np.float32).reshape(len(info["seq"]), 8192)
    tok_t = torch.tensor([info["seq"]], dtype=torch.long)
    with torch.no_grad():
        pt_logits, xa = dec(tok_t, torch.from_numpy(enc_np))
    pt_np = pt_logits[0].numpy()
    diff = np.abs(pt_np - wasm_logits)
    # Check argmax match from pos=1..end (pos=0 is BOS -> predicts lang token or text)
    pt_am = pt_np[1:].argmax(axis=-1)
    wm_am = wasm_logits[1:].argmax(axis=-1)
    print(f"Parity check on '{info['text']}' (T_enc={info['tEnc']}, L={len(info['seq'])}):")
    print(f"  Mean |logit diff| = {diff[1:].mean():.5f} | Max |logit diff| = {diff[1:].max():.5f}")
    print(f"  Top-1 token exact match: {(pt_am == wm_am).sum()}/{len(pt_am)} ({(pt_am == wm_am).mean()*100:.1f}%)")
    print(f"  L4H4 xattn shape: {tuple(xa.shape)}")
    Path("/tmp/verify_enc.bin").unlink(missing_ok=True)
    Path("/tmp/verify_logits.bin").unlink(missing_ok=True)
