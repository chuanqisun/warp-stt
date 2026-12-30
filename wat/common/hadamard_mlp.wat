;; SPDX-License-Identifier: Apache-2.0
;; Whistle WAT Engine — Vectorized Monarch Hadamard MLP (d_model=512, ba=16, bb=32, rank=8)
;; Exact match to architecture.py:HadamardMLP!
;; Layout of packed HadaMLP params block (at `hp`, all f32):
;;   0      : d1     [512]   (2048 B)
;;   2048   : d2     [512]   (2048 B)
;;   4096   : b2     [512]   (2048 B)
;;   6144   : d3     [512]   (2048 B)
;;   8192   : d4     [512]   (2048 B)
;;   10240  : w1aT   [16,16] (1024 B)  <- transposed for contiguous dot products!
;;   11264  : w1bT   [32,32] (4096 B)
;;   15360  : w2aT   [16,16] (1024 B)
;;   16384  : w2bT   [32,32] (4096 B)
;;   20480  : w3aT   [16,16] (1024 B)
;;   21504  : w3bT   [32,32] (4096 B)
;;   25600  : cond_vT [8,512](16384 B) <- transposed [8, 512]!
;;   41984  : cond_u  [8,512](16384 B)
;;   Total per HadaMLP = 58,368 bytes.

;; _kron_apply(z [16, 32], aT [16, 16], bT [32, 32]) -> out [16, 32]
;; Computes tmp[k, j] = sum_i aT[k, i] * z[i, j], then out[k, l] = sum_j tmp[k, j] * bT[l, j]
;; Step 1: 16x16x32 f32x4 FMAs (only 8 v128 per row -> super fast, L1-hot!)
;; Step 2: 16x32x32 f32x4 FMAs (4x2 register-blocked!)
(func $kron_16x32 (param $z i32) (param $aT i32) (param $bT i32) (param $tmp i32) (param $out i32)
  (local $k i32) (local $i i32) (local $l i32) (local $ap i32) (local $zp i32) (local $tp i32) (local $op i32) (local $bp i32)
  (local $va v128) (local $v0 v128) (local $v1 v128) (local $v2 v128) (local $v3 v128)
  (local $v4 v128) (local $v5 v128) (local $v6 v128) (local $v7 v128)
  (local $t0 v128) (local $t1 v128)

  ;; Step 1: tmp[k, 0..31] = sum_{i=0..15} aT[k, i] * z[i, 0..31] (all 32 cols live in v0..v7!)
  (local.set $k (i32.const 0))
  (loop $k1
    (local.set $v0 (v128.const f32x4 0 0 0 0)) (local.set $v1 (v128.const f32x4 0 0 0 0))
    (local.set $v2 (v128.const f32x4 0 0 0 0)) (local.set $v3 (v128.const f32x4 0 0 0 0))
    (local.set $v4 (v128.const f32x4 0 0 0 0)) (local.set $v5 (v128.const f32x4 0 0 0 0))
    (local.set $v6 (v128.const f32x4 0 0 0 0)) (local.set $v7 (v128.const f32x4 0 0 0 0))
    (local.set $ap (i32.add (local.get $aT) (i32.shl (local.get $k) (i32.const 6)))) ;; k * 64B
    (local.set $zp (local.get $z))
    (local.set $i (i32.const 0))
    (loop $i1
      (local.set $va (f32x4.splat (f32.load (i32.add (local.get $ap) (i32.shl (local.get $i) (i32.const 2))))))
      ;;@repeat c = 0..7
      (local.set $v${c} (f32x4.relaxed_madd (local.get $va) (v128.load offset=${c * 16} align=4 (local.get $zp)) (local.get $v${c})))
      ;;@endrepeat
      (local.set $zp (i32.add (local.get $zp) (i32.const 128)))
      (local.set $i (i32.add (local.get $i) (i32.const 1)))
      (br_if $i1 (i32.lt_u (local.get $i) (i32.const 16)))
    )
    (local.set $tp (i32.add (local.get $tmp) (i32.shl (local.get $k) (i32.const 7))))
    ;;@repeat c = 0..7
    (v128.store offset=${c * 16} align=4 (local.get $tp) (local.get $v${c}))
    ;;@endrepeat
    (local.set $k (i32.add (local.get $k) (i32.const 1)))
    (br_if $k1 (i32.lt_u (local.get $k) (i32.const 16)))
  )

  ;; Step 2: out[k, l] = dot(tmp[k, 0..31], bT[l, 0..31]) — process 2 rows (k, k+1) x 4 cols (l..l+3)!
  (local.set $k (i32.const 0))
  (loop $k2
    (local.set $tp (i32.add (local.get $tmp) (i32.shl (local.get $k) (i32.const 7))))
    (local.set $op (i32.add (local.get $out) (i32.shl (local.get $k) (i32.const 7))))
    (local.set $l (i32.const 0))
    (loop $l2
      (local.set $bp (i32.add (local.get $bT) (i32.shl (local.get $l) (i32.const 7)))) ;; l * 128B
      (local.set $v0 (v128.const f32x4 0 0 0 0)) (local.set $v1 (v128.const f32x4 0 0 0 0))
      (local.set $v2 (v128.const f32x4 0 0 0 0)) (local.set $v3 (v128.const f32x4 0 0 0 0))
      (local.set $v4 (v128.const f32x4 0 0 0 0)) (local.set $v5 (v128.const f32x4 0 0 0 0))
      (local.set $v6 (v128.const f32x4 0 0 0 0)) (local.set $v7 (v128.const f32x4 0 0 0 0))
      ;; 32 floats = 8 v128
      ;;@repeat c = 0..7
      (local.set $t0 (v128.load offset=${c * 16} align=4 (local.get $tp)))
      (local.set $t1 (v128.load offset=${128 + c * 16} align=4 (local.get $tp)))
      ;;@repeat r = 0..3
      (local.set $va (v128.load offset=${r * 128 + c * 16} align=4 (local.get $bp)))
      (local.set $v${r} (f32x4.relaxed_madd (local.get $t0) (local.get $va) (local.get $v${r})))
      (local.set $v${r + 4} (f32x4.relaxed_madd (local.get $t1) (local.get $va) (local.get $v${r + 4})))
      ;;@endrepeat
      ;;@endrepeat
      ;;@expand HSUM4_F32($v0, $v1, $v2, $v3)
      ;;@expand HSUM4_F32($v4, $v5, $v6, $v7)
      (v128.store offset=0   align=4 (i32.add (local.get $op) (i32.shl (local.get $l) (i32.const 2))) (local.get $v0))
      (v128.store offset=128 align=4 (i32.add (local.get $op) (i32.shl (local.get $l) (i32.const 2))) (local.get $v4))
      (local.set $l (i32.add (local.get $l) (i32.const 4)))
      (br_if $l2 (i32.lt_u (local.get $l) (i32.const 32)))
    )
    (local.set $k (i32.add (local.get $k) (i32.const 2)))
    (br_if $k2 (i32.lt_u (local.get $k) (i32.const 16)))
  )
)

;; Full HadamardMLP over frame slice [j_start .. j_end): Y[j] += res_scale * HadaMLP(X[j])
;; Each thread uses its own 8256B scratch slice (scratch + tid * 8320)!
(func $hadamard_mlp_range (export "hadamard_mlp_range")
  (param $X i32) (param $hp i32) (param $p1 i32) (param $p2 i32) (param $Y i32) (param $scratch i32)
  (param $j_start i32) (param $j_end i32) (param $res_scale f32)
  (local $j i32) (local $i i32) (local $r i32) (local $xp i32) (local $yp i32)
  (local $zA i32) (local $zB i32) (local $tmp i32) (local $cnd i32) (local $cw i32)
  (local $cvp i32) (local $cup i32) (local $v0 v128) (local $v1 v128) (local $v2 v128) (local $v3 v128)
  (local $vr v128) (local $vx v128)

  (local.set $zA  (local.get $scratch))
  (local.set $zB  (i32.add (local.get $scratch) (i32.const 2048)))
  (local.set $tmp (i32.add (local.get $scratch) (i32.const 4096)))
  (local.set $cnd (i32.add (local.get $scratch) (i32.const 6144)))
  (local.set $cw  (i32.add (local.get $scratch) (i32.const 8192)))
  (local.set $vr  (f32x4.splat (local.get $res_scale)))

  (local.set $j (local.get $j_start))
  (block $jdone
    (loop $jloop
      (br_if $jdone (i32.ge_u (local.get $j) (local.get $j_end)))
      (local.set $xp (i32.add (local.get $X) (i32.shl (local.get $j) (i32.const 11)))) ;; j * 2048
      (local.set $yp (i32.add (local.get $Y) (i32.shl (local.get $j) (i32.const 11))))

      ;; 1. cw[0..7] = softmax(x @ cond_v)
      (local.set $r (i32.const 0))
      (loop $cvl
        (local.set $cvp (i32.add (i32.add (local.get $hp) (i32.const 25600)) (i32.shl (local.get $r) (i32.const 11))))
        (local.set $v0 (v128.const f32x4 0 0 0 0)) (local.set $v1 (v128.const f32x4 0 0 0 0))
        (local.set $v2 (v128.const f32x4 0 0 0 0)) (local.set $v3 (v128.const f32x4 0 0 0 0))
        (local.set $i (i32.const 0))
        (loop $cvdot
          ;;@repeat u = 0..3
          (local.set $v${u} (f32x4.relaxed_madd
            (v128.load offset=${u * 16} align=4 (i32.add (local.get $xp) (local.get $i)))
            (v128.load offset=${u * 16} align=4 (i32.add (local.get $cvp) (local.get $i)))
            (local.get $v${u})))
          ;;@endrepeat
          (local.set $i (i32.add (local.get $i) (i32.const 64)))
          (br_if $cvdot (i32.lt_u (local.get $i) (i32.const 2048)))
        )
        (f32.store (i32.add (local.get $cw) (i32.shl (local.get $r) (i32.const 2)))
          (call $hsum_f32x4 (f32x4.add (f32x4.add (local.get $v0) (local.get $v1)) (f32x4.add (local.get $v2) (local.get $v3)))))
        (local.set $r (i32.add (local.get $r) (i32.const 1)))
        (br_if $cvl (i32.lt_u (local.get $r) (i32.const 8)))
      )
      (call $softmax_inplace (local.get $cw) (i32.const 8))

      ;; 2. cond[0..511] = 1 + sum_{r=0..7} cw[r] * cond_u[r]  AND  zA = d1 * x
      (local.set $i (i32.const 0))
      (loop $cnd_init
        (v128.store align=4 (i32.add (local.get $cnd) (local.get $i)) (v128.const f32x4 1.0 1.0 1.0 1.0))
        (v128.store align=4 (i32.add (local.get $zA) (local.get $i))
          (f32x4.mul (v128.load align=4 (i32.add (local.get $hp) (local.get $i)))
                     (v128.load align=4 (i32.add (local.get $xp) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br_if $cnd_init (i32.lt_u (local.get $i) (i32.const 2048)))
      )
      (local.set $r (i32.const 0))
      (loop $cul
        (local.set $v0 (f32x4.splat (f32.load (i32.add (local.get $cw) (i32.shl (local.get $r) (i32.const 2))))))
        (local.set $cup (i32.add (i32.add (local.get $hp) (i32.const 41984)) (i32.shl (local.get $r) (i32.const 11))))
        (local.set $i (i32.const 0))
        (loop $cuadd
          ;;@repeat u = 0..3
          (v128.store offset=${u * 16} align=4 (i32.add (local.get $cnd) (local.get $i))
            (f32x4.relaxed_madd (local.get $v0) (v128.load offset=${u * 16} align=4 (i32.add (local.get $cup) (local.get $i)))
                               (v128.load offset=${u * 16} align=4 (i32.add (local.get $cnd) (local.get $i)))))
          ;;@endrepeat
          (local.set $i (i32.add (local.get $i) (i32.const 64)))
          (br_if $cuadd (i32.lt_u (local.get $i) (i32.const 2048)))
        )
        (local.set $r (i32.add (local.get $r) (i32.const 1)))
        (br_if $cul (i32.lt_u (local.get $r) (i32.const 8)))
      )

      ;; 3. Stage 1: zB = kron(zA, w1a, w1b); zA[i] = silu(d2[i] * cond[i] * zB[p1[i]] + b2[i])
      (call $kron_16x32 (local.get $zA) (i32.add (local.get $hp) (i32.const 10240)) (i32.add (local.get $hp) (i32.const 11264)) (local.get $tmp) (local.get $zB))
      ;; Permute p1 into tmp, then vectorized silu(d2 * cond * tmp + b2) -> zA
      (local.set $i (i32.const 0))
      (loop $perm1
        (f32.store (i32.add (local.get $tmp) (local.get $i))
          (f32.load (i32.add (local.get $zB) (i32.shl (i32.load (i32.add (local.get $p1) (local.get $i))) (i32.const 2)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br_if $perm1 (i32.lt_u (local.get $i) (i32.const 2048)))
      )
      (local.set $i (i32.const 0))
      (loop $act1
        (local.set $vx (f32x4.relaxed_madd
          (f32x4.mul (v128.load align=4 (i32.add (i32.add (local.get $hp) (i32.const 2048)) (local.get $i)))
                     (v128.load align=4 (i32.add (local.get $cnd) (local.get $i))))
          (v128.load align=4 (i32.add (local.get $tmp) (local.get $i)))
          (v128.load align=4 (i32.add (i32.add (local.get $hp) (i32.const 4096)) (local.get $i)))))
        (v128.store align=4 (i32.add (local.get $zA) (local.get $i)) (call $silu4_f32 (local.get $vx)))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br_if $act1 (i32.lt_u (local.get $i) (i32.const 2048)))
      )

      ;; 4. Stage 2: zB = kron(zA, w2a, w2b); zA[i] = d3[i] * zB[p2[i]]
      (call $kron_16x32 (local.get $zA) (i32.add (local.get $hp) (i32.const 15360)) (i32.add (local.get $hp) (i32.const 16384)) (local.get $tmp) (local.get $zB))
      (local.set $i (i32.const 0))
      (loop $perm2
        (f32.store (i32.add (local.get $tmp) (local.get $i))
          (f32.load (i32.add (local.get $zB) (i32.shl (i32.load (i32.add (local.get $p2) (local.get $i))) (i32.const 2)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br_if $perm2 (i32.lt_u (local.get $i) (i32.const 2048)))
      )
      (local.set $i (i32.const 0))
      (loop $muld3
        (v128.store align=4 (i32.add (local.get $zA) (local.get $i))
          (f32x4.mul (v128.load align=4 (i32.add (i32.add (local.get $hp) (i32.const 6144)) (local.get $i)))
                     (v128.load align=4 (i32.add (local.get $tmp) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br_if $muld3 (i32.lt_u (local.get $i) (i32.const 2048)))
      )

      ;; 5. Stage 3: zB = kron(zA, w3a, w3b); Y[j] += res_scale * d4 * zB
      (call $kron_16x32 (local.get $zA) (i32.add (local.get $hp) (i32.const 20480)) (i32.add (local.get $hp) (i32.const 21504)) (local.get $tmp) (local.get $zB))
      (local.set $i (i32.const 0))
      (loop $addout
        (v128.store align=4 (i32.add (local.get $yp) (local.get $i))
          (f32x4.relaxed_madd
            (f32x4.mul (local.get $vr) (v128.load align=4 (i32.add (i32.add (local.get $hp) (i32.const 8192)) (local.get $i))))
            (v128.load align=4 (i32.add (local.get $zB) (local.get $i)))
            (v128.load align=4 (i32.add (local.get $yp) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br_if $addout (i32.lt_u (local.get $i) (i32.const 2048)))
      )

      (local.set $j (i32.add (local.get $j) (i32.const 1)))
      (br $jloop)
    )
  )
)
