;; SPDX-License-Identifier: Apache-2.0
;; Whistle WAT Engine — Fast 128-pt Walsh-Hadamard Transform + Per-Group Int8 Quantize
;; Normalized by 1/sqrt(128) = 0.08838834764831845 folded into per-group scale!
;; Input:  X [J, K] f32 (K multiple of 128), scratch [512 B]
;; Output: xq [J, K] i8, sx [J, K/128] f32 (includes 1/sqrt(128)), sumx [J, K/128] i32

(func $hsum_i32x4 (param $v v128) (result i32)
  (local.set $v (i32x4.add (local.get $v) (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 (local.get $v) (local.get $v))))
  (local.set $v (i32x4.add (local.get $v) (i8x16.shuffle 4 5 6 7 0 1 2 3 12 13 14 15 8 9 10 11 (local.get $v) (local.get $v))))
  (i32x4.extract_lane 0 (local.get $v))
)

(func $hmax_f32x4 (param $v v128) (result f32)
  (local.set $v (f32x4.pmax (local.get $v) (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 (local.get $v) (local.get $v))))
  (local.set $v (f32x4.pmax (local.get $v) (i8x16.shuffle 4 5 6 7 0 1 2 3 12 13 14 15 8 9 10 11 (local.get $v) (local.get $v))))
  (f32x4.extract_lane 0 (local.get $v))
)

;; In-place 128-point unnormalized WHT on `buf` (128 f32 = 512 bytes, 16-byte aligned)
;; Uses fused 16-pt in-register sub-blocks (stages 0..3) then stages 4, 5, 6.
(func $wht128_inplace (param $buf i32)
  (local $i i32) (local $p i32) (local $p2 i32)
  (local $v0 v128) (local $v1 v128) (local $v2 v128) (local $v3 v128)
  (local $t0 v128) (local $t1 v128)

  ;; Stages 0, 1, 2, 3 fused over 8 blocks of 16 floats (4 v128 each)
  (local.set $i (i32.const 0))
  (loop $s03
    (local.set $p (i32.add (local.get $buf) (local.get $i)))
    (local.set $v0 (v128.load offset=0 align=16 (local.get $p)))
    (local.set $v1 (v128.load offset=16 align=16 (local.get $p)))
    (local.set $v2 (v128.load offset=32 align=16 (local.get $p)))
    (local.set $v3 (v128.load offset=48 align=16 (local.get $p)))
    ;;@expand WHT4_INREG($v0, $t0, $t1)
    ;;@expand WHT4_INREG($v1, $t0, $t1)
    ;;@expand WHT4_INREG($v2, $t0, $t1)
    ;;@expand WHT4_INREG($v3, $t0, $t1)
    ;; Stage 2 (stride 4): (v0,v1), (v2,v3)
    ;;@expand BFLY_F32X4($v0, $v1, $t0)
    ;;@expand BFLY_F32X4($v2, $v3, $t0)
    ;; Stage 3 (stride 8): (v0,v2), (v1,v3)
    ;;@expand BFLY_F32X4($v0, $v2, $t0)
    ;;@expand BFLY_F32X4($v1, $v3, $t0)
    (v128.store offset=0 align=16 (local.get $p) (local.get $v0))
    (v128.store offset=16 align=16 (local.get $p) (local.get $v1))
    (v128.store offset=32 align=16 (local.get $p) (local.get $v2))
    (v128.store offset=48 align=16 (local.get $p) (local.get $v3))
    (local.set $i (i32.add (local.get $i) (i32.const 64)))
    (br_if $s03 (i32.lt_u (local.get $i) (i32.const 512)))
  )

  ;; Stages 4, 5, 6 fused across the 8 blocks of 16 floats (4 lanes processed at a time: j = 0,16,32,48)
  ;; Wait: loading 8 vectors at stride 64 (4 floats each) fits in 8+1 = 9 v128 locals! ZERO memory round-trips for stages 4,5,6!
  (local.set $i (i32.const 0))
  (loop $s46
    (local.set $p (i32.add (local.get $buf) (local.get $i)))
    ;; First half: blocks 0,1,2,3 (offsets 0, 64, 128, 192) -> v0..v3
    (local.set $v0 (v128.load offset=0 align=16 (local.get $p)))
    (local.set $v1 (v128.load offset=64 align=16 (local.get $p)))
    (local.set $v2 (v128.load offset=128 align=16 (local.get $p)))
    (local.set $v3 (v128.load offset=192 align=16 (local.get $p)))
    ;; Stage 4 (stride 16) + Stage 5 (stride 32) on first half
    ;;@expand BFLY_F32X4($v0, $v1, $t0)
    ;;@expand BFLY_F32X4($v2, $v3, $t0)
    ;;@expand BFLY_F32X4($v0, $v2, $t0)
    ;;@expand BFLY_F32X4($v1, $v3, $t0)
    (v128.store offset=0 align=16 (local.get $p) (local.get $v0))
    (v128.store offset=64 align=16 (local.get $p) (local.get $v1))
    (v128.store offset=128 align=16 (local.get $p) (local.get $v2))
    (v128.store offset=192 align=16 (local.get $p) (local.get $v3))

    ;; Second half: blocks 4,5,6,7 (offsets 256, 320, 384, 448)
    (local.set $p2 (i32.add (local.get $p) (i32.const 256)))
    (local.set $v0 (v128.load offset=0 align=16 (local.get $p2)))
    (local.set $v1 (v128.load offset=64 align=16 (local.get $p2)))
    (local.set $v2 (v128.load offset=128 align=16 (local.get $p2)))
    (local.set $v3 (v128.load offset=192 align=16 (local.get $p2)))
    ;; Stage 4 + Stage 5 on second half
    ;;@expand BFLY_F32X4($v0, $v1, $t0)
    ;;@expand BFLY_F32X4($v2, $v3, $t0)
    ;;@expand BFLY_F32X4($v0, $v2, $t0)
    ;;@expand BFLY_F32X4($v1, $v3, $t0)

    ;; Stage 6 (stride 64): butterfly (first half, second half)
    ;;@repeat b = 0..3
    (local.set $t0 (v128.load offset=${b * 64} align=16 (local.get $p)))
    (v128.store offset=${b * 64} align=16 (local.get $p) (f32x4.add (local.get $t0) (local.get $v${b})))
    (v128.store offset=${b * 64} align=16 (local.get $p2) (f32x4.sub (local.get $t0) (local.get $v${b})))
    ;;@endrepeat

    (local.set $i (i32.add (local.get $i) (i32.const 16)))
    (br_if $s46 (i32.lt_u (local.get $i) (i32.const 64)))
  )
)

;; Range worker for WHT-128 per group + per-group int8 quantize (scale includes 1/sqrt(128))
;; Processes flat group range [g_start .. g_end) where each group is 128 floats (512B input -> 128B i8 output)
(func $wht128_quant_range
  (param $X i32) (param $scratch i32) (param $xq i32) (param $sx i32) (param $sumx i32)
  (param $g_start i32) (param $g_end i32)
  (local $g i32) (local $xp i32) (local $qp i32) (local $i i32)
  (local $m f32) (local $inv f32)
  (local $vm v128) (local $vinv v128) (local $vsum v128)
  (local $i0 v128) (local $i1 v128) (local $i2 v128) (local $i3 v128)

  (local.set $g (local.get $g_start))
  (block $done
    (loop $gloop
      (br_if $done (i32.ge_u (local.get $g) (local.get $g_end)))
      (local.set $xp (i32.add (local.get $X) (i32.shl (local.get $g) (i32.const 9))))  ;; g * 512 bytes
      (local.set $qp (i32.add (local.get $xq) (i32.shl (local.get $g) (i32.const 7)))) ;; g * 128 bytes
      (memory.copy (local.get $scratch) (local.get $xp) (i32.const 512))
      (call $wht128_inplace (local.get $scratch))

      ;; Find absmax across 128 floats (8 iterations of 4 v128)
      (local.set $vm (v128.const f32x4 1e-20 1e-20 1e-20 1e-20))
      (local.set $i (i32.const 0))
      (loop $mloop
        (local.set $vm (f32x4.pmax (local.get $vm) (f32x4.abs (v128.load offset=0 align=16 (i32.add (local.get $scratch) (local.get $i))))))
        (local.set $vm (f32x4.pmax (local.get $vm) (f32x4.abs (v128.load offset=16 align=16 (i32.add (local.get $scratch) (local.get $i))))))
        (local.set $vm (f32x4.pmax (local.get $vm) (f32x4.abs (v128.load offset=32 align=16 (i32.add (local.get $scratch) (local.get $i))))))
        (local.set $vm (f32x4.pmax (local.get $vm) (f32x4.abs (v128.load offset=48 align=16 (i32.add (local.get $scratch) (local.get $i))))))
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br_if $mloop (i32.lt_u (local.get $i) (i32.const 512)))
      )
      (local.set $m (call $hmax_f32x4 (local.get $vm)))
      (local.set $inv (f32.div (f32.const 127.0) (local.get $m)))
      (local.set $vinv (f32x4.splat (local.get $inv)))
      ;; sx[g] = (m / 127.0) / sqrt(128) = m * 0.0006959712413253421
      (f32.store (i32.add (local.get $sx) (i32.shl (local.get $g) (i32.const 2)))
        (f32.mul (local.get $m) (f32.const 0.0006959712413253421)))

      ;; Quantize 128 floats -> 128 i8 + accumulate group sum
      (local.set $vsum (v128.const i32x4 0 0 0 0))
      (local.set $i (i32.const 0))
      (loop $qloop
        (local.set $xp (i32.add (local.get $scratch) (i32.shl (local.get $i) (i32.const 2))))
        ;;@repeat q = 0..3
        ;;@expand QUANT_ROUND4($xp, ${q * 16}, $vinv, $i${q})
        ;;@endrepeat
        (local.set $vsum (i32x4.add (local.get $vsum) (i32x4.add (i32x4.add (local.get $i0) (local.get $i1)) (i32x4.add (local.get $i2) (local.get $i3)))))
        (v128.store align=16 (i32.add (local.get $qp) (local.get $i))
          (i8x16.narrow_i16x8_s (i16x8.narrow_i32x4_s (local.get $i0) (local.get $i1))
                                (i16x8.narrow_i32x4_s (local.get $i2) (local.get $i3))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br_if $qloop (i32.lt_u (local.get $i) (i32.const 128)))
      )
      (i32.store (i32.add (local.get $sumx) (i32.shl (local.get $g) (i32.const 2))) (call $hsum_i32x4 (local.get $vsum)))
      (local.set $g (i32.add (local.get $g) (i32.const 1)))
      (br $gloop)
    )
  )
)

;; Exported: WHT-128 per group + per-group int8 quantize (scale includes 1/sqrt(128))
;; X: [J, K] f32, scratch: 512B aligned, xq: [J, K] i8, sx: [J, K/128] f32, sumx: [J, K/128] i32
(func $wht128_quant_groups (export "wht128_quant_groups")
  (param $X i32) (param $scratch i32) (param $xq i32) (param $sx i32) (param $sumx i32)
  (param $J i32) (param $K i32)
  (call $wht128_quant_range (local.get $X) (local.get $scratch) (local.get $xq) (local.get $sx) (local.get $sumx)
    (i32.const 0) (i32.mul (local.get $J) (i32.shr_u (local.get $K) (i32.const 7))))
)

;; Exported: Per-row int8 quantize (no WHT, for original-basis U7 panel GEMM K2)
(func (export "quant_rows")
  (param $X i32) (param $xq i32) (param $sx i32) (param $sumx i32) (param $J i32) (param $K i32)
  (local $j i32) (local $i i32) (local $xp i32) (local $qp i32) (local $k4 i32)
  (local $m f32) (local $inv f32)
  (local $vm v128) (local $vinv v128) (local $vsum v128)
  (local $i0 v128) (local $i1 v128) (local $i2 v128) (local $i3 v128)
  (local.set $k4 (i32.shl (local.get $K) (i32.const 2)))
  (local.set $j (i32.const 0))
  (block $done
    (loop $jloop
      (br_if $done (i32.ge_u (local.get $j) (local.get $J)))
      (local.set $xp (i32.add (local.get $X) (i32.mul (local.get $j) (local.get $k4))))
      (local.set $qp (i32.add (local.get $xq) (i32.mul (local.get $j) (local.get $K))))
      (local.set $vm (v128.const f32x4 1e-20 1e-20 1e-20 1e-20))
      (local.set $i (i32.const 0))
      (loop $mloop
        (local.set $vm (f32x4.pmax (local.get $vm) (f32x4.abs (v128.load offset=0 align=16 (i32.add (local.get $xp) (local.get $i))))))
        (local.set $vm (f32x4.pmax (local.get $vm) (f32x4.abs (v128.load offset=16 align=16 (i32.add (local.get $xp) (local.get $i))))))
        (local.set $vm (f32x4.pmax (local.get $vm) (f32x4.abs (v128.load offset=32 align=16 (i32.add (local.get $xp) (local.get $i))))))
        (local.set $vm (f32x4.pmax (local.get $vm) (f32x4.abs (v128.load offset=48 align=16 (i32.add (local.get $xp) (local.get $i))))))
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br_if $mloop (i32.lt_u (local.get $i) (local.get $k4)))
      )
      (local.set $m (call $hmax_f32x4 (local.get $vm)))
      (local.set $inv (f32.div (f32.const 127.0) (local.get $m)))
      (local.set $vinv (f32x4.splat (local.get $inv)))
      (f32.store (i32.add (local.get $sx) (i32.shl (local.get $j) (i32.const 2))) (f32.mul (local.get $m) (f32.const 0.007874015748031496)))
      (local.set $vsum (v128.const i32x4 0 0 0 0))
      (local.set $i (i32.const 0))
      (loop $qloop
        ;;@repeat q = 0..3
        ;;@expand QUANT_ROUND4($xp, ${q * 16}, $vinv, $i${q})
        ;;@endrepeat
        (local.set $vsum (i32x4.add (local.get $vsum) (i32x4.add (i32x4.add (local.get $i0) (local.get $i1)) (i32x4.add (local.get $i2) (local.get $i3)))))
        (v128.store align=16 (i32.add (local.get $qp) (local.get $i))
          (i8x16.narrow_i16x8_s (i16x8.narrow_i32x4_s (local.get $i0) (local.get $i1))
                                (i16x8.narrow_i32x4_s (local.get $i2) (local.get $i3))))
        (local.set $xp (i32.add (local.get $xp) (i32.const 64)))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br_if $qloop (i32.lt_u (local.get $i) (local.get $K)))
      )
      (i32.store (i32.add (local.get $sumx) (i32.shl (local.get $j) (i32.const 2))) (call $hsum_i32x4 (local.get $vsum)))
      (local.set $j (i32.add (local.get $j) (i32.const 1)))
      (br $jloop)
    )
  )
)
