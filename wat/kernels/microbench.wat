;; SPDX-License-Identifier: Apache-2.0
;; Whistle WAT Engine — Competing Relaxed-SIMD Matmul Microkernels (Hypothesis H1)
;;   K1: f32_fma_4x2     — Pure FP32 f32x4.relaxed_madd (4 bytes/weight)
;;   K2: u7_panel_4x2    — Original-basis panel-packed U7 x I8 relaxed_dot (1 byte/weight)
;;   K2v: u7_gemv_8x1    — Original-basis 8-row U7 x I8 GEMV for J=1 (1 byte/weight)
;;   K3: cq2_swiz_4x1    — Hadamard-domain 2-bit packed -> i8x16.relaxed_swizzle -> relaxed_dot (0.25 bytes/weight!)
;;   K3m: cq2_swiz_4x2   — Hadamard-domain 2-bit packed -> swizzle -> 4x2 GEMM (0.25 bytes/weight!)
;;   K4: cq4_swiz_4x1    — Hadamard-domain 4-bit packed -> i8x16.relaxed_swizzle -> relaxed_dot (0.50 bytes/weight!)

(module
  (import "env" "memory" (memory 1 32768 shared))

  ;;@include "../common/macros.wat"
  ;;@include "../common/wht.wat"

  ;; ==========================================================================
  ;; K1: FP32 Relaxed FMA 4x2 GEMM (W layout: [N, K] row-major f32)
  ;; ==========================================================================
  (func (export "k1_f32_4x2")
    (param $W i32) (param $X i32) (param $Y i32) (param $N i32) (param $J i32) (param $K i32)
    (local $o i32) (local $j i32) (local $k i32) (local $k4 i32) (local $n4 i32)
    (local $w0 i32) (local $w1 i32) (local $w2 i32) (local $w3 i32)
    (local $x0 i32) (local $x1 i32) (local $y0 i32)
    (local $a00 v128) (local $a01 v128) (local $a10 v128) (local $a11 v128)
    (local $a20 v128) (local $a21 v128) (local $a30 v128) (local $a31 v128)
    (local $vx0 v128) (local $vx1 v128) (local $vw v128)

    (local.set $k4 (i32.shl (local.get $K) (i32.const 2)))
    (local.set $n4 (i32.shl (local.get $N) (i32.const 2)))
    (local.set $o (i32.const 0))
    (loop $oloop
      (local.set $w0 (i32.add (local.get $W) (i32.mul (local.get $o) (local.get $k4))))
      (local.set $w1 (i32.add (local.get $w0) (local.get $k4)))
      (local.set $w2 (i32.add (local.get $w1) (local.get $k4)))
      (local.set $w3 (i32.add (local.get $w2) (local.get $k4)))
      (local.set $j (i32.const 0))
      (local.set $y0 (i32.add (local.get $Y) (i32.shl (local.get $o) (i32.const 2))))

      (block $j2done
        (loop $j2loop
          (br_if $j2done (i32.gt_u (i32.add (local.get $j) (i32.const 2)) (local.get $J)))
          (local.set $x0 (i32.add (local.get $X) (i32.mul (local.get $j) (local.get $k4))))
          (local.set $x1 (i32.add (local.get $x0) (local.get $k4)))
          (local.set $a00 (v128.const f32x4 0 0 0 0)) (local.set $a01 (v128.const f32x4 0 0 0 0))
          (local.set $a10 (v128.const f32x4 0 0 0 0)) (local.set $a11 (v128.const f32x4 0 0 0 0))
          (local.set $a20 (v128.const f32x4 0 0 0 0)) (local.set $a21 (v128.const f32x4 0 0 0 0))
          (local.set $a30 (v128.const f32x4 0 0 0 0)) (local.set $a31 (v128.const f32x4 0 0 0 0))
          (local.set $k (i32.const 0))
          (loop $kloop
            (local.set $vx0 (v128.load align=16 (i32.add (local.get $x0) (local.get $k))))
            (local.set $vx1 (v128.load align=16 (i32.add (local.get $x1) (local.get $k))))
            ;;@repeat r = 0..3
            (local.set $vw (v128.load align=16 (i32.add (local.get $w${r}) (local.get $k))))
            (local.set $a${r}0 (f32x4.relaxed_madd (local.get $vx0) (local.get $vw) (local.get $a${r}0)))
            (local.set $a${r}1 (f32x4.relaxed_madd (local.get $vx1) (local.get $vw) (local.get $a${r}1)))
            ;;@endrepeat
            (local.set $k (i32.add (local.get $k) (i32.const 16)))
            (br_if $kloop (i32.lt_u (local.get $k) (local.get $k4)))
          )
          ;;@expand HSUM4_F32($a00, $a10, $a20, $a30)
          ;;@expand HSUM4_F32($a01, $a11, $a21, $a31)
          (v128.store align=16 (local.get $y0) (local.get $a00))
          (v128.store align=16 (i32.add (local.get $y0) (local.get $n4)) (local.get $a01))
          (local.set $y0 (i32.add (local.get $y0) (i32.shl (local.get $n4) (i32.const 1))))
          (local.set $j (i32.add (local.get $j) (i32.const 2)))
          (br $j2loop)
        )
      )
      (if (i32.lt_u (local.get $j) (local.get $J))
        (then
          (local.set $x0 (i32.add (local.get $X) (i32.mul (local.get $j) (local.get $k4))))
          (local.set $a00 (v128.const f32x4 0 0 0 0)) (local.set $a10 (v128.const f32x4 0 0 0 0))
          (local.set $a20 (v128.const f32x4 0 0 0 0)) (local.set $a30 (v128.const f32x4 0 0 0 0))
          (local.set $k (i32.const 0))
          (loop $k1
            (local.set $vx0 (v128.load align=16 (i32.add (local.get $x0) (local.get $k))))
            ;;@repeat r = 0..3
            (local.set $a${r}0 (f32x4.relaxed_madd (local.get $vx0) (v128.load align=16 (i32.add (local.get $w${r}) (local.get $k))) (local.get $a${r}0)))
            ;;@endrepeat
            (local.set $k (i32.add (local.get $k) (i32.const 16)))
            (br_if $k1 (i32.lt_u (local.get $k) (local.get $k4)))
          )
          ;;@expand HSUM4_F32($a00, $a10, $a20, $a30)
          (v128.store align=16 (local.get $y0) (local.get $a00))
        )
      )
      (local.set $o (i32.add (local.get $o) (i32.const 4)))
      (br_if $oloop (i32.lt_u (local.get $o) (local.get $N)))
    )
  )

  ;; ==========================================================================
  ;; K2: Panel-Packed U7 x I8 4x2 GEMM (W layout: [N/4, K/16, 4, 16] u7, bias=64)
  ;;     1 byte/weight, ZERO WHT, ZERO unpack, L1-resident panel outer loop!
  ;; ==========================================================================
  (func (export "k2_u7_panel_4x2")
    (param $W i32) (param $xq i32) (param $sx i32) (param $sumx i32) (param $sw i32) (param $Y i32)
    (param $N i32) (param $J i32) (param $K i32)
    (local $o i32) (local $j i32) (local $n4 i32) (local $pbytes i32)
    (local $wp_base i32) (local $wp i32) (local $x0 i32) (local $x1 i32) (local $x0e i32)
    (local $y0 i32) (local $swp i32) (local $bx0 i32) (local $bx1 i32)
    (local $sx0 f32) (local $sx1 f32)
    (local $a00 v128) (local $a01 v128) (local $a10 v128) (local $a11 v128)
    (local $a20 v128) (local $a21 v128) (local $a30 v128) (local $a31 v128)
    (local $vx0 v128) (local $vx1 v128) (local $vw v128)

    (local.set $n4 (i32.shl (local.get $N) (i32.const 2)))
    (local.set $pbytes (i32.shl (local.get $K) (i32.const 2)))
    (local.set $wp_base (local.get $W))
    (local.set $swp (local.get $sw))
    (local.set $o (i32.const 0))

    (loop $oloop
      (local.set $j (i32.const 0))
      (local.set $y0 (i32.add (local.get $Y) (local.get $o)))
      (block $j2done
        (loop $j2loop
          (br_if $j2done (i32.gt_u (i32.add (local.get $j) (i32.const 2)) (local.get $J)))
          (local.set $sx0 (f32.load (i32.add (local.get $sx) (i32.shl (local.get $j) (i32.const 2)))))
          (local.set $sx1 (f32.load offset=4 (i32.add (local.get $sx) (i32.shl (local.get $j) (i32.const 2)))))
          (local.set $bx0 (i32.shl (i32.load (i32.add (local.get $sumx) (i32.shl (local.get $j) (i32.const 2)))) (i32.const 6)))
          (local.set $bx1 (i32.shl (i32.load offset=4 (i32.add (local.get $sumx) (i32.shl (local.get $j) (i32.const 2)))) (i32.const 6)))
          (local.set $x0 (i32.add (local.get $xq) (i32.mul (local.get $j) (local.get $K))))
          (local.set $x1 (i32.add (local.get $x0) (local.get $K)))
          (local.set $x0e (i32.add (local.get $x0) (local.get $K)))
          (local.set $wp (local.get $wp_base))
          (local.set $a00 (v128.const i32x4 0 0 0 0)) (local.set $a01 (v128.const i32x4 0 0 0 0))
          (local.set $a10 (v128.const i32x4 0 0 0 0)) (local.set $a11 (v128.const i32x4 0 0 0 0))
          (local.set $a20 (v128.const i32x4 0 0 0 0)) (local.set $a21 (v128.const i32x4 0 0 0 0))
          (local.set $a30 (v128.const i32x4 0 0 0 0)) (local.set $a31 (v128.const i32x4 0 0 0 0))
          (loop $kloop
            ;;@repeat s = 0..3
            (local.set $vx0 (v128.load offset=${s * 16} align=16 (local.get $x0)))
            (local.set $vx1 (v128.load offset=${s * 16} align=16 (local.get $x1)))
            ;;@repeat r = 0..3
            (local.set $vw (v128.load offset=${s * 64 + r * 16} align=16 (local.get $wp)))
            (local.set $a${r}0 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx0) (local.get $vw) (local.get $a${r}0)))
            (local.set $a${r}1 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx1) (local.get $vw) (local.get $a${r}1)))
            ;;@endrepeat
            ;;@endrepeat
            (local.set $x0 (i32.add (local.get $x0) (i32.const 64)))
            (local.set $x1 (i32.add (local.get $x1) (i32.const 64)))
            (local.set $wp (i32.add (local.get $wp) (i32.const 256)))
            (br_if $kloop (i32.lt_u (local.get $x0) (local.get $x0e)))
          )
          ;;@expand HSUM4($a00, $a10, $a20, $a30)
          ;;@expand HSUM4($a01, $a11, $a21, $a31)
          (local.set $vw (v128.load align=16 (local.get $swp)))
          (v128.store align=16 (local.get $y0)
            (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a00) (i32x4.splat (local.get $bx0))))
                       (f32x4.mul (f32x4.splat (local.get $sx0)) (local.get $vw))))
          (v128.store align=16 (i32.add (local.get $y0) (local.get $n4))
            (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a01) (i32x4.splat (local.get $bx1))))
                       (f32x4.mul (f32x4.splat (local.get $sx1)) (local.get $vw))))
          (local.set $y0 (i32.add (local.get $y0) (i32.shl (local.get $n4) (i32.const 1))))
          (local.set $j (i32.add (local.get $j) (i32.const 2)))
          (br $j2loop)
        )
      )
      (if (i32.lt_u (local.get $j) (local.get $J))
        (then
          (local.set $sx0 (f32.load (i32.add (local.get $sx) (i32.shl (local.get $j) (i32.const 2)))))
          (local.set $bx0 (i32.shl (i32.load (i32.add (local.get $sumx) (i32.shl (local.get $j) (i32.const 2)))) (i32.const 6)))
          (local.set $x0 (i32.add (local.get $xq) (i32.mul (local.get $j) (local.get $K))))
          (local.set $x0e (i32.add (local.get $x0) (local.get $K)))
          (local.set $wp (local.get $wp_base))
          (local.set $a00 (v128.const i32x4 0 0 0 0)) (local.set $a10 (v128.const i32x4 0 0 0 0))
          (local.set $a20 (v128.const i32x4 0 0 0 0)) (local.set $a30 (v128.const i32x4 0 0 0 0))
          (loop $k1
            ;;@repeat s = 0..3
            (local.set $vx0 (v128.load offset=${s * 16} align=16 (local.get $x0)))
            ;;@repeat r = 0..3
            (local.set $a${r}0 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx0) (v128.load offset=${s * 64 + r * 16} align=16 (local.get $wp)) (local.get $a${r}0)))
            ;;@endrepeat
            ;;@endrepeat
            (local.set $x0 (i32.add (local.get $x0) (i32.const 64)))
            (local.set $wp (i32.add (local.get $wp) (i32.const 256)))
            (br_if $k1 (i32.lt_u (local.get $x0) (local.get $x0e)))
          )
          ;;@expand HSUM4($a00, $a10, $a20, $a30)
          (v128.store align=16 (local.get $y0)
            (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a00) (i32x4.splat (local.get $bx0))))
                       (f32x4.mul (f32x4.splat (local.get $sx0)) (v128.load align=16 (local.get $swp)))))
        )
      )
      (local.set $wp_base (i32.add (local.get $wp_base) (local.get $pbytes)))
      (local.set $swp (i32.add (local.get $swp) (i32.const 16)))
      (local.set $o (i32.add (local.get $o) (i32.const 16)))
      (br_if $oloop (i32.lt_u (local.get $o) (local.get $n4)))
    )
  )

  ;; ==========================================================================
  ;; K2v: 8-row U7 x I8 GEMV for J=1 (W layout: [N/8, K/16, 8, 16] u7, bias=64)
  ;;      Amortizes x loads over 8 rows with 10 v128 locals (zero spills!)
  ;; ==========================================================================
  (func (export "k2_u7_gemv_8x1")
    (param $W i32) (param $xq i32) (param $sx0 f32) (param $sumx0 i32) (param $sw i32) (param $Y i32)
    (param $N i32) (param $K i32)
    (local $o i32) (local $n4 i32) (local $wp i32) (local $x0 i32) (local $x0e i32)
    (local $vbx v128) (local $vsx v128) (local $vx v128)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)
    (local $a4 v128) (local $a5 v128) (local $a6 v128) (local $a7 v128)

    (local.set $n4 (i32.shl (local.get $N) (i32.const 2)))
    (local.set $vbx (i32x4.splat (i32.shl (local.get $sumx0) (i32.const 6))))
    (local.set $vsx (f32x4.splat (local.get $sx0)))
    (local.set $wp (local.get $W))
    (local.set $x0e (i32.add (local.get $xq) (local.get $K)))
    (local.set $o (i32.const 0))

    (loop $oloop
      (local.set $x0 (local.get $xq))
      (local.set $a0 (v128.const i32x4 0 0 0 0)) (local.set $a1 (v128.const i32x4 0 0 0 0))
      (local.set $a2 (v128.const i32x4 0 0 0 0)) (local.set $a3 (v128.const i32x4 0 0 0 0))
      (local.set $a4 (v128.const i32x4 0 0 0 0)) (local.set $a5 (v128.const i32x4 0 0 0 0))
      (local.set $a6 (v128.const i32x4 0 0 0 0)) (local.set $a7 (v128.const i32x4 0 0 0 0))
      (loop $kloop
        ;;@repeat s = 0..1
        (local.set $vx (v128.load offset=${s * 16} align=16 (local.get $x0)))
        ;;@repeat r = 0..7
        (local.set $a${r} (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx) (v128.load offset=${s * 128 + r * 16} align=16 (local.get $wp)) (local.get $a${r})))
        ;;@endrepeat
        ;;@endrepeat
        (local.set $x0 (i32.add (local.get $x0) (i32.const 32)))
        (local.set $wp (i32.add (local.get $wp) (i32.const 256)))
        (br_if $kloop (i32.lt_u (local.get $x0) (local.get $x0e)))
      )
      ;;@expand HSUM4($a0, $a1, $a2, $a3)
      ;;@expand HSUM4($a4, $a5, $a6, $a7)
      (v128.store offset=0 align=16 (i32.add (local.get $Y) (local.get $o))
        (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a0) (local.get $vbx)))
                   (f32x4.mul (local.get $vsx) (v128.load offset=0 align=16 (i32.add (local.get $sw) (local.get $o))))))
      (v128.store offset=16 align=16 (i32.add (local.get $Y) (local.get $o))
        (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a4) (local.get $vbx)))
                   (f32x4.mul (local.get $vsx) (v128.load offset=16 align=16 (i32.add (local.get $sw) (local.get $o))))))
      (local.set $o (i32.add (local.get $o) (i32.const 32)))
      (br_if $oloop (i32.lt_u (local.get $o) (local.get $n4)))
    )
  )

  ;; ==========================================================================
  ;; K3: Hadamard-Domain CQ-2bit In-Register Swizzle -> Relaxed Dot GEMV (4x1)
  ;;     0.25 bytes/weight! Exact cb2 = {-10, -3, +3, +10} + 10 = {0, 7, 13, 20}!
  ;;     W layout: [N/4, K/128, 2_halves, 4_rows, 16_bytes]
  ;;       Each 16-byte chunk holds 64 2-bit codes for one row:
  ;;       bits[1:0] -> elems 0..15, bits[3:2] -> 16..31, bits[5:4] -> 32..47, bits[7:6] -> 48..63
  ;;     norms layout: [N/4, K/128, 4_rows] f32 (pre-multiplied by cb2_step = 0.013340986)
  ;;     xq: [K] i8 (WHT-rotated!), sx: [K/128] f32, sumx: [K/128] i32
  ;; ==========================================================================
  (func (export "k3_cq2_swiz_gemv_4x1")
    (param $W i32) (param $norms i32) (param $xq i32) (param $sx i32) (param $sumx i32) (param $Y i32)
    (param $N i32) (param $K i32)
    (local $o i32) (local $n4 i32) (local $ng i32) (local $g i32)
    (local $wp i32) (local $np i32) (local $xp i32)
    (local $cb v128) (local $m03 v128) (local $yout v128) (local $raw v128)
    (local $vx0 v128) (local $vx1 v128) (local $vx2 v128) (local $vx3 v128)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)

    (local.set $n4 (i32.shl (local.get $N) (i32.const 2)))
    (local.set $ng (i32.shr_u (local.get $K) (i32.const 7)))
    ;; cb2_u7 = {0, 7, 13, 20} (bias = 10)
    (local.set $cb (v128.const i8x16 0 7 13 20 0 0 0 0 0 0 0 0 0 0 0 0))
    (local.set $m03 (v128.const i8x16 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3))
    (local.set $wp (local.get $W))
    (local.set $np (local.get $norms))
    (local.set $o (i32.const 0))

    (loop $oloop
      (local.set $yout (v128.const f32x4 0 0 0 0))
      (local.set $xp (local.get $xq))
      (local.set $g (i32.const 0))
      (loop $gloop
        (local.set $a0 (v128.const i32x4 0 0 0 0)) (local.set $a1 (v128.const i32x4 0 0 0 0))
        (local.set $a2 (v128.const i32x4 0 0 0 0)) (local.set $a3 (v128.const i32x4 0 0 0 0))
        ;; Two 64-weight halves = 128 weights
        ;;@repeat h = 0..1
        (local.set $vx0 (v128.load offset=${h * 64 + 0} align=16 (local.get $xp)))
        (local.set $vx1 (v128.load offset=${h * 64 + 16} align=16 (local.get $xp)))
        (local.set $vx2 (v128.load offset=${h * 64 + 32} align=16 (local.get $xp)))
        (local.set $vx3 (v128.load offset=${h * 64 + 48} align=16 (local.get $xp)))
        ;;@repeat r = 0..3
        (local.set $raw (v128.load offset=${h * 64 + r * 16} align=16 (local.get $wp)))
        (local.set $a${r} (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx0) (i8x16.relaxed_swizzle (local.get $cb) (v128.and (local.get $raw) (local.get $m03))) (local.get $a${r})))
        (local.set $a${r} (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx1) (i8x16.relaxed_swizzle (local.get $cb) (v128.and (i16x8.shr_u (local.get $raw) (i32.const 2)) (local.get $m03))) (local.get $a${r})))
        (local.set $a${r} (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx2) (i8x16.relaxed_swizzle (local.get $cb) (v128.and (i16x8.shr_u (local.get $raw) (i32.const 4)) (local.get $m03))) (local.get $a${r})))
        (local.set $a${r} (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx3) (i8x16.relaxed_swizzle (local.get $cb) (v128.and (i16x8.shr_u (local.get $raw) (i32.const 6)) (local.get $m03))) (local.get $a${r})))
        ;;@endrepeat
        ;;@endrepeat
        ;;@expand HSUM4($a0, $a1, $a2, $a3)
        ;; Subtract bias 10 * sumx[g], multiply by sx[g] * norm[4], FMA into yout
        (local.set $yout
          (f32x4.relaxed_madd
            (f32x4.convert_i32x4_s (i32x4.sub (local.get $a0) (i32x4.splat (i32.mul (i32.load (i32.add (local.get $sumx) (i32.shl (local.get $g) (i32.const 2)))) (i32.const 10)))))
            (f32x4.mul (f32x4.splat (f32.load (i32.add (local.get $sx) (i32.shl (local.get $g) (i32.const 2)))))
                       (v128.load align=16 (local.get $np)))
            (local.get $yout)))
        (local.set $xp (i32.add (local.get $xp) (i32.const 128)))
        (local.set $wp (i32.add (local.get $wp) (i32.const 128)))
        (local.set $np (i32.add (local.get $np) (i32.const 16)))
        (local.set $g (i32.add (local.get $g) (i32.const 1)))
        (br_if $gloop (i32.lt_u (local.get $g) (local.get $ng)))
      )
      (v128.store align=16 (i32.add (local.get $Y) (local.get $o)) (local.get $yout))
      (local.set $o (i32.add (local.get $o) (i32.const 16)))
      (br_if $oloop (i32.lt_u (local.get $o) (local.get $n4)))
    )
  )

  ;; ==========================================================================
  ;; K3m: Hadamard-Domain CQ-2bit Swizzle -> Relaxed Dot 4x2 GEMM (for J >= 2!)
  ;;      Amortizes each swizzled weight vector across TWO frames x0, x1!
  ;; ==========================================================================
  (func (export "k3_cq2_swiz_4x2")
    (param $W i32) (param $norms i32) (param $xq i32) (param $sx i32) (param $sumx i32) (param $Y i32)
    (param $N i32) (param $J i32) (param $K i32)
    (local $o i32) (local $j i32) (local $g i32) (local $n4 i32) (local $ng i32) (local $ng4 i32)
    (local $wp_base i32) (local $np_base i32) (local $wp i32) (local $np i32)
    (local $x0 i32) (local $x1 i32) (local $y0 i32) (local $sxp0 i32) (local $sxp1 i32) (local $sump0 i32) (local $sump1 i32)
    (local $cb v128) (local $m03 v128) (local $raw v128) (local $vw v128) (local $yout0 v128) (local $yout1 v128)
    (local $a00 v128) (local $a01 v128) (local $a10 v128) (local $a11 v128)
    (local $a20 v128) (local $a21 v128) (local $a30 v128) (local $a31 v128)

    (local.set $n4 (i32.shl (local.get $N) (i32.const 2)))
    (local.set $ng (i32.shr_u (local.get $K) (i32.const 7)))
    (local.set $ng4 (i32.shl (local.get $ng) (i32.const 2)))
    (local.set $cb (v128.const i8x16 0 7 13 20 0 0 0 0 0 0 0 0 0 0 0 0))
    (local.set $m03 (v128.const i8x16 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3))
    (local.set $wp_base (local.get $W))
    (local.set $np_base (local.get $norms))
    (local.set $o (i32.const 0))

    (loop $oloop
      (local.set $j (i32.const 0))
      (local.set $y0 (i32.add (local.get $Y) (local.get $o)))
      (block $j2done
        (loop $j2loop
          (br_if $j2done (i32.gt_u (i32.add (local.get $j) (i32.const 2)) (local.get $J)))
          (local.set $x0 (i32.add (local.get $xq) (i32.mul (local.get $j) (local.get $K))))
          (local.set $x1 (i32.add (local.get $x0) (local.get $K)))
          (local.set $sxp0 (i32.add (local.get $sx) (i32.mul (local.get $j) (local.get $ng4))))
          (local.set $sxp1 (i32.add (local.get $sxp0) (local.get $ng4)))
          (local.set $sump0 (i32.add (local.get $sumx) (i32.mul (local.get $j) (local.get $ng4))))
          (local.set $sump1 (i32.add (local.get $sump0) (local.get $ng4)))
          (local.set $wp (local.get $wp_base))
          (local.set $np (local.get $np_base))
          (local.set $yout0 (v128.const f32x4 0 0 0 0))
          (local.set $yout1 (v128.const f32x4 0 0 0 0))
          (local.set $g (i32.const 0))
          (loop $gloop
            (local.set $a00 (v128.const i32x4 0 0 0 0)) (local.set $a01 (v128.const i32x4 0 0 0 0))
            (local.set $a10 (v128.const i32x4 0 0 0 0)) (local.set $a11 (v128.const i32x4 0 0 0 0))
            (local.set $a20 (v128.const i32x4 0 0 0 0)) (local.set $a21 (v128.const i32x4 0 0 0 0))
            (local.set $a30 (v128.const i32x4 0 0 0 0)) (local.set $a31 (v128.const i32x4 0 0 0 0))
            ;;@repeat h = 0..1
            ;;@repeat r = 0..3
            (local.set $raw (v128.load offset=${h * 64 + r * 16} align=16 (local.get $wp)))
            ;;@repeat b = 0..3
              ;;@if b == 0
              (local.set $vw (i8x16.relaxed_swizzle (local.get $cb) (v128.and (local.get $raw) (local.get $m03))))
              ;;@else
              (local.set $vw (i8x16.relaxed_swizzle (local.get $cb) (v128.and (i16x8.shr_u (local.get $raw) (i32.const ${b * 2})) (local.get $m03))))
              ;;@endif
              (local.set $a${r}0 (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load offset=${h * 64 + b * 16} align=16 (local.get $x0)) (local.get $vw) (local.get $a${r}0)))
              (local.set $a${r}1 (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load offset=${h * 64 + b * 16} align=16 (local.get $x1)) (local.get $vw) (local.get $a${r}1)))
            ;;@endrepeat
            ;;@endrepeat
            ;;@endrepeat
            ;;@expand HSUM4($a00, $a10, $a20, $a30)
            ;;@expand HSUM4($a01, $a11, $a21, $a31)
            (local.set $vw (v128.load align=16 (local.get $np)))
            (local.set $yout0
              (f32x4.relaxed_madd
                (f32x4.convert_i32x4_s (i32x4.sub (local.get $a00) (i32x4.splat (i32.mul (i32.load (local.get $sump0)) (i32.const 10)))))
                (f32x4.mul (f32x4.splat (f32.load (local.get $sxp0))) (local.get $vw))
                (local.get $yout0)))
            (local.set $yout1
              (f32x4.relaxed_madd
                (f32x4.convert_i32x4_s (i32x4.sub (local.get $a01) (i32x4.splat (i32.mul (i32.load (local.get $sump1)) (i32.const 10)))))
                (f32x4.mul (f32x4.splat (f32.load (local.get $sxp1))) (local.get $vw))
                (local.get $yout1)))
            (local.set $x0 (i32.add (local.get $x0) (i32.const 128)))
            (local.set $x1 (i32.add (local.get $x1) (i32.const 128)))
            (local.set $sxp0 (i32.add (local.get $sxp0) (i32.const 4)))
            (local.set $sxp1 (i32.add (local.get $sxp1) (i32.const 4)))
            (local.set $sump0 (i32.add (local.get $sump0) (i32.const 4)))
            (local.set $sump1 (i32.add (local.get $sump1) (i32.const 4)))
            (local.set $wp (i32.add (local.get $wp) (i32.const 128)))
            (local.set $np (i32.add (local.get $np) (i32.const 16)))
            (local.set $g (i32.add (local.get $g) (i32.const 1)))
            (br_if $gloop (i32.lt_u (local.get $g) (local.get $ng)))
          )
          (v128.store align=16 (local.get $y0) (local.get $yout0))
          (v128.store align=16 (i32.add (local.get $y0) (local.get $n4)) (local.get $yout1))
          (local.set $y0 (i32.add (local.get $y0) (i32.shl (local.get $n4) (i32.const 1))))
          (local.set $j (i32.add (local.get $j) (i32.const 2)))
          (br $j2loop)
        )
      )
      (local.set $wp_base (i32.add (local.get $wp_base) (i32.shl (local.get $ng) (i32.const 7))))
      (local.set $np_base (i32.add (local.get $np_base) (i32.shl (local.get $ng) (i32.const 4))))
      (local.set $o (i32.add (local.get $o) (i32.const 16)))
      (br_if $oloop (i32.lt_u (local.get $o) (local.get $n4)))
    )
  )

  ;; ==========================================================================
  ;; K4: Hadamard-Domain CQ-4bit In-Register Swizzle -> Relaxed Dot GEMV (4x1)
  ;;     0.50 bytes/weight! Exact 16-entry cb4 mapped to u7 in ONE v128!
  ;;     W layout: [N/4, K/128, 4_chunks, 4_rows, 16_bytes]
  ;;       Each 16-byte chunk holds 32 4-bit nibbles (low -> 0..15, high -> 16..31)
  ;; ==========================================================================
  (func (export "k4_cq4_swiz_gemv_4x1")
    (param $W i32) (param $norms i32) (param $xq i32) (param $sx i32) (param $sumx i32) (param $Y i32)
    (param $N i32) (param $K i32)
    (local $o i32) (local $n4 i32) (local $ng i32) (local $g i32)
    (local $wp i32) (local $np i32) (local $xp i32)
    (local $cb v128) (local $m0f v128) (local $yout v128) (local $raw v128)
    (local $vx0 v128) (local $vx1 v128)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)

    (local.set $n4 (i32.shl (local.get $N) (i32.const 2)))
    (local.set $ng (i32.shr_u (local.get $K) (i32.const 7)))
    ;; cb4 scaled to [-63..63]+64 (bias = 64)
    (local.set $cb (v128.const i8x16 2 17 27 36 43 49 55 61 67 73 79 86 93 102 112 127))
    (local.set $m0f (v128.const i8x16 15 15 15 15 15 15 15 15 15 15 15 15 15 15 15 15))
    (local.set $wp (local.get $W))
    (local.set $np (local.get $norms))
    (local.set $o (i32.const 0))

    (loop $oloop
      (local.set $yout (v128.const f32x4 0 0 0 0))
      (local.set $xp (local.get $xq))
      (local.set $g (i32.const 0))
      (loop $gloop
        (local.set $a0 (v128.const i32x4 0 0 0 0)) (local.set $a1 (v128.const i32x4 0 0 0 0))
        (local.set $a2 (v128.const i32x4 0 0 0 0)) (local.set $a3 (v128.const i32x4 0 0 0 0))
        ;; Four 32-weight chunks = 128 weights
        ;;@repeat c = 0..3
        (local.set $vx0 (v128.load offset=${c * 32 + 0} align=16 (local.get $xp)))
        (local.set $vx1 (v128.load offset=${c * 32 + 16} align=16 (local.get $xp)))
        ;;@repeat r = 0..3
        (local.set $raw (v128.load offset=${c * 64 + r * 16} align=16 (local.get $wp)))
        (local.set $a${r} (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx0) (i8x16.relaxed_swizzle (local.get $cb) (v128.and (local.get $raw) (local.get $m0f))) (local.get $a${r})))
        (local.set $a${r} (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx1) (i8x16.relaxed_swizzle (local.get $cb) (v128.and (i16x8.shr_u (local.get $raw) (i32.const 4)) (local.get $m0f))) (local.get $a${r})))
        ;;@endrepeat
        ;;@endrepeat
        ;;@expand HSUM4($a0, $a1, $a2, $a3)
        (local.set $yout
          (f32x4.relaxed_madd
            (f32x4.convert_i32x4_s (i32x4.sub (local.get $a0) (i32x4.splat (i32.shl (i32.load (i32.add (local.get $sumx) (i32.shl (local.get $g) (i32.const 2)))) (i32.const 6)))))
            (f32x4.mul (f32x4.splat (f32.load (i32.add (local.get $sx) (i32.shl (local.get $g) (i32.const 2)))))
                       (v128.load align=16 (local.get $np)))
            (local.get $yout)))
        (local.set $xp (i32.add (local.get $xp) (i32.const 128)))
        (local.set $wp (i32.add (local.get $wp) (i32.const 256)))
        (local.set $np (i32.add (local.get $np) (i32.const 16)))
        (local.set $g (i32.add (local.get $g) (i32.const 1)))
        (br_if $gloop (i32.lt_u (local.get $g) (local.get $ng)))
      )
      (v128.store align=16 (i32.add (local.get $Y) (local.get $o)) (local.get $yout))
      (local.set $o (i32.add (local.get $o) (i32.const 16)))
      (br_if $oloop (i32.lt_u (local.get $o) (local.get $n4)))
    )
  )
)
