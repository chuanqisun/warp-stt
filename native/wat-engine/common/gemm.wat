;; SPDX-License-Identifier: Apache-2.0
;; Whistle WAT Engine V2 — Unified Zero-Spill Hadamard-Domain U7 Relaxed-SIMD GEMM & GEMV
;; V2 Fix: Replaced 13-v128-local gemv8 (which spilled XMM regs in V8 TurboFan: 0.908ms J=1!)
;;         with zero-spill 6-v128-local gemv4 (2.5x faster J=1!).

;; Unified L1-tiled (JB=48) Hadamard-domain U7 GEMM for arbitrary J >= 1, K multiple of 128, N multiple of 4!
(func $hada_u7_gemm_mt
  (param $W i32) (param $norms i32) (param $xq i32) (param $sx i32) (param $sumx i32) (param $Y i32)
  (param $N i32) (param $J i32) (param $K i32) (param $bias i32) (param $o_start i32) (param $o_end i32)
  (local $jb i32) (local $jend i32) (local $o i32) (local $j i32) (local $g i32)
  (local $n4 i32) (local $ng i32) (local $ng4 i32) (local $pbytes i32) (local $nbytes i32)
  (local $wp_base i32) (local $np_base i32) (local $wp i32) (local $np i32)
  (local $x0 i32) (local $x1 i32) (local $y0 i32)
  (local $sxp0 i32) (local $sxp1 i32) (local $sump0 i32) (local $sump1 i32)
  (local $yout0 v128) (local $yout1 v128) (local $vx0 v128) (local $vx1 v128) (local $vw v128)
  (local $a00 v128) (local $a01 v128) (local $a10 v128) (local $a11 v128)
  (local $a20 v128) (local $a21 v128) (local $a30 v128) (local $a31 v128)

  (local.set $n4 (i32.shl (local.get $N) (i32.const 2)))
  (local.set $ng (i32.shr_u (local.get $K) (i32.const 7)))
  (local.set $ng4 (i32.shl (local.get $ng) (i32.const 2)))
  (local.set $pbytes (i32.shl (local.get $K) (i32.const 2)))
  (local.set $nbytes (i32.shl (local.get $ng) (i32.const 4)))

  ;; Fast path for J=1 (zero XMM spills: only 6 live v128 registers!)
  (if (i32.eq (local.get $J) (i32.const 1))
    (then
      (call $hada_u7_gemv4_mt (local.get $W) (local.get $norms) (local.get $xq) (local.get $sx) (local.get $sumx) (local.get $Y)
        (local.get $K) (local.get $bias) (local.get $o_start) (local.get $o_end))
      (return)
    )
  )

  (local.set $jb (i32.const 0))
  (block $jbdone
    (loop $jbloop
      (br_if $jbdone (i32.ge_u (local.get $jb) (local.get $J)))
      (local.set $jend (i32.add (local.get $jb) (i32.const 48)))
      (if (i32.gt_u (local.get $jend) (local.get $J))
        (then (local.set $jend (local.get $J))))

      (local.set $o (local.get $o_start))
      (local.set $wp_base (i32.add (local.get $W) (i32.mul (i32.shr_u (local.get $o_start) (i32.const 2)) (local.get $pbytes))))
      (local.set $np_base (i32.add (local.get $norms) (i32.mul (i32.shr_u (local.get $o_start) (i32.const 2)) (local.get $nbytes))))

      (block $odone
        (loop $oloop
          (br_if $odone (i32.ge_u (local.get $o) (local.get $o_end)))
          (local.set $j (local.get $jb))
          (local.set $y0 (i32.add (local.get $Y)
            (i32.add (i32.mul (local.get $jb) (local.get $n4)) (i32.shl (local.get $o) (i32.const 2)))))

          (block $j2done
            (loop $j2loop
              (br_if $j2done (i32.gt_u (i32.add (local.get $j) (i32.const 2)) (local.get $jend)))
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
                ;;@repeat s = 0..7
                (local.set $vx0 (v128.load offset=${s * 16} align=16 (local.get $x0)))
                (local.set $vx1 (v128.load offset=${s * 16} align=16 (local.get $x1)))
                ;;@repeat r = 0..3
                (local.set $vw (v128.load offset=${s * 64 + r * 16} align=16 (local.get $wp)))
                ;;@if RELAXED_SIMD == 1
                (local.set $a${r}0 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx0) (local.get $vw) (local.get $a${r}0)))
                (local.set $a${r}1 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx1) (local.get $vw) (local.get $a${r}1)))
                ;;@else
                (local.set $a${r}0 (i32x4.add (local.get $a${r}0) (i32x4.extadd_pairwise_i16x8_s (i16x8.add (i16x8.extmul_low_i8x16_s (local.get $vx0) (local.get $vw)) (i16x8.extmul_high_i8x16_s (local.get $vx0) (local.get $vw))))))
                (local.set $a${r}1 (i32x4.add (local.get $a${r}1) (i32x4.extadd_pairwise_i16x8_s (i16x8.add (i16x8.extmul_low_i8x16_s (local.get $vx1) (local.get $vw)) (i16x8.extmul_high_i8x16_s (local.get $vx1) (local.get $vw))))))
                ;;@endif
                ;;@endrepeat
                ;;@endrepeat
                ;;@expand HSUM4($a00, $a10, $a20, $a30)
                ;;@expand HSUM4($a01, $a11, $a21, $a31)
                (local.set $vw (v128.load align=16 (local.get $np)))
                (local.set $yout0 (f32x4.relaxed_madd
                  (f32x4.convert_i32x4_s (i32x4.sub (local.get $a00) (i32x4.splat (i32.mul (i32.load (local.get $sump0)) (local.get $bias)))))
                  (f32x4.mul (f32x4.splat (f32.load (local.get $sxp0))) (local.get $vw))
                  (local.get $yout0)))
                (local.set $yout1 (f32x4.relaxed_madd
                  (f32x4.convert_i32x4_s (i32x4.sub (local.get $a01) (i32x4.splat (i32.mul (i32.load (local.get $sump1)) (local.get $bias)))))
                  (f32x4.mul (f32x4.splat (f32.load (local.get $sxp1))) (local.get $vw))
                  (local.get $yout1)))
                (local.set $x0 (i32.add (local.get $x0) (i32.const 128)))
                (local.set $x1 (i32.add (local.get $x1) (i32.const 128)))
                (local.set $sxp0 (i32.add (local.get $sxp0) (i32.const 4)))
                (local.set $sxp1 (i32.add (local.get $sxp1) (i32.const 4)))
                (local.set $sump0 (i32.add (local.get $sump0) (i32.const 4)))
                (local.set $sump1 (i32.add (local.get $sump1) (i32.const 4)))
                (local.set $wp (i32.add (local.get $wp) (i32.const 512)))
                (local.set $np (i32.add (local.get $np) (i32.const 16)))
                (local.set $g (i32.add (local.get $g) (i32.const 1)))
                (br_if $gloop (i32.lt_u (local.get $g) (local.get $ng)))
              )
              (v128.store align=4 (local.get $y0) (local.get $yout0))
              (v128.store align=4 (i32.add (local.get $y0) (local.get $n4)) (local.get $yout1))
              (local.set $y0 (i32.add (local.get $y0) (i32.shl (local.get $n4) (i32.const 1))))
              (local.set $j (i32.add (local.get $j) (i32.const 2)))
              (br $j2loop)
            )
          )

          (if (i32.lt_u (local.get $j) (local.get $jend))
            (then
              (local.set $x0 (i32.add (local.get $xq) (i32.mul (local.get $j) (local.get $K))))
              (local.set $sxp0 (i32.add (local.get $sx) (i32.mul (local.get $j) (local.get $ng4))))
              (local.set $sump0 (i32.add (local.get $sumx) (i32.mul (local.get $j) (local.get $ng4))))
              (local.set $wp (local.get $wp_base))
              (local.set $np (local.get $np_base))
              (local.set $yout0 (v128.const f32x4 0 0 0 0))
              (local.set $g (i32.const 0))
              (loop $g1loop
                (local.set $a00 (v128.const i32x4 0 0 0 0)) (local.set $a10 (v128.const i32x4 0 0 0 0))
                (local.set $a20 (v128.const i32x4 0 0 0 0)) (local.set $a30 (v128.const i32x4 0 0 0 0))
                ;;@repeat s = 0..7
                (local.set $vx0 (v128.load offset=${s * 16} align=16 (local.get $x0)))
                ;;@repeat r = 0..3
                ;;@if RELAXED_SIMD == 1
                (local.set $a${r}0 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx0) (v128.load offset=${s * 64 + r * 16} align=16 (local.get $wp)) (local.get $a${r}0)))
                ;;@else
                (local.set $vw (v128.load offset=${s * 64 + r * 16} align=16 (local.get $wp)))
                (local.set $a${r}0 (i32x4.add (local.get $a${r}0) (i32x4.extadd_pairwise_i16x8_s (i16x8.add (i16x8.extmul_low_i8x16_s (local.get $vx0) (local.get $vw)) (i16x8.extmul_high_i8x16_s (local.get $vx0) (local.get $vw))))))
                ;;@endif
                ;;@endrepeat
                ;;@endrepeat
                ;;@expand HSUM4($a00, $a10, $a20, $a30)
                (local.set $yout0 (f32x4.relaxed_madd
                  (f32x4.convert_i32x4_s (i32x4.sub (local.get $a00) (i32x4.splat (i32.mul (i32.load (local.get $sump0)) (local.get $bias)))))
                  (f32x4.mul (f32x4.splat (f32.load (local.get $sxp0))) (v128.load align=16 (local.get $np)))
                  (local.get $yout0)))
                (local.set $x0 (i32.add (local.get $x0) (i32.const 128)))
                (local.set $sxp0 (i32.add (local.get $sxp0) (i32.const 4)))
                (local.set $sump0 (i32.add (local.get $sump0) (i32.const 4)))
                (local.set $wp (i32.add (local.get $wp) (i32.const 512)))
                (local.set $np (i32.add (local.get $np) (i32.const 16)))
                (local.set $g (i32.add (local.get $g) (i32.const 1)))
                (br_if $g1loop (i32.lt_u (local.get $g) (local.get $ng)))
              )
              (v128.store align=4 (local.get $y0) (local.get $yout0))
            )
          )
          (local.set $wp_base (i32.add (local.get $wp_base) (local.get $pbytes)))
          (local.set $np_base (i32.add (local.get $np_base) (local.get $nbytes)))
          (local.set $o (i32.add (local.get $o) (i32.const 4)))
          (br $oloop)
        )
      )
      (local.set $jb (local.get $jend))
      (br $jbloop)
    )
  )
)

;; Zero-spill 4-row Hadamard-domain U7 GEMV for J=1 (only 6 v128 locals! ZERO XMM spills!)
(func $hada_u7_gemv4_mt
  (param $W i32) (param $norms i32) (param $xq i32) (param $sx i32) (param $sumx i32) (param $Y i32)
  (param $K i32) (param $bias i32) (param $o_start i32) (param $o_end i32)
  (local $o i32) (local $g i32) (local $ng i32)
  (local $wp i32) (local $np i32) (local $xp i32) (local $sxp i32) (local $sump i32)
  ;;@if RELAXED_SIMD == 1
  (local $yout v128) (local $vx v128)
  ;;@else
  (local $yout v128) (local $vx v128) (local $vw v128)
  ;;@endif
  (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)

  (local.set $ng (i32.shr_u (local.get $K) (i32.const 7)))
  (local.set $wp (i32.add (local.get $W) (i32.mul (local.get $o_start) (local.get $K))))
  (local.set $np (i32.add (local.get $norms) (i32.shl (i32.mul (local.get $o_start) (local.get $ng)) (i32.const 2))))
  (local.set $o (local.get $o_start))

  (block $odone
    (loop $oloop
      (br_if $odone (i32.ge_u (local.get $o) (local.get $o_end)))
      (local.set $xp (local.get $xq))
      (local.set $sxp (local.get $sx))
      (local.set $sump (local.get $sumx))
      (local.set $yout (v128.const f32x4 0 0 0 0))
      (local.set $g (i32.const 0))
      (loop $gloop
        (local.set $a0 (v128.const i32x4 0 0 0 0)) (local.set $a1 (v128.const i32x4 0 0 0 0))
        (local.set $a2 (v128.const i32x4 0 0 0 0)) (local.set $a3 (v128.const i32x4 0 0 0 0))
        ;;@repeat s = 0..7
        (local.set $vx (v128.load offset=${s * 16} align=16 (local.get $xp)))
        ;;@repeat r = 0..3
        ;;@if RELAXED_SIMD == 1
        (local.set $a${r} (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx) (v128.load offset=${s * 64 + r * 16} align=16 (local.get $wp)) (local.get $a${r})))
        ;;@else
        (local.set $vw (v128.load offset=${s * 64 + r * 16} align=16 (local.get $wp)))
        (local.set $a${r} (i32x4.add (local.get $a${r}) (i32x4.extadd_pairwise_i16x8_s (i16x8.add (i16x8.extmul_low_i8x16_s (local.get $vx) (local.get $vw)) (i16x8.extmul_high_i8x16_s (local.get $vx) (local.get $vw))))))
        ;;@endif
        ;;@endrepeat
        ;;@endrepeat
        ;;@expand HSUM4($a0, $a1, $a2, $a3)
        (local.set $yout (f32x4.relaxed_madd
          (f32x4.convert_i32x4_s (i32x4.sub (local.get $a0) (i32x4.splat (i32.mul (i32.load (local.get $sump)) (local.get $bias)))))
          (f32x4.mul (f32x4.splat (f32.load (local.get $sxp))) (v128.load align=16 (local.get $np)))
          (local.get $yout)))
        (local.set $xp (i32.add (local.get $xp) (i32.const 128)))
        (local.set $wp (i32.add (local.get $wp) (i32.const 512)))
        (local.set $np (i32.add (local.get $np) (i32.const 16)))
        (local.set $sxp (i32.add (local.get $sxp) (i32.const 4)))
        (local.set $sump (i32.add (local.get $sump) (i32.const 4)))
        (local.set $g (i32.add (local.get $g) (i32.const 1)))
        (br_if $gloop (i32.lt_u (local.get $g) (local.get $ng)))
      )
      (v128.store align=4 (i32.add (local.get $Y) (i32.shl (local.get $o) (i32.const 2))) (local.get $yout))
      (local.set $o (i32.add (local.get $o) (i32.const 4)))
      (br $oloop)
    )
  )
)

(func $hada_u7_linear
  (param $W i32) (param $norms i32) (param $X i32) (param $Y i32)
  (param $scratch i32) (param $xq i32) (param $sx i32) (param $sumx i32)
  (param $N i32) (param $J i32) (param $K i32) (param $bias i32)
  (call $wht128_quant_groups (local.get $X) (local.get $scratch) (local.get $xq) (local.get $sx) (local.get $sumx) (local.get $J) (local.get $K))
  (call $hada_u7_gemm_mt (local.get $W) (local.get $norms) (local.get $xq) (local.get $sx) (local.get $sumx) (local.get $Y)
    (local.get $N) (local.get $J) (local.get $K) (local.get $bias) (i32.const 0) (local.get $N))
)
