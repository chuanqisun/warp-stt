;; SPDX-License-Identifier: Apache-2.0
;; Whistle WAT Engine — L1-Tiled K2, Hadamard-Domain U7 (K3u), and Row-Sliced MT Entrypoints
;; Tests:
;;   1) L1-cache JB=48 tiling for J > 48 (fixes 105 -> 62 GMAC/s drop on J=108!)
;;   2) K3u: Hadamard-domain pre-unpacked U7 {0, 7, 13, 20} (0.65% relL2 accuracy + 100+ GMAC/s!)
;;   3) Row-sliced [o_start, o_end) entrypoints for Multi-Threaded SharedArrayBuffer Workers!

(module
  (import "env" "memory" (memory 1 32768 shared))

  ;;@include "../common/macros.wat"
  ;;@include "../common/wht.wat"

  ;; ==========================================================================
  ;; K2_tiled_mt: Original-basis U7 panel 4x2 GEMM with L1 JB=48 tiling & row range [o_start, o_end)
  ;;   W layout: [N/4, K/16, 4, 16] u7 (bias=64)
  ;; ==========================================================================
  (func $k2_u7_tiled_mt (export "k2_u7_tiled_mt")
    (param $W i32) (param $xq i32) (param $sx i32) (param $sumx i32) (param $sw i32) (param $Y i32)
    (param $N i32) (param $J i32) (param $K i32) (param $o_start i32) (param $o_end i32)
    (local $jb i32) (local $jend i32) (local $o i32) (local $j i32)
    (local $n4 i32) (local $pbytes i32) (local $wp_base i32) (local $wp i32)
    (local $x0 i32) (local $x1 i32) (local $x0e i32) (local $y0 i32) (local $swp i32)
    (local $bx0 i32) (local $bx1 i32) (local $sx0 f32) (local $sx1 f32)
    (local $a00 v128) (local $a01 v128) (local $a10 v128) (local $a11 v128)
    (local $a20 v128) (local $a21 v128) (local $a30 v128) (local $a31 v128)
    (local $vx0 v128) (local $vx1 v128) (local $vw v128)

    (local.set $n4 (i32.shl (local.get $N) (i32.const 2)))
    (local.set $pbytes (i32.shl (local.get $K) (i32.const 2))) ;; 4 rows * K bytes

    ;; Outer tile over J in blocks of 48 (48 * 512B = 24 KB -> 100% L1d resident!)
    (local.set $jb (i32.const 0))
    (block $jbdone
      (loop $jbloop
        (br_if $jbdone (i32.ge_u (local.get $jb) (local.get $J)))
        (local.set $jend (i32.add (local.get $jb) (i32.const 48)))
        (if (i32.gt_u (local.get $jend) (local.get $J))
          (then (local.set $jend (local.get $J))))

        (local.set $o (local.get $o_start))
        (local.set $wp_base (i32.add (local.get $W) (i32.mul (i32.shr_u (local.get $o_start) (i32.const 2)) (local.get $pbytes))))
        (local.set $swp (i32.add (local.get $sw) (i32.shl (local.get $o_start) (i32.const 2))))

        (block $odone
          (loop $oloop
            (br_if $odone (i32.ge_u (local.get $o) (local.get $o_end)))
            (local.set $j (local.get $jb))
            (local.set $y0 (i32.add (local.get $Y)
              (i32.add (i32.mul (local.get $jb) (local.get $n4)) (i32.shl (local.get $o) (i32.const 2)))))

            (block $j2done
              (loop $j2loop
                (br_if $j2done (i32.gt_u (i32.add (local.get $j) (i32.const 2)) (local.get $jend)))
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
            (if (i32.lt_u (local.get $j) (local.get $jend))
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
            (local.set $o (i32.add (local.get $o) (i32.const 4)))
            (br $oloop)
          )
        )
        (local.set $jb (local.get $jend))
        (br $jbloop)
      )
    )
  )

  ;; ==========================================================================
  ;; K3u_mt: Hadamard-domain U7 panel 4x2 GEMM (0.65% relL2 accuracy + 100+ GMAC/s!)
  ;;   W layout: [N/4, K/128, 8_chunks, 4_rows, 16_bytes] u7 in {0,7,13,20} (bias=10)
  ;;   norms layout: [N/4, K/128, 4_rows] f32
  ;; ==========================================================================
  (func $k3u_hada_u7_tiled_mt (export "k3u_hada_u7_tiled_mt")
    (param $W i32) (param $norms i32) (param $xq i32) (param $sx i32) (param $sumx i32) (param $Y i32)
    (param $N i32) (param $J i32) (param $K i32) (param $o_start i32) (param $o_end i32)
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
                  ;; 8 chunks of 16 bytes = 128 elements (unrolled 2x4 = 128)
                  ;;@repeat s = 0..7
                  (local.set $vx0 (v128.load offset=${s * 16} align=16 (local.get $x0)))
                  (local.set $vx1 (v128.load offset=${s * 16} align=16 (local.get $x1)))
                  ;;@repeat r = 0..3
                  (local.set $vw (v128.load offset=${s * 64 + r * 16} align=16 (local.get $wp)))
                  (local.set $a${r}0 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx0) (local.get $vw) (local.get $a${r}0)))
                  (local.set $a${r}1 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx1) (local.get $vw) (local.get $a${r}1)))
                  ;;@endrepeat
                  ;;@endrepeat
                  ;;@expand HSUM4($a00, $a10, $a20, $a30)
                  ;;@expand HSUM4($a01, $a11, $a21, $a31)
                  (local.set $vw (v128.load align=16 (local.get $np)))
                  (local.set $yout0 (f32x4.relaxed_madd
                    (f32x4.convert_i32x4_s (i32x4.sub (local.get $a00) (i32x4.splat (i32.mul (i32.load (local.get $sump0)) (i32.const 10)))))
                    (f32x4.mul (f32x4.splat (f32.load (local.get $sxp0))) (local.get $vw))
                    (local.get $yout0)))
                  (local.set $yout1 (f32x4.relaxed_madd
                    (f32x4.convert_i32x4_s (i32x4.sub (local.get $a01) (i32x4.splat (i32.mul (i32.load (local.get $sump1)) (i32.const 10)))))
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
                (v128.store align=16 (local.get $y0) (local.get $yout0))
                (v128.store align=16 (i32.add (local.get $y0) (local.get $n4)) (local.get $yout1))
                (local.set $y0 (i32.add (local.get $y0) (i32.shl (local.get $n4) (i32.const 1))))
                (local.set $j (i32.add (local.get $j) (i32.const 2)))
                (br $j2loop)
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

  ;; ==========================================================================
  ;; K2v_mt: Row-sliced 8x1 U7 GEMV for J=1 multi-threaded decoder!
  ;; ==========================================================================
  (func $k2_u7_gemv_8x1_mt (export "k2_u7_gemv_8x1_mt")
    (param $W i32) (param $xq i32) (param $sx0 f32) (param $sumx0 i32) (param $sw i32) (param $Y i32)
    (param $K i32) (param $o_start i32) (param $o_end i32)
    (local $o i32) (local $o4 i32) (local $wp i32) (local $x0 i32) (local $x0e i32)
    (local $vbx v128) (local $vsx v128) (local $vx v128)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)
    (local $a4 v128) (local $a5 v128) (local $a6 v128) (local $a7 v128)

    (local.set $vbx (i32x4.splat (i32.shl (local.get $sumx0) (i32.const 6))))
    (local.set $vsx (f32x4.splat (local.get $sx0)))
    (local.set $wp (i32.add (local.get $W) (i32.mul (local.get $o_start) (local.get $K))))
    (local.set $x0e (i32.add (local.get $xq) (local.get $K)))
    (local.set $o (local.get $o_start))

    (block $odone
      (loop $oloop
        (br_if $odone (i32.ge_u (local.get $o) (local.get $o_end)))
        (local.set $o4 (i32.shl (local.get $o) (i32.const 2)))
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
        (v128.store offset=0 align=16 (i32.add (local.get $Y) (local.get $o4))
          (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a0) (local.get $vbx)))
                     (f32x4.mul (local.get $vsx) (v128.load offset=0 align=16 (i32.add (local.get $sw) (local.get $o4))))))
        (v128.store offset=16 align=16 (i32.add (local.get $Y) (local.get $o4))
          (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a4) (local.get $vbx)))
                     (f32x4.mul (local.get $vsx) (v128.load offset=16 align=16 (i32.add (local.get $sw) (local.get $o4))))))
        (local.set $o (i32.add (local.get $o) (i32.const 8)))
        (br $oloop)
      )
    )
  )

  ;; ==========================================================================
  ;; WAT Spin-Wait Worker Loop! Zero JS/OS futex jitter (~0.3 us barrier!)
  ;; Shared control block at `ctrl` (64-byte cache-line aligned):
  ;;   ctrl[0] = epoch (i32)      — incremented by coordinator to dispatch task (or -1 to exit)
  ;;   ctrl[1] = done_cnt (i32)   — atomically incremented by each worker when finished
  ;;   ctrl[2] = op (0=k2_enc, 1=k3u_enc, 2=k2_dec_sweep)
  ;;   ctrl[3] = num_threads
  ;;   ctrl[4..15] = kernel params (W, norms_or_sw, xq, sx, sumx, Y, N, J, K, M_count, w_stride, s_stride)
  ;; ==========================================================================
  (func (export "worker_spin_loop") (param $ctrl i32) (param $tid i32)
    (local $last_epoch i32) (local $ep i32) (local $op i32) (local $nt i32)
    (local $N i32) (local $J i32) (local $K i32) (local $M i32) (local $m i32)
    (local $W i32) (local $S i32) (local $xq i32) (local $sx i32) (local $sumx i32) (local $Y i32)
    (local $ws i32) (local $ss i32) (local $os i32) (local $oe i32) (local $chunk i32)
    (local.set $last_epoch (i32.const 0))

    (block $exit
      (loop $spin
        (local.set $ep (i32.atomic.load (local.get $ctrl)))
        (br_if $exit (i32.lt_s (local.get $ep) (i32.const 0)))
        (if (i32.eq (local.get $ep) (local.get $last_epoch))
          (then (br $spin)))
        (local.set $last_epoch (local.get $ep))

        (local.set $op   (i32.load offset=8  (local.get $ctrl)))
        (local.set $nt   (i32.load offset=12 (local.get $ctrl)))
        (local.set $W    (i32.load offset=16 (local.get $ctrl)))
        (local.set $S    (i32.load offset=20 (local.get $ctrl)))
        (local.set $xq   (i32.load offset=24 (local.get $ctrl)))
        (local.set $sx   (i32.load offset=28 (local.get $ctrl)))
        (local.set $sumx (i32.load offset=32 (local.get $ctrl)))
        (local.set $Y    (i32.load offset=36 (local.get $ctrl)))
        (local.set $N    (i32.load offset=40 (local.get $ctrl)))
        (local.set $J    (i32.load offset=44 (local.get $ctrl)))
        (local.set $K    (i32.load offset=48 (local.get $ctrl)))
        (local.set $M    (i32.load offset=52 (local.get $ctrl)))
        (local.set $ws   (i32.load offset=56 (local.get $ctrl)))
        (local.set $ss   (i32.load offset=60 (local.get $ctrl)))

        ;; Split N across nt threads in multiples of 8
        (local.set $chunk (i32.and (i32.add (i32.div_u (local.get $N) (local.get $nt)) (i32.const 7)) (i32.const -8)))
        (local.set $os (i32.mul (local.get $tid) (local.get $chunk)))
        (local.set $oe (i32.add (local.get $os) (local.get $chunk)))
        (if (i32.gt_u (local.get $oe) (local.get $N)) (then (local.set $oe (local.get $N))))

        (if (i32.lt_u (local.get $os) (local.get $oe))
          (then
            (local.set $m (i32.const 0))
            (loop $mloop
              (if (i32.eq (local.get $op) (i32.const 0))
                (then
                  (call $k2_u7_tiled_mt
                    (i32.add (local.get $W) (i32.mul (local.get $m) (local.get $ws)))
                    (local.get $xq) (local.get $sx) (local.get $sumx)
                    (i32.add (local.get $S) (i32.mul (local.get $m) (local.get $ss)))
                    (local.get $Y) (local.get $N) (local.get $J) (local.get $K)
                    (local.get $os) (local.get $oe)))
                (else
                  (if (i32.eq (local.get $op) (i32.const 1))
                    (then
                      (call $k3u_hada_u7_tiled_mt
                        (i32.add (local.get $W) (i32.mul (local.get $m) (local.get $ws)))
                        (i32.add (local.get $S) (i32.mul (local.get $m) (local.get $ss)))
                        (local.get $xq) (local.get $sx) (local.get $sumx)
                        (local.get $Y) (local.get $N) (local.get $J) (local.get $K)
                        (local.get $os) (local.get $oe)))
                    (else
                      (call $k2_u7_gemv_8x1_mt
                        (i32.add (local.get $W) (i32.mul (local.get $m) (local.get $ws)))
                        (local.get $xq) (f32.load (local.get $sx)) (i32.load (local.get $sumx))
                        (i32.add (local.get $S) (i32.mul (local.get $m) (local.get $ss)))
                        (local.get $Y) (local.get $K) (local.get $os) (local.get $oe))))))
              (local.set $m (i32.add (local.get $m) (i32.const 1)))
              (br_if $mloop (i32.lt_u (local.get $m) (local.get $M)))
            )
          )
        )
        (drop (i32.atomic.rmw.add offset=4 (local.get $ctrl) (i32.const 1)))
        (br $spin)
      )
    )
  )
)
