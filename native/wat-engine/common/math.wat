;; SPDX-License-Identifier: Apache-2.0
;; Whistle WAT Engine — Fast Vectorized Math, Norms, Activations, Sinkhorn, RoPE (Relaxed SIMD)

;; Fast SIMD exp(x) for 4 f32 lanes (max rel err < 2e-6 on [-80, 80], zero branches!)
;; Uses range reduction x = k*ln(2) + r, |r| <= ln(2)/2, degree-5 minimax polynomial on r,
;; and IEEE-754 exponent bit-shift (k + 127) << 23.
;; Clobbers: $k, $r, $p
(func $exp4_f32 (param $x v128) (result v128)
  (local $k v128) (local $r v128) (local $p v128)
  ;; Clamp x to [-87.0, 88.0]
  (local.set $x (f32x4.relaxed_max (f32x4.relaxed_min (local.get $x) (v128.const f32x4 88.0 88.0 88.0 88.0))
                                   (v128.const f32x4 -87.0 -87.0 -87.0 -87.0)))
  ;; k = round(x * log2(e)) via magic add 12582912.0
  (local.set $p (f32x4.relaxed_madd (local.get $x) (v128.const f32x4 1.4426950408889634 1.4426950408889634 1.4426950408889634 1.4426950408889634)
                                    (v128.const f32x4 12582912.0 12582912.0 12582912.0 12582912.0)))
  (local.set $k (i32x4.sub (local.get $p) (v128.const i32x4 0x4b400000 0x4b400000 0x4b400000 0x4b400000)))
  (local.set $r (f32x4.sub (local.get $p) (v128.const f32x4 12582912.0 12582912.0 12582912.0 12582912.0)))
  ;; r = x - kf * ln(2) (Cody-Waite split for high accuracy)
  (local.set $r (f32x4.relaxed_nmadd (local.get $r) (v128.const f32x4 0.693145751953125 0.693145751953125 0.693145751953125 0.693145751953125) (local.get $x)))
  (local.set $r (f32x4.relaxed_nmadd (f32x4.convert_i32x4_s (local.get $k)) (v128.const f32x4 1.428606765330187e-6 1.428606765330187e-6 1.428606765330187e-6 1.428606765330187e-6) (local.get $r)))
  ;; Horner polynomial: 1 + r*(1 + r*(0.5 + r*(0.16666667 + r*(0.041666668 + r*0.008333334))))
  (local.set $p (f32x4.relaxed_madd (local.get $r) (v128.const f32x4 0.008333334 0.008333334 0.008333334 0.008333334) (v128.const f32x4 0.041666668 0.041666668 0.041666668 0.041666668)))
  (local.set $p (f32x4.relaxed_madd (local.get $r) (local.get $p) (v128.const f32x4 0.16666667 0.16666667 0.16666667 0.16666667)))
  (local.set $p (f32x4.relaxed_madd (local.get $r) (local.get $p) (v128.const f32x4 0.5 0.5 0.5 0.5)))
  (local.set $p (f32x4.relaxed_madd (local.get $r) (local.get $p) (v128.const f32x4 1.0 1.0 1.0 1.0)))
  (local.set $p (f32x4.relaxed_madd (local.get $r) (local.get $p) (v128.const f32x4 1.0 1.0 1.0 1.0)))
  ;; Multiply by 2^k
  (f32x4.mul (local.get $p) (i32x4.shl (i32x4.add (local.get $k) (v128.const i32x4 127 127 127 127)) (i32.const 23)))
)

(func $exp_f32 (param $x f32) (result f32)
  (f32x4.extract_lane 0 (call $exp4_f32 (f32x4.splat (local.get $x))))
)

(func $sigmoid_f32 (param $x f32) (result f32)
  (f32.div (f32.const 1.0) (f32.add (f32.const 1.0) (call $exp_f32 (f32.neg (local.get $x)))))
)

(func $sigmoid4_f32 (param $x v128) (result v128)
  (f32x4.div (v128.const f32x4 1.0 1.0 1.0 1.0)
             (f32x4.add (v128.const f32x4 1.0 1.0 1.0 1.0) (call $exp4_f32 (f32x4.neg (local.get $x)))))
)

(func $silu4_f32 (param $x v128) (result v128)
  (f32x4.mul (local.get $x) (call $sigmoid4_f32 (local.get $x)))
)

(func $hsum_f32x4 (param $v v128) (result f32)
  (local.set $v (f32x4.add (local.get $v) (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 (local.get $v) (local.get $v))))
  (local.set $v (f32x4.add (local.get $v) (i8x16.shuffle 4 5 6 7 0 1 2 3 12 13 14 15 8 9 10 11 (local.get $v) (local.get $v))))
  (f32x4.extract_lane 0 (local.get $v))
)

;; Fast log(x) for x > 0 (for Log-Mel filterbank) — accurate to < 1e-6
(func $log_f32 (param $x f32) (result f32)
  (local $ix i32) (local $e i32) (local $m f32) (local $y f32) (local $y2 f32) (local $p f32)
  (local.set $ix (i32.reinterpret_f32 (local.get $x)))
  ;; Normalize mantissa to [sqrt(0.5), sqrt(2)] so |y| <= 0.1716
  (local.set $ix (i32.add (local.get $ix) (i32.const 0x004AF000))) ;; bias adjust
  (local.set $e (i32.sub (i32.shr_u (local.get $ix) (i32.const 23)) (i32.const 127)))
  (local.set $m (f32.reinterpret_i32 (i32.sub (i32.or (i32.and (local.get $ix) (i32.const 0x007fffff)) (i32.const 0x3f800000)) (i32.const 0x004AF000))))
  ;; Wait: simpler exact range reduction: split at 0x3f3504f3 (sqrt(0.5))
  (local.set $ix (i32.reinterpret_f32 (local.get $x)))
  (local.set $e (i32.sub (i32.shr_u (local.get $ix) (i32.const 23)) (i32.const 127)))
  (local.set $m (f32.reinterpret_i32 (i32.or (i32.and (local.get $ix) (i32.const 0x007fffff)) (i32.const 0x3f800000))))
  (if (f32.gt (local.get $m) (f32.const 1.41421356))
    (then
      (local.set $m (f32.mul (local.get $m) (f32.const 0.5)))
      (local.set $e (i32.add (local.get $e) (i32.const 1)))
    )
  )
  ;; y = (m - 1) / (m + 1), ln(m) = 2 * y * (1 + y^2/3 + y^4/5 + y^6/7 + y^8/9)
  (local.set $y (f32.div (f32.sub (local.get $m) (f32.const 1.0)) (f32.add (local.get $m) (f32.const 1.0))))
  (local.set $y2 (f32.mul (local.get $y) (local.get $y)))
  (local.set $p (f32.add (f32.const 0.14285714) (f32.mul (local.get $y2) (f32.const 0.11111111))))
  (local.set $p (f32.add (f32.const 0.2) (f32.mul (local.get $y2) (local.get $p))))
  (local.set $p (f32.add (f32.const 0.33333334) (f32.mul (local.get $y2) (local.get $p))))
  (local.set $p (f32.add (f32.const 1.0) (f32.mul (local.get $y2) (local.get $p))))
  (f32.add (f32.mul (f32.convert_i32_s (local.get $e)) (f32.const 0.6931471805599453))
           (f32.mul (f32.const 2.0) (f32.mul (local.get $y) (local.get $p))))
)

;; ZCRMSNorm range [j_start .. j_end): out[j, i] = (1 + scale[i]) * x[j, i] / sqrt(mean(x[j]^2) + 1e-6)
(func $zcrmsnorm_rows_range
  (param $X i32) (param $scale1 i32) (param $Y i32) (param $j_start i32) (param $j_end i32) (param $D i32)
  (local $j i32) (local $i i32) (local $d4 i32) (local $xp i32) (local $yp i32)
  (local $inv_d f32) (local $rs f32) (local $vrs v128)
  (local $s0 v128) (local $s1 v128) (local $s2 v128) (local $s3 v128) (local $v v128)

  (local.set $d4 (i32.shl (local.get $D) (i32.const 2)))
  (local.set $inv_d (f32.div (f32.const 1.0) (f32.convert_i32_u (local.get $D))))
  (local.set $j (local.get $j_start))
  (block $done
    (loop $jloop
      (br_if $done (i32.ge_u (local.get $j) (local.get $j_end)))
      (local.set $xp (i32.add (local.get $X) (i32.mul (local.get $j) (local.get $d4))))
      (local.set $yp (i32.add (local.get $Y) (i32.mul (local.get $j) (local.get $d4))))
      (local.set $s0 (v128.const f32x4 0 0 0 0)) (local.set $s1 (v128.const f32x4 0 0 0 0))
      (local.set $s2 (v128.const f32x4 0 0 0 0)) (local.set $s3 (v128.const f32x4 0 0 0 0))
      (local.set $i (i32.const 0))
      (loop $sumloop
        ;;@repeat u = 0..3
        (local.set $v (v128.load offset=${u * 16} align=4 (i32.add (local.get $xp) (local.get $i))))
        (local.set $s${u} (f32x4.relaxed_madd (local.get $v) (local.get $v) (local.get $s${u})))
        ;;@endrepeat
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br_if $sumloop (i32.lt_u (local.get $i) (local.get $d4)))
      )
      (local.set $rs (f32.div (f32.const 1.0)
        (f32.sqrt (f32.add (f32.mul (call $hsum_f32x4 (f32x4.add (f32x4.add (local.get $s0) (local.get $s1)) (f32x4.add (local.get $s2) (local.get $s3)))) (local.get $inv_d))
                           (f32.const 1e-6)))))
      (local.set $vrs (f32x4.splat (local.get $rs)))
      (local.set $i (i32.const 0))
      (loop $normloop
        ;;@repeat u = 0..3
        (v128.store offset=${u * 16} align=4 (i32.add (local.get $yp) (local.get $i))
          (f32x4.mul (f32x4.mul (v128.load offset=${u * 16} align=4 (i32.add (local.get $xp) (local.get $i))) (local.get $vrs))
                     (v128.load offset=${u * 16} align=4 (i32.add (local.get $scale1) (local.get $i)))))
        ;;@endrepeat
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br_if $normloop (i32.lt_u (local.get $i) (local.get $d4)))
      )
      (local.set $j (i32.add (local.get $j) (i32.const 1)))
      (br $jloop)
    )
  )
)

(func $zcrmsnorm_rows
  (param $X i32) (param $scale1 i32) (param $Y i32) (param $J i32) (param $D i32)
  (call $zcrmsnorm_rows_range (local.get $X) (local.get $scale1) (local.get $Y) (i32.const 0) (local.get $J) (local.get $D))
)

;; RMS unit norm range [j_start .. j_end)
(func $rms_unit_rows_range
  (param $X i32) (param $Y i32) (param $j_start i32) (param $j_end i32) (param $D i32)
  (local $j i32) (local $i i32) (local $d4 i32) (local $xp i32) (local $yp i32)
  (local $inv_d f32) (local $vrs v128)
  (local $s0 v128) (local $s1 v128) (local $s2 v128) (local $s3 v128) (local $v v128)
  (local.set $d4 (i32.shl (local.get $D) (i32.const 2)))
  (local.set $inv_d (f32.div (f32.const 1.0) (f32.convert_i32_u (local.get $D))))
  (local.set $j (local.get $j_start))
  (block $done
    (loop $jloop
      (br_if $done (i32.ge_u (local.get $j) (local.get $j_end)))
      (local.set $xp (i32.add (local.get $X) (i32.mul (local.get $j) (local.get $d4))))
      (local.set $yp (i32.add (local.get $Y) (i32.mul (local.get $j) (local.get $d4))))
      (local.set $s0 (v128.const f32x4 0 0 0 0)) (local.set $s1 (v128.const f32x4 0 0 0 0))
      (local.set $s2 (v128.const f32x4 0 0 0 0)) (local.set $s3 (v128.const f32x4 0 0 0 0))
      (local.set $i (i32.const 0))
      (loop $sloop
        ;;@repeat u = 0..3
        (local.set $v (v128.load offset=${u * 16} align=4 (i32.add (local.get $xp) (local.get $i))))
        (local.set $s${u} (f32x4.relaxed_madd (local.get $v) (local.get $v) (local.get $s${u})))
        ;;@endrepeat
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br_if $sloop (i32.lt_u (local.get $i) (local.get $d4)))
      )
      (local.set $vrs (f32x4.splat (f32.div (f32.const 1.0)
        (f32.sqrt (f32.add (f32.mul (call $hsum_f32x4 (f32x4.add (f32x4.add (local.get $s0) (local.get $s1)) (f32x4.add (local.get $s2) (local.get $s3)))) (local.get $inv_d))
                           (f32.const 1e-6))))))
      (local.set $i (i32.const 0))
      (loop $nloop
        ;;@repeat u = 0..3
        (v128.store offset=${u * 16} align=4 (i32.add (local.get $yp) (local.get $i))
          (f32x4.mul (v128.load offset=${u * 16} align=4 (i32.add (local.get $xp) (local.get $i))) (local.get $vrs)))
        ;;@endrepeat
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br_if $nloop (i32.lt_u (local.get $i) (local.get $d4)))
      )
      (local.set $j (i32.add (local.get $j) (i32.const 1)))
      (br $jloop)
    )
  )
)

(func $rms_unit_rows
  (param $X i32) (param $Y i32) (param $J i32) (param $D i32)
  (call $rms_unit_rows_range (local.get $X) (local.get $Y) (i32.const 0) (local.get $J) (local.get $D))
)

;; In-place 4x4 Sinkhorn (20 iterations) on 16 floats at `ptr` (row-major 4x4 logits -> doubly stochastic!)
;; Uses fast probability-space path when (max - min) <= 35, and exact log-space Sinkhorn otherwise
;; (prevents exp(-87) clamp underflow on wide-range mHC logits such as Encoder L1 [-94, +154]).
(func $sinkhorn_4x4 (param $ptr i32)
  (local $r0 v128) (local $r1 v128) (local $r2 v128) (local $r3 v128)
  (local $mx f32) (local $mn f32) (local $vmx v128) (local $cs v128) (local $cm v128)
  (local $lse f32) (local $it i32)
  (local.set $r0 (v128.load offset=0  align=4 (local.get $ptr)))
  (local.set $r1 (v128.load offset=16 align=4 (local.get $ptr)))
  (local.set $r2 (v128.load offset=32 align=4 (local.get $ptr)))
  (local.set $r3 (v128.load offset=48 align=4 (local.get $ptr)))
  (local.set $mx (call $hmax_f32x4 (f32x4.pmax (f32x4.pmax (local.get $r0) (local.get $r1)) (f32x4.pmax (local.get $r2) (local.get $r3)))))
  (local.set $mn (f32.neg (call $hmax_f32x4 (f32x4.neg (f32x4.pmin (f32x4.pmin (local.get $r0) (local.get $r1)) (f32x4.pmin (local.get $r2) (local.get $r3)))))))

  (if (f32.le (f32.sub (local.get $mx) (local.get $mn)) (f32.const 35.0))
    (then
      (local.set $vmx (f32x4.splat (local.get $mx)))
      (local.set $r0 (call $exp4_f32 (f32x4.sub (local.get $r0) (local.get $vmx))))
      (local.set $r1 (call $exp4_f32 (f32x4.sub (local.get $r1) (local.get $vmx))))
      (local.set $r2 (call $exp4_f32 (f32x4.sub (local.get $r2) (local.get $vmx))))
      (local.set $r3 (call $exp4_f32 (f32x4.sub (local.get $r3) (local.get $vmx))))

      (local.set $it (i32.const 0))
      (loop $sloop
        ;; Row normalize: r_k /= sum(r_k)
        ;;@repeat k = 0..3
        (local.set $r${k} (f32x4.div (local.get $r${k}) (f32x4.splat (f32.add (call $hsum_f32x4 (local.get $r${k})) (f32.const 1e-30)))))
        ;;@endrepeat
        ;; Col normalize: cs = r0 + r1 + r2 + r3; r_k /= cs
        (local.set $cs (f32x4.add (f32x4.add (local.get $r0) (local.get $r1))
                                  (f32x4.add (local.get $r2) (local.get $r3))))
        (local.set $cs (f32x4.div (v128.const f32x4 1.0 1.0 1.0 1.0) (f32x4.add (local.get $cs) (v128.const f32x4 1e-30 1e-30 1e-30 1e-30))))
        ;;@repeat k = 0..3
        (local.set $r${k} (f32x4.mul (local.get $r${k}) (local.get $cs)))
        ;;@endrepeat
        (local.set $it (i32.add (local.get $it) (i32.const 1)))
        (br_if $sloop (i32.lt_u (local.get $it) (i32.const 20)))
      )
    )
    (else
      ;; Exact log-space Sinkhorn (20 iterations) — immune to arbitrary logit magnitudes
      (local.set $it (i32.const 0))
      (loop $logloop
        ;;@repeat k = 0..3
        (local.set $mx (call $hmax_f32x4 (local.get $r${k})))
        (local.set $lse (f32.add (local.get $mx)
          (call $log_f32 (call $hsum_f32x4 (call $exp4_f32 (f32x4.sub (local.get $r${k}) (f32x4.splat (local.get $mx))))))))
        (local.set $r${k} (f32x4.sub (local.get $r${k}) (f32x4.splat (local.get $lse))))
        ;;@endrepeat
        (local.set $cm (f32x4.pmax (f32x4.pmax (local.get $r0) (local.get $r1))
                                   (f32x4.pmax (local.get $r2) (local.get $r3))))
        (local.set $cs (f32x4.add
          (f32x4.add (call $exp4_f32 (f32x4.sub (local.get $r0) (local.get $cm)))
                     (call $exp4_f32 (f32x4.sub (local.get $r1) (local.get $cm))))
          (f32x4.add (call $exp4_f32 (f32x4.sub (local.get $r2) (local.get $cm)))
                     (call $exp4_f32 (f32x4.sub (local.get $r3) (local.get $cm))))))
        (local.set $cs (f32x4.replace_lane 0 (local.get $cs) (call $log_f32 (f32x4.extract_lane 0 (local.get $cs)))))
        (local.set $cs (f32x4.replace_lane 1 (local.get $cs) (call $log_f32 (f32x4.extract_lane 1 (local.get $cs)))))
        (local.set $cs (f32x4.replace_lane 2 (local.get $cs) (call $log_f32 (f32x4.extract_lane 2 (local.get $cs)))))
        (local.set $cs (f32x4.replace_lane 3 (local.get $cs) (call $log_f32 (f32x4.extract_lane 3 (local.get $cs)))))
        (local.set $cs (f32x4.add (local.get $cm) (local.get $cs)))
        ;;@repeat k = 0..3
        (local.set $r${k} (f32x4.sub (local.get $r${k}) (local.get $cs)))
        ;;@endrepeat
        (local.set $it (i32.add (local.get $it) (i32.const 1)))
        (br_if $logloop (i32.lt_u (local.get $it) (i32.const 20)))
      )
      (local.set $r0 (call $exp4_f32 (local.get $r0)))
      (local.set $r1 (call $exp4_f32 (local.get $r1)))
      (local.set $r2 (call $exp4_f32 (local.get $r2)))
      (local.set $r3 (call $exp4_f32 (local.get $r3)))
    )
  )
  (v128.store offset=0  align=4 (local.get $ptr) (local.get $r0))
  (v128.store offset=16 align=4 (local.get $ptr) (local.get $r1))
  (v128.store offset=32 align=4 (local.get $ptr) (local.get $r2))
  (v128.store offset=48 align=4 (local.get $ptr) (local.get $r3))
)

;; In-place Softmax over `len` f32s at `ptr` (used for attention rows and Hada cond[8])
(func $softmax_inplace (param $ptr i32) (param $len i32)
  (local $i i32) (local $n4 i32) (local $mx f32) (local $sum f32) (local $v f32)
  (local $vmx v128) (local $vsum v128) (local $ve v128)
  (local.set $n4 (i32.and (local.get $len) (i32.const -4)))
  (local.set $vmx (v128.const f32x4 -1e30 -1e30 -1e30 -1e30))
  (local.set $i (i32.const 0))
  (block $m4d
    (loop $m4
      (br_if $m4d (i32.ge_u (local.get $i) (local.get $n4)))
      (local.set $vmx (f32x4.pmax (local.get $vmx) (v128.load align=4 (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2))))))
      (local.set $i (i32.add (local.get $i) (i32.const 4)))
      (br $m4)
    )
  )
  (local.set $mx (call $hmax_f32x4 (local.get $vmx)))
  (block $mtd
    (loop $mt
      (br_if $mtd (i32.ge_u (local.get $i) (local.get $len)))
      (local.set $v (f32.load (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2)))))
      (if (f32.gt (local.get $v) (local.get $mx)) (then (local.set $mx (local.get $v))))
      (local.set $i (i32.add (local.get $i) (i32.const 1)))
      (br $mt)
    )
  )
  (local.set $vmx (f32x4.splat (local.get $mx)))
  (local.set $vsum (v128.const f32x4 0 0 0 0))
  (local.set $i (i32.const 0))
  (block $e4d
    (loop $e4
      (br_if $e4d (i32.ge_u (local.get $i) (local.get $n4)))
      (local.set $ve (call $exp4_f32 (f32x4.sub (v128.load align=4 (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2)))) (local.get $vmx))))
      (v128.store align=4 (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2))) (local.get $ve))
      (local.set $vsum (f32x4.add (local.get $vsum) (local.get $ve)))
      (local.set $i (i32.add (local.get $i) (i32.const 4)))
      (br $e4)
    )
  )
  (local.set $sum (call $hsum_f32x4 (local.get $vsum)))
  (block $etd
    (loop $et
      (br_if $etd (i32.ge_u (local.get $i) (local.get $len)))
      (local.set $v (call $exp_f32 (f32.sub (f32.load (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2)))) (local.get $mx))))
      (f32.store (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2))) (local.get $v))
      (local.set $sum (f32.add (local.get $sum) (local.get $v)))
      (local.set $i (i32.add (local.get $i) (i32.const 1)))
      (br $et)
    )
  )
  (local.set $sum (f32.div (f32.const 1.0) (f32.add (local.get $sum) (f32.const 1e-30))))
  (local.set $vsum (f32x4.splat (local.get $sum)))
  (local.set $i (i32.const 0))
  (block $n4d
    (loop $n4l
      (br_if $n4d (i32.ge_u (local.get $i) (local.get $n4)))
      (v128.store align=4 (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2)))
        (f32x4.mul (v128.load align=4 (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2)))) (local.get $vsum)))
      (local.set $i (i32.add (local.get $i) (i32.const 4)))
      (br $n4l)
    )
  )
  (block $ntd
    (loop $ntl
      (br_if $ntd (i32.ge_u (local.get $i) (local.get $len)))
      (f32.store (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2)))
        (f32.mul (f32.load (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2)))) (local.get $sum)))
      (local.set $i (i32.add (local.get $i) (i32.const 1)))
      (br $ntl)
    )
  )
)

;; Apply RoPE in-place to [T, H, 48] (half = 24 floats = 6 v128 per head!)
;; cos_tab, sin_tab: [max_len, 24] f32, starting at position `pos0`
(func $apply_rope_48 (param $X i32) (param $cos_tab i32) (param $sin_tab i32) (param $T i32) (param $H i32) (param $pos0 i32)
  (local $t i32) (local $h i32) (local $cp i32) (local $sp i32) (local $xp i32)
  (local $x1 v128) (local $x2 v128) (local $vc v128) (local $vs v128)
  (local.set $t (i32.const 0))
  (block $tdone
    (loop $tloop
      (br_if $tdone (i32.ge_u (local.get $t) (local.get $T)))
      (local.set $cp (i32.add (local.get $cos_tab) (i32.mul (i32.add (local.get $pos0) (local.get $t)) (i32.const 96))))
      (local.set $sp (i32.add (local.get $sin_tab) (i32.mul (i32.add (local.get $pos0) (local.get $t)) (i32.const 96))))
      (local.set $h (i32.const 0))
      (loop $hloop
        (local.set $xp (i32.add (local.get $X) (i32.mul (i32.add (i32.mul (local.get $t) (local.get $H)) (local.get $h)) (i32.const 192))))
        ;; 24 floats = 6 v128 vectors!
        ;;@repeat u = 0..5
        (local.set $x1 (v128.load offset=${u * 16} align=4 (local.get $xp)))
        (local.set $x2 (v128.load offset=${96 + u * 16} align=4 (local.get $xp)))
        (local.set $vc (v128.load offset=${u * 16} align=4 (local.get $cp)))
        (local.set $vs (v128.load offset=${u * 16} align=4 (local.get $sp)))
        (v128.store offset=${u * 16} align=4 (local.get $xp)
          (f32x4.relaxed_nmadd (local.get $x2) (local.get $vs) (f32x4.mul (local.get $x1) (local.get $vc))))
        (v128.store offset=${96 + u * 16} align=4 (local.get $xp)
          (f32x4.relaxed_madd (local.get $x1) (local.get $vs) (f32x4.mul (local.get $x2) (local.get $vc))))
        ;;@endrepeat
        (local.set $h (i32.add (local.get $h) (i32.const 1)))
        (br_if $hloop (i32.lt_u (local.get $h) (local.get $H)))
      )
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br $tloop)
    )
  )
)
