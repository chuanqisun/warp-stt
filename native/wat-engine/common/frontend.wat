;; SPDX-License-Identifier: Apache-2.0
;; Whistle WAT Engine V2 — Sparse Mel Filterbank + Parallelized Frontend (STFT + Mel + 3-Stage Stem)
;; V2 Upgrades:
;;   1) Sparse mel filterbank: only dots [k0[m] .. k1[m]) (~8 bins vs 260!) -> ~5x faster Mel!
;;   2) Range-sliced STFT/Mel + parallel Stem convs + MT linear_dispatch in Stem!

;; In-place 512-pt Radix-2 Cooley-Tukey FFT on (re[512], im[512]) f32
(func $fft512 (param $re i32) (param $im i32) (param $fft_tab i32)
  (local $i i32) (local $j i32) (local $len i32) (local $half i32) (local $step i32) (local $k i32)
  (local $a i32) (local $b i32)
  (local $tr f32) (local $ti f32) (local $c f32) (local $s f32) (local $ur f32) (local $ui f32)
  (local $cos_tab i32) (local $sin_tab i32)

  (local.set $cos_tab (i32.add (local.get $fft_tab) (i32.const 2048)))
  (local.set $sin_tab (i32.add (local.get $fft_tab) (i32.const 3072)))

  (local.set $i (i32.const 0))
  (loop $brloop
    (local.set $j (i32.load (i32.add (local.get $fft_tab) (i32.shl (local.get $i) (i32.const 2)))))
    (if (i32.lt_u (local.get $i) (local.get $j))
      (then
        (local.set $a (i32.shl (local.get $i) (i32.const 2)))
        (local.set $b (i32.shl (local.get $j) (i32.const 2)))
        (local.set $tr (f32.load (i32.add (local.get $re) (local.get $a))))
        (f32.store (i32.add (local.get $re) (local.get $a)) (f32.load (i32.add (local.get $re) (local.get $b))))
        (f32.store (i32.add (local.get $re) (local.get $b)) (local.get $tr))
        (local.set $ti (f32.load (i32.add (local.get $im) (local.get $a))))
        (f32.store (i32.add (local.get $im) (local.get $a)) (f32.load (i32.add (local.get $im) (local.get $b))))
        (f32.store (i32.add (local.get $im) (local.get $b)) (local.get $ti))
      )
    )
    (local.set $i (i32.add (local.get $i) (i32.const 1)))
    (br_if $brloop (i32.lt_u (local.get $i) (i32.const 512)))
  )

  ;; Stage len=2 (twiddle = 1+0i, unrolled no trig!)
  (local.set $i (i32.const 0))
  (loop $s2
    (local.set $a (i32.shl (local.get $i) (i32.const 2)))
    (local.set $ur (f32.load offset=0 (i32.add (local.get $re) (local.get $a))))
    (local.set $tr (f32.load offset=4 (i32.add (local.get $re) (local.get $a))))
    (f32.store offset=0 (i32.add (local.get $re) (local.get $a)) (f32.add (local.get $ur) (local.get $tr)))
    (f32.store offset=4 (i32.add (local.get $re) (local.get $a)) (f32.sub (local.get $ur) (local.get $tr)))
    (local.set $ui (f32.load offset=0 (i32.add (local.get $im) (local.get $a))))
    (local.set $ti (f32.load offset=4 (i32.add (local.get $im) (local.get $a))))
    (f32.store offset=0 (i32.add (local.get $im) (local.get $a)) (f32.add (local.get $ui) (local.get $ti)))
    (f32.store offset=4 (i32.add (local.get $im) (local.get $a)) (f32.sub (local.get $ui) (local.get $ti)))
    (local.set $i (i32.add (local.get $i) (i32.const 2)))
    (br_if $s2 (i32.lt_u (local.get $i) (i32.const 512)))
  )

  ;; Stages len = 4 .. 512
  (local.set $len (i32.const 4))
  (loop $sloop
    (local.set $half (i32.shr_u (local.get $len) (i32.const 1)))
    (local.set $step (i32.div_u (i32.const 512) (local.get $len)))
    (local.set $i (i32.const 0))
    (loop $iloop
      (local.set $j (i32.const 0))
      (loop $jloop
        (local.set $k (i32.shl (i32.mul (local.get $j) (local.get $step)) (i32.const 2)))
        (local.set $c (f32.load (i32.add (local.get $cos_tab) (local.get $k))))
        (local.set $s (f32.load (i32.add (local.get $sin_tab) (local.get $k))))
        (local.set $a (i32.shl (i32.add (local.get $i) (local.get $j)) (i32.const 2)))
        (local.set $b (i32.shl (i32.add (i32.add (local.get $i) (local.get $j)) (local.get $half)) (i32.const 2)))
        (local.set $ur (f32.load (i32.add (local.get $re) (local.get $b))))
        (local.set $ui (f32.load (i32.add (local.get $im) (local.get $b))))
        (local.set $tr (f32.sub (f32.mul (local.get $ur) (local.get $c)) (f32.mul (local.get $ui) (local.get $s))))
        (local.set $ti (f32.add (f32.mul (local.get $ur) (local.get $s)) (f32.mul (local.get $ui) (local.get $c))))
        (local.set $ur (f32.load (i32.add (local.get $re) (local.get $a))))
        (local.set $ui (f32.load (i32.add (local.get $im) (local.get $a))))
        (f32.store (i32.add (local.get $re) (local.get $b)) (f32.sub (local.get $ur) (local.get $tr)))
        (f32.store (i32.add (local.get $im) (local.get $b)) (f32.sub (local.get $ui) (local.get $ti)))
        (f32.store (i32.add (local.get $re) (local.get $a)) (f32.add (local.get $ur) (local.get $tr)))
        (f32.store (i32.add (local.get $im) (local.get $a)) (f32.add (local.get $ui) (local.get $ti)))
        (local.set $j (i32.add (local.get $j) (i32.const 1)))
        (br_if $jloop (i32.lt_u (local.get $j) (local.get $half)))
      )
      (local.set $i (i32.add (local.get $i) (local.get $len)))
      (br_if $iloop (i32.lt_u (local.get $i) (i32.const 512)))
    )
    (local.set $len (i32.shl (local.get $len) (i32.const 1)))
    (br_if $sloop (i32.le_u (local.get $len) (i32.const 512)))
  )
)

;; Sparse STFT + Log-Mel for frame slice [t_start .. t_end)!
;; fb_sparse layout (at `fbs`):
;;   0..319   : k_start[80] i32
;;   320..639 : k_end[80]   i32
;;   640..959 : w_off[80]   i32 (byte offset into compact weights starting at fbs + 960)
;;   960..    : compact non-zero f32 filter weights (~15x fewer MACs!)
(func $mel_frames_range
  (param $pcm i32) (param $n_samples i32) (param $gain f32)
  (param $fbs i32) (param $fft_tab i32) (param $mel i32) (param $scratch i32)
  (param $t_start i32) (param $t_end i32)
  (local $t i32) (local $i i32) (local $k i32) (local $k0 i32) (local $k1 i32) (local $m i32) (local $s0 i32)
  (local $re i32) (local $im i32) (local $pw i32) (local $hann i32) (local $wp i32) (local $mp i32)
  (local $v f32) (local $u f32) (local $sum f32)
  (local $vr v128) (local $vi v128)

  (local.set $re (local.get $scratch))
  (local.set $im (i32.add (local.get $scratch) (i32.const 2048)))
  (local.set $pw (i32.add (local.get $scratch) (i32.const 4096)))
  (local.set $hann (i32.add (local.get $fft_tab) (i32.const 4096)))

  (local.set $t (local.get $t_start))
  (block $tdone
    (loop $tloop
      (br_if $tdone (i32.ge_u (local.get $t) (local.get $t_end)))
      (memory.fill (local.get $re) (i32.const 0) (i32.const 2048))
      (memory.fill (local.get $im) (i32.const 0) (i32.const 2048))
      (local.set $s0 (i32.sub (i32.mul (local.get $t) (i32.const 160)) (i32.const 200)))
      (local.set $i (i32.const 0))
      (loop $wloop
        (local.set $k (i32.add (local.get $s0) (local.get $i)))
        (if (i32.and (i32.ge_s (local.get $k) (i32.const 0)) (i32.lt_s (local.get $k) (local.get $n_samples)))
          (then
            (f32.store (i32.add (local.get $re) (i32.shl (local.get $i) (i32.const 2)))
              (f32.mul (f32.mul (f32.load (i32.add (local.get $pcm) (i32.shl (local.get $k) (i32.const 2)))) (local.get $gain))
                       (f32.load (i32.add (local.get $hann) (i32.shl (local.get $i) (i32.const 2))))))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br_if $wloop (i32.lt_u (local.get $i) (i32.const 400)))
      )
      (call $fft512 (local.get $re) (local.get $im) (local.get $fft_tab))

      ;; Power spectrum pw[0..256]
      (local.set $i (i32.const 0))
      (loop $ploop
        (local.set $vr (v128.load align=4 (i32.add (local.get $re) (local.get $i))))
        (local.set $vi (v128.load align=4 (i32.add (local.get $im) (local.get $i))))
        (v128.store align=4 (i32.add (local.get $pw) (local.get $i))
          (f32x4.relaxed_madd (local.get $vr) (local.get $vr) (f32x4.mul (local.get $vi) (local.get $vi))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br_if $ploop (i32.lt_u (local.get $i) (i32.const 1024)))
      )
      (local.set $v (f32.load offset=1024 (local.get $re)))
      (local.set $u (f32.load offset=1024 (local.get $im)))
      (f32.store offset=1024 (local.get $pw) (f32.add (f32.mul (local.get $v) (local.get $v)) (f32.mul (local.get $u) (local.get $u))))

      ;; Sparse mel dot product (~8 nonzero bins per filter instead of 260!)
      (local.set $mp (i32.add (local.get $mel) (i32.mul (local.get $t) (i32.const 320))))
      (local.set $m (i32.const 0))
      (loop $mloop
        (local.set $k0 (i32.load offset=0   (i32.add (local.get $fbs) (i32.shl (local.get $m) (i32.const 2)))))
        (local.set $k1 (i32.load offset=320 (i32.add (local.get $fbs) (i32.shl (local.get $m) (i32.const 2)))))
        (local.set $wp (i32.add (local.get $fbs) (i32.load offset=640 (i32.add (local.get $fbs) (i32.shl (local.get $m) (i32.const 2))))))
        (local.set $sum (f32.const 0.0))
        (local.set $k (local.get $k0))
        (block $kdone
          (loop $kloop
            (br_if $kdone (i32.ge_u (local.get $k) (local.get $k1)))
            (local.set $sum (f32.add (local.get $sum)
              (f32.mul (f32.load (i32.add (local.get $pw) (i32.shl (local.get $k) (i32.const 2))))
                       (f32.load (local.get $wp)))))
            (local.set $wp (i32.add (local.get $wp) (i32.const 4)))
            (local.set $k (i32.add (local.get $k) (i32.const 1)))
            (br $kloop)
          )
        )
        (f32.store (i32.add (local.get $mp) (i32.shl (local.get $m) (i32.const 2)))
          (call $log_f32 (f32.add (local.get $sum) (f32.const 5.960464477539063e-8))))
        (local.set $m (i32.add (local.get $m) (i32.const 1)))
        (br_if $mloop (i32.lt_u (local.get $m) (i32.const 80)))
      )
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br $tloop)
    )
  )
)

;; Compute full normalized log-mel (dispatches STFT/Mel across workers if ctrl != 0!)
(func $compute_log_mel (export "compute_log_mel")
  (param $ctrl i32) (param $pcm i32) (param $n_samples i32) (param $gain f32)
  (param $fbs i32) (param $fft_tab i32) (param $mel i32) (param $scratch i32)
  (result i32)
  (local $T i32) (local $t i32) (local $m i32) (local $mp i32)
  (local $inv_t f32) (local $inv_tm1 f32) (local $vr v128) (local $vi v128) (local $s0v v128) (local $s1v v128)

  (local.set $T (i32.div_u (local.get $n_samples) (i32.const 160)))
  (if (i32.lt_u (local.get $T) (i32.const 1)) (then (return (i32.const 0))))

  ;; Parallelize STFT/Mel across workers via op=5!
  (call $dispatch_mel (local.get $ctrl) (local.get $pcm) (local.get $n_samples) (local.get $gain)
    (local.get $fbs) (local.get $fft_tab) (local.get $mel) (local.get $scratch) (local.get $T))

  ;; Per-channel mean/std normalization (vectorized 4 mel channels at a time — < 0.05 ms!)
  (local.set $inv_t (f32.div (f32.const 1.0) (f32.convert_i32_u (local.get $T))))
  (local.set $inv_tm1 (select (f32.div (f32.const 1.0) (f32.convert_i32_u (i32.sub (local.get $T) (i32.const 1)))) (f32.const 0.0) (i32.gt_u (local.get $T) (i32.const 1))))
  (local.set $m (i32.const 0))
  (loop $norm_m
    (local.set $s0v (v128.const f32x4 0 0 0 0))
    (local.set $t (i32.const 0))
    (loop $sum_t
      (local.set $s0v (f32x4.add (local.get $s0v) (v128.load align=4 (i32.add (local.get $mel) (i32.add (i32.mul (local.get $t) (i32.const 320)) (local.get $m))))))
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br_if $sum_t (i32.lt_u (local.get $t) (local.get $T)))
    )
    (local.set $vr (f32x4.mul (local.get $s0v) (f32x4.splat (local.get $inv_t))))
    (local.set $s1v (v128.const f32x4 0 0 0 0))
    (local.set $t (i32.const 0))
    (loop $var_t
      (local.set $vi (f32x4.sub (v128.load align=4 (i32.add (local.get $mel) (i32.add (i32.mul (local.get $t) (i32.const 320)) (local.get $m)))) (local.get $vr)))
      (local.set $s1v (f32x4.relaxed_madd (local.get $vi) (local.get $vi) (local.get $s1v)))
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br_if $var_t (i32.lt_u (local.get $t) (local.get $T)))
    )
    (local.set $vi (f32x4.div (v128.const f32x4 1.0 1.0 1.0 1.0)
      (f32x4.add (f32x4.sqrt (f32x4.mul (local.get $s1v) (f32x4.splat (local.get $inv_tm1)))) (v128.const f32x4 1e-5 1e-5 1e-5 1e-5))))
    (local.set $t (i32.const 0))
    (loop $app_t
      (local.set $mp (i32.add (local.get $mel) (i32.add (i32.mul (local.get $t) (i32.const 320)) (local.get $m))))
      (v128.store align=4 (local.get $mp) (f32x4.mul (f32x4.sub (v128.load align=4 (local.get $mp)) (local.get $vr)) (local.get $vi)))
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br_if $app_t (i32.lt_u (local.get $t) (local.get $T)))
    )
    (local.set $m (i32.add (local.get $m) (i32.const 16)))
    (br_if $norm_m (i32.lt_u (local.get $m) (i32.const 320)))
  )
  (local.get $T)
)

;; Stage 0 Conv2d range [ot_start .. ot_end): 1 -> 128 channels, 3x3 stride 2 pad 1
(func $stem_conv0_range (param $in i32) (param $w i32) (param $out i32) (param $T i32) (param $ot_start i32) (param $ot_end i32)
  (local $ot i32) (local $of i32) (local $kh i32) (local $kw i32)
  (local $it i32) (local $ifreq i32) (local $c i32) (local $op i32) (local $wp i32) (local $vx v128)
  (if (i32.ge_u (local.get $ot_start) (local.get $ot_end)) (then (return)))
  (memory.fill (i32.add (local.get $out) (i32.mul (local.get $ot_start) (i32.const 20480))) (i32.const 0)
               (i32.mul (i32.sub (local.get $ot_end) (local.get $ot_start)) (i32.const 20480)))
  (local.set $ot (local.get $ot_start))
  (loop $otloop
    (local.set $of (i32.const 0))
    (loop $ofloop
      (local.set $op (i32.add (local.get $out) (i32.shl (i32.add (i32.mul (local.get $ot) (i32.const 40)) (local.get $of)) (i32.const 9))))
      (local.set $kh (i32.const 0))
      (loop $khloop
        (local.set $it (i32.sub (i32.add (i32.shl (local.get $ot) (i32.const 1)) (local.get $kh)) (i32.const 1)))
        (if (i32.and (i32.ge_s (local.get $it) (i32.const 0)) (i32.lt_s (local.get $it) (local.get $T)))
          (then
            (local.set $kw (i32.const 0))
            (loop $kwloop
              (local.set $ifreq (i32.sub (i32.add (i32.shl (local.get $of) (i32.const 1)) (local.get $kw)) (i32.const 1)))
              (if (i32.and (i32.ge_s (local.get $ifreq) (i32.const 0)) (i32.lt_s (local.get $ifreq) (i32.const 80)))
                (then
                  (local.set $vx (f32x4.splat (f32.load (i32.add (local.get $in)
                    (i32.shl (i32.add (i32.mul (local.get $it) (i32.const 80)) (local.get $ifreq)) (i32.const 2))))))
                  (local.set $wp (i32.add (local.get $w) (i32.shl (i32.add (i32.mul (local.get $kh) (i32.const 3)) (local.get $kw)) (i32.const 9))))
                  (local.set $c (i32.const 0))
                  (loop $cloop
                    ;;@repeat u = 0..3
                    (v128.store offset=${u * 16} align=4 (i32.add (local.get $op) (local.get $c))
                      (f32x4.relaxed_madd (local.get $vx) (v128.load offset=${u * 16} align=4 (i32.add (local.get $wp) (local.get $c)))
                                         (v128.load offset=${u * 16} align=4 (i32.add (local.get $op) (local.get $c)))))
                    ;;@endrepeat
                    (local.set $c (i32.add (local.get $c) (i32.const 64)))
                    (br_if $cloop (i32.lt_u (local.get $c) (i32.const 512)))
                  )
                )
              )
              (local.set $kw (i32.add (local.get $kw) (i32.const 1)))
              (br_if $kwloop (i32.lt_u (local.get $kw) (i32.const 3)))
            )
          )
        )
        (local.set $kh (i32.add (local.get $kh) (i32.const 1)))
        (br_if $khloop (i32.lt_u (local.get $kh) (i32.const 3)))
      )
      (local.set $of (i32.add (local.get $of) (i32.const 1)))
      (br_if $ofloop (i32.lt_u (local.get $of) (i32.const 40)))
    )
    (local.set $ot (i32.add (local.get $ot) (i32.const 1)))
    (br_if $otloop (i32.lt_u (local.get $ot) (local.get $ot_end)))
  )
)

;; Depthwise 3x3 stride 2 pad 1 on 128 channels for [ot_start .. ot_end) (assumes `in` already SiLU'd!)
(func $stem_dw128_range (param $in i32) (param $dw i32) (param $out i32) (param $T i32) (param $F i32) (param $ot_start i32) (param $ot_end i32)
  (local $Fo i32) (local $ot i32) (local $of i32) (local $kh i32) (local $kw i32)
  (local $it i32) (local $ifreq i32) (local $c i32) (local $op i32) (local $ip i32) (local $wp i32)
  (if (i32.ge_u (local.get $ot_start) (local.get $ot_end)) (then (return)))
  (local.set $Fo (i32.shr_u (local.get $F) (i32.const 1)))
  (memory.fill (i32.add (local.get $out) (i32.shl (i32.mul (local.get $ot_start) (local.get $Fo)) (i32.const 9))) (i32.const 0)
               (i32.shl (i32.mul (i32.sub (local.get $ot_end) (local.get $ot_start)) (local.get $Fo)) (i32.const 9)))
  (local.set $ot (local.get $ot_start))
  (loop $otloop
    (local.set $of (i32.const 0))
    (loop $ofloop
      (local.set $op (i32.add (local.get $out) (i32.shl (i32.add (i32.mul (local.get $ot) (local.get $Fo)) (local.get $of)) (i32.const 9))))
      (local.set $kh (i32.const 0))
      (loop $khloop
        (local.set $it (i32.sub (i32.add (i32.shl (local.get $ot) (i32.const 1)) (local.get $kh)) (i32.const 1)))
        (if (i32.and (i32.ge_s (local.get $it) (i32.const 0)) (i32.lt_s (local.get $it) (local.get $T)))
          (then
            (local.set $kw (i32.const 0))
            (loop $kwloop
              (local.set $ifreq (i32.sub (i32.add (i32.shl (local.get $of) (i32.const 1)) (local.get $kw)) (i32.const 1)))
              (if (i32.and (i32.ge_s (local.get $ifreq) (i32.const 0)) (i32.lt_s (local.get $ifreq) (local.get $F)))
                (then
                  (local.set $ip (i32.add (local.get $in) (i32.shl (i32.add (i32.mul (local.get $it) (local.get $F)) (local.get $ifreq)) (i32.const 9))))
                  (local.set $wp (i32.add (local.get $dw) (i32.shl (i32.add (i32.mul (local.get $kh) (i32.const 3)) (local.get $kw)) (i32.const 9))))
                  (local.set $c (i32.const 0))
                  (loop $cloop
                    ;;@repeat u = 0..3
                    (v128.store offset=${u * 16} align=4 (i32.add (local.get $op) (local.get $c))
                      (f32x4.relaxed_madd (v128.load offset=${u * 16} align=4 (i32.add (local.get $ip) (local.get $c)))
                                         (v128.load offset=${u * 16} align=4 (i32.add (local.get $wp) (local.get $c)))
                                         (v128.load offset=${u * 16} align=4 (i32.add (local.get $op) (local.get $c)))))
                    ;;@endrepeat
                    (local.set $c (i32.add (local.get $c) (i32.const 64)))
                    (br_if $cloop (i32.lt_u (local.get $c) (i32.const 512)))
                  )
                )
              )
              (local.set $kw (i32.add (local.get $kw) (i32.const 1)))
              (br_if $kwloop (i32.lt_u (local.get $kw) (i32.const 3)))
            )
          )
        )
        (local.set $kh (i32.add (local.get $kh) (i32.const 1)))
        (br_if $khloop (i32.lt_u (local.get $kh) (i32.const 3)))
      )
      (local.set $of (i32.add (local.get $of) (i32.const 1)))
      (br_if $ofloop (i32.lt_u (local.get $of) (local.get $Fo)))
    )
    (local.set $ot (i32.add (local.get $ot) (i32.const 1)))
    (br_if $otloop (i32.lt_u (local.get $ot) (local.get $ot_end)))
  )
)

;; Parallel SiLU in-place over [byte_start .. byte_end)
(func $silu_inplace_range (param $buf i32) (param $b_start i32) (param $b_end i32)
  (local $i i32)
  (local.set $i (local.get $b_start))
  (block $done
    (loop $sloop
      (br_if $done (i32.ge_u (local.get $i) (local.get $b_end)))
      (v128.store align=4 (i32.add (local.get $buf) (local.get $i))
        (call $silu4_f32 (v128.load align=4 (i32.add (local.get $buf) (local.get $i)))))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br $sloop)
    )
  )
)

;; Full Parallelized Conv Stem: mel[T_mel, 80] -> out[T_enc, 512], returns T_enc!
(func $run_stem (export "run_stem")
  (param $ctrl i32) (param $mel i32) (param $T_mel i32) (param $sd i32) (param $out i32)
  (param $bufA i32) (param $bufB i32) (param $scratch i32) (param $xq i32) (param $sx i32) (param $sumx i32)
  (result i32)
  (local $T1 i32) (local $T2 i32) (local $T3 i32) (local $t i32) (local $f i32) (local $c i32)
  (local $src i32) (local $dst i32)

  (local.set $T1 (i32.shr_u (i32.add (local.get $T_mel) (i32.const 1)) (i32.const 1)))
  (local.set $T2 (i32.shr_u (i32.add (local.get $T1) (i32.const 1)) (i32.const 1)))
  (local.set $T3 (i32.shr_u (i32.add (local.get $T2) (i32.const 1)) (i32.const 1)))

  ;; Stage 0: parallel stem_conv0
  (call $dispatch_stem0 (local.get $ctrl) (local.get $mel) (i32.load offset=0 (local.get $sd)) (local.get $bufA) (local.get $T_mel) (local.get $T1))

  ;; Stage 1: parallel silu + dw1 + MT pw1
  (call $dispatch_silu (local.get $ctrl) (local.get $bufA) (i32.mul (local.get $T1) (i32.const 20480)))
  (call $dispatch_stem_dw (local.get $ctrl) (local.get $bufA) (i32.load offset=4 (local.get $sd)) (local.get $bufB) (local.get $T1) (i32.const 40) (local.get $T2))
  (call $linear_dispatch (local.get $ctrl) (i32.load offset=8 (local.get $sd)) (i32.load offset=12 (local.get $sd))
    (local.get $bufB) (local.get $bufA) (local.get $scratch) (local.get $xq) (local.get $sx) (local.get $sumx)
    (i32.const 128) (i32.mul (local.get $T2) (i32.const 20)) (i32.const 128) (i32.const 10) (i32.const 0))

  ;; Stage 2: parallel silu + dw2 + MT pw2
  (call $dispatch_silu (local.get $ctrl) (local.get $bufA) (i32.mul (local.get $T2) (i32.const 10240)))
  (call $dispatch_stem_dw (local.get $ctrl) (local.get $bufA) (i32.load offset=16 (local.get $sd)) (local.get $bufB) (local.get $T2) (i32.const 20) (local.get $T3))
  (call $linear_dispatch (local.get $ctrl) (i32.load offset=20 (local.get $sd)) (i32.load offset=24 (local.get $sd))
    (local.get $bufB) (local.get $bufA) (local.get $scratch) (local.get $xq) (local.get $sx) (local.get $sumx)
    (i32.const 128) (i32.mul (local.get $T3) (i32.const 10)) (i32.const 128) (i32.const 10) (i32.const 0))

  ;; SiLU(bufA) + swapaxes(F=10, C=128) -> bufB [T3, 1280]
  (call $dispatch_silu (local.get $ctrl) (local.get $bufA) (i32.mul (local.get $T3) (i32.const 5120)))
  (local.set $t (i32.const 0))
  (loop $tr_t
    (local.set $src (i32.add (local.get $bufA) (i32.mul (local.get $t) (i32.const 5120))))
    (local.set $dst (i32.add (local.get $bufB) (i32.mul (local.get $t) (i32.const 5120))))
    (local.set $f (i32.const 0))
    (loop $tr_f
      (local.set $c (i32.const 0))
      (loop $tr_c
        (f32.store (i32.add (local.get $dst) (i32.shl (i32.add (i32.mul (local.get $c) (i32.const 10)) (local.get $f)) (i32.const 2)))
          (f32.load (i32.add (local.get $src) (i32.shl (i32.add (i32.mul (local.get $f) (i32.const 128)) (local.get $c)) (i32.const 2)))))
        (local.set $c (i32.add (local.get $c) (i32.const 1)))
        (br_if $tr_c (i32.lt_u (local.get $c) (i32.const 128)))
      )
      (local.set $f (i32.add (local.get $f) (i32.const 1)))
      (br_if $tr_f (i32.lt_u (local.get $f) (i32.const 10)))
    )
    (local.set $t (i32.add (local.get $t) (i32.const 1)))
    (br_if $tr_t (i32.lt_u (local.get $t) (local.get $T3)))
  )

  ;; Final stem linear: [T3, 1280] -> out [T3, 512]
  (call $linear_dispatch (local.get $ctrl) (i32.load offset=28 (local.get $sd)) (i32.load offset=32 (local.get $sd))
    (local.get $bufB) (local.get $out) (local.get $scratch) (local.get $xq) (local.get $sx) (local.get $sumx)
    (i32.const 512) (local.get $T3) (i32.const 1280) (i32.const 10) (i32.const 0))
  (local.get $T3)
)
