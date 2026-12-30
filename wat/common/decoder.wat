;; SPDX-License-Identifier: Apache-2.0
;; Whistle WAT Engine V2 — Autoregressive, Speculative (J-token), AND True Batched Multi-Beam Decoder!
;; V2 Upgrades:
;;   1) Uses zero-spill hada_u7_gemv4_mt for J=1 (~2.5x faster greedy & 2L draft!)
;;   2) TRUE BATCHED MULTI-BEAM `run_decoder_beams`: runs B=1..5 beams in ONE single J=B GEMM pass!
;;      Each beam slot `s` (0..4) owns its own KV/3-tap/engram history offset inside linear memory!
;;      `copy_beam_slot(src, dst, len)` copies only active length `len` via WASM memory.copy (<2 us!).

(func $f16_to_f32 (param $h i32) (result f32)
  (local $s i32) (local $e i32) (local $f i32)
  (local.set $s (i32.shl (i32.and (local.get $h) (i32.const 0x8000)) (i32.const 16)))
  (local.set $e (i32.and (i32.shr_u (local.get $h) (i32.const 10)) (i32.const 31)))
  (local.set $f (i32.and (local.get $h) (i32.const 1023)))
  (if (i32.eqz (local.get $e))
    (then
      (if (i32.eqz (local.get $f)) (then (return (f32.reinterpret_i32 (local.get $s)))))
      (return (f32.mul (select (f32.const -5.960464477539063e-8) (f32.const 5.960464477539063e-8) (i32.ne (local.get $s) (i32.const 0)))
                       (f32.convert_i32_u (local.get $f))))
    )
  )
  (f32.reinterpret_i32
    (i32.or (local.get $s)
      (i32.or (i32.shl (i32.add (local.get $e) (i32.const 112)) (i32.const 23))
              (i32.shl (local.get $f) (i32.const 13)))))
)

(func $dequant_cq2_group128 (param $packed i32) (param $norm_f16_ptr i32) (param $cb2 i32) (param $dst i32)
  (local $b i32) (local $byte i32) (local $nm f32) (local $i i32)
  (local.set $nm (f32.mul (call $f16_to_f32 (i32.load16_u (local.get $norm_f16_ptr))) (f32.const 0.08838834764831845)))
  (local.set $b (i32.const 0))
  (loop $bloop
    (local.set $byte (i32.load8_u (i32.add (local.get $packed) (local.get $b))))
    (local.set $i (i32.shl (local.get $b) (i32.const 4)))
    (f32.store offset=0  (i32.add (local.get $dst) (local.get $i)) (f32.mul (local.get $nm) (f32.load (i32.add (local.get $cb2) (i32.shl (i32.and (local.get $byte) (i32.const 3)) (i32.const 2))))))
    (f32.store offset=4  (i32.add (local.get $dst) (local.get $i)) (f32.mul (local.get $nm) (f32.load (i32.add (local.get $cb2) (i32.shl (i32.and (i32.shr_u (local.get $byte) (i32.const 2)) (i32.const 3)) (i32.const 2))))))
    (f32.store offset=8  (i32.add (local.get $dst) (local.get $i)) (f32.mul (local.get $nm) (f32.load (i32.add (local.get $cb2) (i32.shl (i32.and (i32.shr_u (local.get $byte) (i32.const 4)) (i32.const 3)) (i32.const 2))))))
    (f32.store offset=12 (i32.add (local.get $dst) (local.get $i)) (f32.mul (local.get $nm) (f32.load (i32.add (local.get $cb2) (i32.shl (i32.shr_u (local.get $byte) (i32.const 6)) (i32.const 2))))))
    (local.set $b (i32.add (local.get $b) (i32.const 1)))
    (br_if $bloop (i32.lt_u (local.get $b) (i32.const 32)))
  )
  (call $wht128_inplace (local.get $dst))
)

(func $dequant_emb_cq4_row (param $packed_row i32) (param $norms_row i32) (param $cb4 i32) (param $dst i32)
  (local $g i32) (local $b i32) (local $byte i32) (local $nm f32) (local $gp i32) (local $pp i32)
  (local.set $g (i32.const 0))
  (loop $gloop
    (local.set $nm (f32.mul (call $f16_to_f32 (i32.load16_u (i32.add (local.get $norms_row) (i32.shl (local.get $g) (i32.const 1))))) (f32.const 2.0)))
    (local.set $pp (i32.add (local.get $packed_row) (i32.shl (local.get $g) (i32.const 6))))
    (local.set $gp (i32.add (local.get $dst) (i32.shl (local.get $g) (i32.const 9))))
    (local.set $b (i32.const 0))
    (loop $bloop
      (local.set $byte (i32.load8_u (i32.add (local.get $pp) (local.get $b))))
      (f32.store offset=0 (i32.add (local.get $gp) (i32.shl (local.get $b) (i32.const 3)))
        (f32.mul (local.get $nm) (f32.load (i32.add (local.get $cb4) (i32.shl (i32.and (local.get $byte) (i32.const 15)) (i32.const 2))))))
      (f32.store offset=4 (i32.add (local.get $gp) (i32.shl (local.get $b) (i32.const 3)))
        (f32.mul (local.get $nm) (f32.load (i32.add (local.get $cb4) (i32.shl (i32.shr_u (local.get $byte) (i32.const 4)) (i32.const 2))))))
      (local.set $b (i32.add (local.get $b) (i32.const 1)))
      (br_if $bloop (i32.lt_u (local.get $b) (i32.const 64)))
    )
    (call $wht128_inplace (local.get $gp))
    (local.set $g (i32.add (local.get $g) (i32.const 1)))
    (br_if $gloop (i32.lt_u (local.get $g) (i32.const 4)))
  )
)

;; ============================================================================
;; Unified Engram Site Computation!
;; Works in BOTH modes:
;;   is_beam_batch == 0: sequential J tokens of slot 0 at positions [pos0 .. pos0+J-1]
;;   is_beam_batch == 1: B independent beams (j = 0..B-1) ALL at position `pos0`,
;;                       beam j uses slot `s = beam_slots[j]` and token history `tokens_base + s * 1280`!
;; eng_desc (at `egd`, 64 bytes):
;;   0: tables_packed, 4: tables_norms, 8: keyW, 12: keyN, 16: valW, 20: valN, 24: taps,
;;   28: v_hist_base (slot s is at v_hist_base + s * 320 * 2048!), 32: orig_tok_map (0=identity),
;;   36: tab_mask (4-bit mask of active sub-tables 0..3; 15=all 4), 40: active_K (popcount*128: 128..512)
;; ============================================================================
(func $compute_engram_site
  (param $ctrl i32) (param $egd i32) (param $cb2 i32) (param $tokens_base i32) (param $beam_slots i32)
  (param $is_beam i32) (param $pos0 i32) (param $J i32)
  (param $ek_out i32) (param $ev_out i32) (param $e_buf i32) (param $v_raw i32) (param $kv_tmp i32)
  (param $scr i32) (param $xq i32) (param $sx i32) (param $sumx i32)
  (local $j i32) (local $t i32) (local $slot_id i32) (local $tokp i32) (local $vhist i32)
  (local $oi i32) (local $h i32) (local $k i32) (local $ord i32) (local $tab i32) (local $ptab i32)
  (local $acc i32) (local $u i32) (local $slot i32) (local $row i32) (local $ep i32)
  (local $tp i32) (local $vp i32) (local $op i32) (local $d i32) (local $src_t i32) (local $i i32)
  (local $tpacked i32) (local $tnorms i32) (local $taps i32) (local $vh_base i32) (local $tok_map i32)
  (local $tab_mask i32) (local $active_k i32) (local $row_bytes i32)

  (local.set $tpacked  (i32.load offset=0  (local.get $egd)))
  (local.set $tnorms   (i32.load offset=4  (local.get $egd)))
  (local.set $taps     (i32.load offset=24 (local.get $egd)))
  (local.set $vh_base  (i32.load offset=28 (local.get $egd)))
  (local.set $tok_map  (i32.load offset=32 (local.get $egd)))
  (local.set $tab_mask (i32.load offset=36 (local.get $egd)))
  (local.set $active_k (i32.load offset=40 (local.get $egd)))
  (local.set $row_bytes (i32.shl (local.get $active_k) (i32.const 2)))

  (local.set $j (i32.const 0))
  (loop $jloop
    (if (local.get $is_beam)
      (then
        (local.set $slot_id (i32.load (i32.add (local.get $beam_slots) (i32.shl (local.get $j) (i32.const 2)))))
        (local.set $t (local.get $pos0))
      )
      (else
        (local.set $slot_id (i32.load (local.get $beam_slots)))
        (local.set $t (i32.add (local.get $pos0) (local.get $j)))
      )
    )
    (local.set $tokp (i32.add (local.get $tokens_base) (i32.mul (local.get $slot_id) (i32.const 1280)))) ;; 320 * 4
    (local.set $tab (i32.const 0))
    (local.set $ptab (i32.const 0))
    (local.set $oi (i32.const 0))
    (loop $oiloop
      (local.set $ord (i32.add (local.get $oi) (i32.const 2)))
      (local.set $h (i32.const 0))
      (loop $hloop
        (if (i32.and (i32.shr_u (local.get $tab_mask) (local.get $tab)) (i32.const 1))
          (then
            (local.set $ep (i32.add (local.get $e_buf) (i32.add (i32.mul (local.get $j) (local.get $row_bytes)) (i32.shl (local.get $ptab) (i32.const 9)))))
            (if (i32.lt_u (local.get $t) (i32.sub (local.get $ord) (i32.const 1)))
              (then (memory.fill (local.get $ep) (i32.const 0) (i32.const 512)))
              (else
                (local.set $acc (i32.mul (i32.const 0x9E3779B9) (i32.add (local.get $tab) (i32.const 1))))
                (local.set $k (i32.const 0))
                (loop $kloop
                  (local.set $u (i32.load (i32.add (local.get $tokp) (i32.shl (i32.sub (local.get $t) (local.get $k)) (i32.const 2)))))
                  (if (local.get $tok_map)
                    (then (local.set $u (i32.load (i32.add (local.get $tok_map) (i32.shl (local.get $u) (i32.const 2)))))))
                  (local.set $acc (i32.mul (i32.xor (local.get $acc) (local.get $u)) (i32.const 0x01000193)))
                  (local.set $k (i32.add (local.get $k) (i32.const 1)))
                  (br_if $kloop (i32.lt_u (local.get $k) (local.get $ord)))
                )
                (local.set $acc (i32.xor (local.get $acc) (i32.shr_u (local.get $acc) (i32.const 15))))
                (local.set $slot (i32.rem_u (local.get $acc) (i32.const 18432)))
                (local.set $row (i32.add (i32.mul (local.get $ptab) (i32.const 18432)) (local.get $slot)))
                (call $dequant_cq2_group128
                  (i32.add (local.get $tpacked) (i32.shl (local.get $row) (i32.const 5)))
                  (i32.add (local.get $tnorms)  (i32.shl (local.get $row) (i32.const 1)))
                  (local.get $cb2) (local.get $ep))
              )
            )
            (local.set $ptab (i32.add (local.get $ptab) (i32.const 1)))
          )
        )
        (local.set $tab (i32.add (local.get $tab) (i32.const 1)))
        (local.set $h (i32.add (local.get $h) (i32.const 1)))
        (br_if $hloop (i32.lt_u (local.get $h) (i32.const 2)))
      )
      (local.set $oi (i32.add (local.get $oi) (i32.const 1)))
      (br_if $oiloop (i32.lt_u (local.get $oi) (i32.const 2)))
    )
    (local.set $j (i32.add (local.get $j) (i32.const 1)))
    (br_if $jloop (i32.lt_u (local.get $j) (local.get $J)))
  )

  ;; Fused [key_proj(512); value_proj(512)] with K = active_K (256/384/512!) -> 1.33x-2x faster for pruned sub-tables!
  (call $linear_dispatch (local.get $ctrl) (i32.load offset=8 (local.get $egd)) (i32.load offset=12 (local.get $egd))
    (local.get $e_buf) (local.get $kv_tmp) (local.get $scr) (local.get $xq) (local.get $sx) (local.get $sumx)
    (i32.const 1024) (local.get $J) (local.get $active_k) (i32.const 10) (i32.const 0))
  (call $split_512_512 (local.get $kv_tmp) (local.get $ek_out) (local.get $v_raw) (local.get $J))

  ;; Store v_raw into per-slot v_hist and compute 4-tap dilated causal conv (dilation=3)
  (local.set $j (i32.const 0))
  (loop $convj
    (if (local.get $is_beam)
      (then
        (local.set $slot_id (i32.load (i32.add (local.get $beam_slots) (i32.shl (local.get $j) (i32.const 2)))))
        (local.set $t (local.get $pos0))
      )
      (else
        (local.set $slot_id (i32.load (local.get $beam_slots)))
        (local.set $t (i32.add (local.get $pos0) (local.get $j)))
      )
    )
    (local.set $vhist (i32.add (local.get $vh_base) (i32.mul (local.get $slot_id) (i32.const 655360)))) ;; 320 * 2048
    (memory.copy (i32.add (local.get $vhist) (i32.shl (local.get $t) (i32.const 11)))
                 (i32.add (local.get $v_raw) (i32.shl (local.get $j) (i32.const 11))) (i32.const 2048))
    (local.set $op (i32.add (local.get $ev_out) (i32.shl (local.get $j) (i32.const 11))))
    (memory.fill (local.get $op) (i32.const 0) (i32.const 2048))
    (local.set $d (i32.const 0))
    (loop $dloop
      (local.set $src_t (i32.sub (local.get $t) (i32.mul (local.get $d) (i32.const 3))))
      (if (i32.ge_s (local.get $src_t) (i32.const 0))
        (then
          (local.set $vp (i32.add (local.get $vhist) (i32.shl (local.get $src_t) (i32.const 11))))
          (local.set $tp (i32.add (local.get $taps)  (i32.shl (local.get $d) (i32.const 11))))
          (local.set $i (i32.const 0))
          (loop $iloop
            ;;@repeat u = 0..3
            (v128.store offset=${u * 16} align=4 (i32.add (local.get $op) (local.get $i))
              (f32x4.relaxed_madd (v128.load offset=${u * 16} align=4 (i32.add (local.get $tp) (local.get $i)))
                                 (v128.load offset=${u * 16} align=4 (i32.add (local.get $vp) (local.get $i)))
                                 (v128.load offset=${u * 16} align=4 (i32.add (local.get $op) (local.get $i)))))
            ;;@endrepeat
            (local.set $i (i32.add (local.get $i) (i32.const 64)))
            (br_if $iloop (i32.lt_u (local.get $i) (i32.const 2048)))
          )
        )
      )
      (local.set $d (i32.add (local.get $d) (i32.const 1)))
      (br_if $dloop (i32.lt_u (local.get $d) (i32.const 4)))
    )
    (local.set $j (i32.add (local.get $j) (i32.const 1)))
    (br_if $convj (i32.lt_u (local.get $j) (local.get $J)))
  )
)

(func $apply_engram_gate (param $u i32) (param $ek i32) (param $ev i32) (param $J i32)
  (local $j i32) (local $i i32) (local $up i32) (local $kp i32) (local $vp i32)
  (local $su v128) (local $sk v128) (local $sd v128) (local $vu v128) (local $vk v128)
  (local $ru f32) (local $rk f32) (local $alpha f32) (local $va v128)
  (local.set $j (i32.const 0))
  (loop $jloop
    (local.set $up (i32.add (local.get $u)  (i32.shl (local.get $j) (i32.const 11))))
    (local.set $kp (i32.add (local.get $ek) (i32.shl (local.get $j) (i32.const 11))))
    (local.set $vp (i32.add (local.get $ev) (i32.shl (local.get $j) (i32.const 11))))
    (local.set $su (v128.const f32x4 0 0 0 0)) (local.set $sk (v128.const f32x4 0 0 0 0)) (local.set $sd (v128.const f32x4 0 0 0 0))
    (local.set $i (i32.const 0))
    (loop $sloop
      (local.set $vu (v128.load align=4 (i32.add (local.get $up) (local.get $i))))
      (local.set $vk (v128.load align=4 (i32.add (local.get $kp) (local.get $i))))
      (local.set $su (f32x4.relaxed_madd (local.get $vu) (local.get $vu) (local.get $su)))
      (local.set $sk (f32x4.relaxed_madd (local.get $vk) (local.get $vk) (local.get $sk)))
      (local.set $sd (f32x4.relaxed_madd (local.get $vu) (local.get $vk) (local.get $sd)))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $sloop (i32.lt_u (local.get $i) (i32.const 2048)))
    )
    (local.set $ru (f32.sqrt (f32.add (f32.mul (call $hsum_f32x4 (local.get $su)) (f32.const 0.001953125)) (f32.const 1e-6))))
    (local.set $rk (f32.sqrt (f32.add (f32.mul (call $hsum_f32x4 (local.get $sk)) (f32.const 0.001953125)) (f32.const 1e-6))))
    (local.set $alpha (call $sigmoid_f32 (f32.div (call $hsum_f32x4 (local.get $sd))
      (f32.mul (f32.mul (local.get $ru) (local.get $rk)) (f32.const 22.627416997969522)))))
    (local.set $va (f32x4.splat (local.get $alpha)))
    (local.set $i (i32.const 0))
    (loop $aloop
      (v128.store align=4 (i32.add (local.get $up) (local.get $i))
        (f32x4.relaxed_madd (local.get $va) (v128.load align=4 (i32.add (local.get $vp) (local.get $i)))
                           (v128.load align=4 (i32.add (local.get $up) (local.get $i)))))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $aloop (i32.lt_u (local.get $i) (i32.const 2048)))
    )
    (local.set $j (i32.add (local.get $j) (i32.const 1)))
    (br_if $jloop (i32.lt_u (local.get $j) (local.get $J)))
  )
)

;; 3-tap causal conv supporting BOTH sequential J tokens (is_beam=0) AND B beams at pos0 (is_beam=1)!
;; hist_stride_per_slot = 320 * D * 4 bytes
(func $qkv_3tap_causal
  (param $raw i32) (param $hist_base i32) (param $taps i32) (param $out i32)
  (param $beam_slots i32) (param $is_beam i32) (param $pos0 i32) (param $J i32) (param $D i32)
  (local $j i32) (local $t i32) (local $slot_id i32) (local $hist i32)
  (local $d4 i32) (local $slot_bytes i32) (local $i i32) (local $tp0 i32) (local $tp1 i32) (local $tp2 i32)
  (local $hp0 i32) (local $hp1 i32) (local $hp2 i32) (local $op i32) (local $acc v128)
  (local.set $d4 (i32.shl (local.get $D) (i32.const 2)))
  (local.set $slot_bytes (i32.mul (local.get $d4) (i32.const 320)))
  (local.set $tp0 (local.get $taps))
  (local.set $tp1 (i32.add (local.get $taps) (local.get $d4)))
  (local.set $tp2 (i32.add (local.get $tp1) (local.get $d4)))

  (local.set $j (i32.const 0))
  (loop $jloop
    (if (local.get $is_beam)
      (then
        (local.set $slot_id (i32.load (i32.add (local.get $beam_slots) (i32.shl (local.get $j) (i32.const 2)))))
        (local.set $t (local.get $pos0))
      )
      (else
        (local.set $slot_id (i32.load (local.get $beam_slots)))
        (local.set $t (i32.add (local.get $pos0) (local.get $j)))
      )
    )
    (local.set $hist (i32.add (local.get $hist_base) (i32.mul (local.get $slot_id) (local.get $slot_bytes))))
    (local.set $hp0 (i32.add (local.get $hist) (i32.mul (local.get $t) (local.get $d4))))
    (memory.copy (local.get $hp0) (i32.add (local.get $raw) (i32.mul (local.get $j) (local.get $d4))) (local.get $d4))
    (local.set $op (i32.add (local.get $out) (i32.mul (local.get $j) (local.get $d4))))
    (local.set $hp1 (i32.sub (local.get $hp0) (local.get $d4)))
    (local.set $hp2 (i32.sub (local.get $hp1) (local.get $d4)))

    (local.set $i (i32.const 0))
    (loop $iloop
      (local.set $acc (f32x4.mul (v128.load align=4 (i32.add (local.get $tp0) (local.get $i)))
                                 (v128.load align=4 (i32.add (local.get $hp0) (local.get $i)))))
      (if (i32.ge_u (local.get $t) (i32.const 1))
        (then (local.set $acc (f32x4.relaxed_madd (v128.load align=4 (i32.add (local.get $tp1) (local.get $i)))
                                                  (v128.load align=4 (i32.add (local.get $hp1) (local.get $i))) (local.get $acc)))))
      (if (i32.ge_u (local.get $t) (i32.const 2))
        (then (local.set $acc (f32x4.relaxed_madd (v128.load align=4 (i32.add (local.get $tp2) (local.get $i)))
                                                  (v128.load align=4 (i32.add (local.get $hp2) (local.get $i))) (local.get $acc)))))
      (v128.store align=4 (i32.add (local.get $op) (local.get $i)) (local.get $acc))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $iloop (i32.lt_u (local.get $i) (local.get $d4)))
    )
    (local.set $j (i32.add (local.get $j) (i32.const 1)))
    (br_if $jloop (i32.lt_u (local.get $j) (local.get $J)))
  )
)

;; Causal GQA Self-Attention supporting BOTH sequential J tokens AND B independent beam slots!
(func $dec_self_gqa
  (param $Q i32) (param $Kc_base i32) (param $Vc_base i32) (param $Out i32) (param $scores i32)
  (param $beam_slots i32) (param $is_beam i32) (param $pos0 i32) (param $J i32)
  (local $j i32) (local $t i32) (local $len i32) (local $slot_id i32) (local $Kc i32) (local $Vc i32)
  (local $h i32) (local $kvh i32) (local $s i32)
  (local $qp i32) (local $kp i32) (local $vp i32) (local $op i32)
  (local $d0 v128) (local $d1 v128) (local $d2 v128) (local $sw v128)
  (local $o0 v128) (local $o1 v128) (local $o2 v128) (local $o3 v128)
  (local $o4 v128) (local $o5 v128) (local $o6 v128) (local $o7 v128)

  (local.set $j (i32.const 0))
  (loop $jloop
    (if (local.get $is_beam)
      (then
        (local.set $slot_id (i32.load (i32.add (local.get $beam_slots) (i32.shl (local.get $j) (i32.const 2)))))
        (local.set $t (local.get $pos0))
      )
      (else
        (local.set $slot_id (i32.load (local.get $beam_slots)))
        (local.set $t (i32.add (local.get $pos0) (local.get $j)))
      )
    )
    (local.set $Kc (i32.add (local.get $Kc_base) (i32.mul (local.get $slot_id) (i32.const 122880)))) ;; 320 * 384
    (local.set $Vc (i32.add (local.get $Vc_base) (i32.mul (local.get $slot_id) (i32.const 163840)))) ;; 320 * 512
    (local.set $len (i32.add (local.get $t) (i32.const 1)))
    (local.set $h (i32.const 0))
    (loop $hloop
      (local.set $kvh (i32.shr_u (local.get $h) (i32.const 2)))
      (local.set $qp (i32.add (local.get $Q) (i32.add (i32.mul (local.get $j) (i32.const 1536)) (i32.mul (local.get $h) (i32.const 192)))))
      (local.set $s (i32.const 0))
      (loop $sloop
        (local.set $kp (i32.add (local.get $Kc) (i32.add (i32.mul (local.get $s) (i32.const 384)) (i32.mul (local.get $kvh) (i32.const 192)))))
        (local.set $d0 (v128.const f32x4 0 0 0 0)) (local.set $d1 (v128.const f32x4 0 0 0 0)) (local.set $d2 (v128.const f32x4 0 0 0 0))
        ;;@repeat u = 0..3
        (local.set $d0 (f32x4.relaxed_madd (v128.load offset=${u * 16}       align=4 (local.get $qp)) (v128.load offset=${u * 16}       align=4 (local.get $kp)) (local.get $d0)))
        (local.set $d1 (f32x4.relaxed_madd (v128.load offset=${64 + u * 16}  align=4 (local.get $qp)) (v128.load offset=${64 + u * 16}  align=4 (local.get $kp)) (local.get $d1)))
        (local.set $d2 (f32x4.relaxed_madd (v128.load offset=${128 + u * 16} align=4 (local.get $qp)) (v128.load offset=${128 + u * 16} align=4 (local.get $kp)) (local.get $d2)))
        ;;@endrepeat
        (f32.store (i32.add (local.get $scores) (i32.shl (local.get $s) (i32.const 2)))
          (f32.mul (call $hsum_f32x4 (f32x4.add (f32x4.add (local.get $d0) (local.get $d1)) (local.get $d2))) (f32.const 0.14433756729740643)))
        (local.set $s (i32.add (local.get $s) (i32.const 1)))
        (br_if $sloop (i32.lt_u (local.get $s) (local.get $len)))
      )
      (call $softmax_inplace (local.get $scores) (local.get $len))
      (local.set $op (i32.add (local.get $Out) (i32.add (i32.shl (local.get $j) (i32.const 11)) (i32.shl (local.get $h) (i32.const 8)))))
      (local.set $o0 (v128.const f32x4 0 0 0 0)) (local.set $o1 (v128.const f32x4 0 0 0 0))
      (local.set $o2 (v128.const f32x4 0 0 0 0)) (local.set $o3 (v128.const f32x4 0 0 0 0))
      (local.set $o4 (v128.const f32x4 0 0 0 0)) (local.set $o5 (v128.const f32x4 0 0 0 0))
      (local.set $o6 (v128.const f32x4 0 0 0 0)) (local.set $o7 (v128.const f32x4 0 0 0 0))
      (local.set $s (i32.const 0))
      (loop $v0
        (local.set $sw (f32x4.splat (f32.load (i32.add (local.get $scores) (i32.shl (local.get $s) (i32.const 2))))))
        (local.set $vp (i32.add (local.get $Vc) (i32.add (i32.shl (local.get $s) (i32.const 9)) (i32.shl (local.get $kvh) (i32.const 8)))))
        ;;@repeat u = 0..7
        (local.set $o${u} (f32x4.relaxed_madd (local.get $sw) (v128.load offset=${u * 16} align=4 (local.get $vp)) (local.get $o${u})))
        ;;@endrepeat
        (local.set $s (i32.add (local.get $s) (i32.const 1)))
        (br_if $v0 (i32.lt_u (local.get $s) (local.get $len)))
      )
      ;;@repeat u = 0..7
      (v128.store offset=${u * 16} align=4 (local.get $op) (local.get $o${u}))
      ;;@endrepeat
      (local.set $o0 (v128.const f32x4 0 0 0 0)) (local.set $o1 (v128.const f32x4 0 0 0 0))
      (local.set $o2 (v128.const f32x4 0 0 0 0)) (local.set $o3 (v128.const f32x4 0 0 0 0))
      (local.set $o4 (v128.const f32x4 0 0 0 0)) (local.set $o5 (v128.const f32x4 0 0 0 0))
      (local.set $o6 (v128.const f32x4 0 0 0 0)) (local.set $o7 (v128.const f32x4 0 0 0 0))
      (local.set $s (i32.const 0))
      (loop $v1
        (local.set $sw (f32x4.splat (f32.load (i32.add (local.get $scores) (i32.shl (local.get $s) (i32.const 2))))))
        (local.set $vp (i32.add (local.get $Vc) (i32.add (i32.shl (local.get $s) (i32.const 9)) (i32.shl (local.get $kvh) (i32.const 8)))))
        ;;@repeat u = 0..7
        (local.set $o${u} (f32x4.relaxed_madd (local.get $sw) (v128.load offset=${128 + u * 16} align=4 (local.get $vp)) (local.get $o${u})))
        ;;@endrepeat
        (local.set $s (i32.add (local.get $s) (i32.const 1)))
        (br_if $v1 (i32.lt_u (local.get $s) (local.get $len)))
      )
      ;;@repeat u = 0..7
      (v128.store offset=${128 + u * 16} align=4 (local.get $op) (local.get $o${u}))
      ;;@endrepeat
      (local.set $h (i32.add (local.get $h) (i32.const 1)))
      (br_if $hloop (i32.lt_u (local.get $h) (i32.const 8)))
    )
    (local.set $j (i32.add (local.get $j) (i32.const 1)))
    (br_if $jloop (i32.lt_u (local.get $j) (local.get $J)))
  )
)

;; Cross-Attention for head range [h_start .. h_end) (parallelized across 8 heads!)
;; V3 Upgrade: Head-major contiguous CK [8, T_enc, 48] & CV [8, T_enc, 64] (zero 2KB L1 cache-set aliasing!)
;; + 2x-unrolled Q.K dot product (halves Q loads and doubles FMA ILP!).
(func $dec_cross_attn_heads
  (param $Q i32) (param $CK i32) (param $CV i32) (param $Out i32) (param $scores i32)
  (param $xattn_out i32) (param $J i32) (param $T_enc i32) (param $h_start i32) (param $h_end i32)
  (local $j i32) (local $h i32) (local $s i32) (local $t_even i32)
  (local $qp i32) (local $ck_h i32) (local $cv_h i32) (local $kp i32) (local $vp i32) (local $op i32)
  (local $ck_hstride i32) (local $cv_hstride i32)
  (local $d0 v128) (local $d1 v128) (local $d2 v128)
  (local $e0 v128) (local $e1 v128) (local $e2 v128) (local $vq v128) (local $sw v128)
  (local $o0 v128) (local $o1 v128) (local $o2 v128) (local $o3 v128)
  (local $o4 v128) (local $o5 v128) (local $o6 v128) (local $o7 v128)

  (local.set $ck_hstride (i32.mul (local.get $T_enc) (i32.const 192)))
  (local.set $cv_hstride (i32.shl (local.get $T_enc) (i32.const 8)))
  (local.set $t_even (i32.and (local.get $T_enc) (i32.const -2)))

  (local.set $j (i32.const 0))
  (loop $jloop
    (local.set $h (local.get $h_start))
    (block $hdone
      (loop $hloop
        (br_if $hdone (i32.ge_u (local.get $h) (local.get $h_end)))
        (local.set $qp (i32.add (local.get $Q) (i32.add (i32.mul (local.get $j) (i32.const 1536)) (i32.mul (local.get $h) (i32.const 192)))))
        (local.set $ck_h (i32.add (local.get $CK) (i32.mul (local.get $h) (local.get $ck_hstride))))
        (local.set $cv_h (i32.add (local.get $CV) (i32.mul (local.get $h) (local.get $cv_hstride))))
        (local.set $kp (local.get $ck_h))
        (local.set $s (i32.const 0))
        (block $s2done
          (loop $s2loop
            (br_if $s2done (i32.ge_u (local.get $s) (local.get $t_even)))
            (local.set $d0 (v128.const f32x4 0 0 0 0)) (local.set $d1 (v128.const f32x4 0 0 0 0)) (local.set $d2 (v128.const f32x4 0 0 0 0))
            (local.set $e0 (v128.const f32x4 0 0 0 0)) (local.set $e1 (v128.const f32x4 0 0 0 0)) (local.set $e2 (v128.const f32x4 0 0 0 0))
            ;;@repeat u = 0..3
            (local.set $vq (v128.load offset=${u * 16} align=4 (local.get $qp)))
            (local.set $d0 (f32x4.relaxed_madd (local.get $vq) (v128.load offset=${u * 16} align=4 (local.get $kp)) (local.get $d0)))
            (local.set $e0 (f32x4.relaxed_madd (local.get $vq) (v128.load offset=${192 + u * 16} align=4 (local.get $kp)) (local.get $e0)))
            (local.set $vq (v128.load offset=${64 + u * 16} align=4 (local.get $qp)))
            (local.set $d1 (f32x4.relaxed_madd (local.get $vq) (v128.load offset=${64 + u * 16} align=4 (local.get $kp)) (local.get $d1)))
            (local.set $e1 (f32x4.relaxed_madd (local.get $vq) (v128.load offset=${256 + u * 16} align=4 (local.get $kp)) (local.get $e1)))
            (local.set $vq (v128.load offset=${128 + u * 16} align=4 (local.get $qp)))
            (local.set $d2 (f32x4.relaxed_madd (local.get $vq) (v128.load offset=${128 + u * 16} align=4 (local.get $kp)) (local.get $d2)))
            (local.set $e2 (f32x4.relaxed_madd (local.get $vq) (v128.load offset=${320 + u * 16} align=4 (local.get $kp)) (local.get $e2)))
            ;;@endrepeat
            (f32.store offset=0 (i32.add (local.get $scores) (i32.shl (local.get $s) (i32.const 2)))
              (f32.mul (call $hsum_f32x4 (f32x4.add (f32x4.add (local.get $d0) (local.get $d1)) (local.get $d2))) (f32.const 0.14433756729740643)))
            (f32.store offset=4 (i32.add (local.get $scores) (i32.shl (local.get $s) (i32.const 2)))
              (f32.mul (call $hsum_f32x4 (f32x4.add (f32x4.add (local.get $e0) (local.get $e1)) (local.get $e2))) (f32.const 0.14433756729740643)))
            (local.set $kp (i32.add (local.get $kp) (i32.const 384)))
            (local.set $s (i32.add (local.get $s) (i32.const 2)))
            (br $s2loop)
          )
        )
        (if (i32.lt_u (local.get $s) (local.get $T_enc))
          (then
            (local.set $d0 (v128.const f32x4 0 0 0 0)) (local.set $d1 (v128.const f32x4 0 0 0 0)) (local.set $d2 (v128.const f32x4 0 0 0 0))
            ;;@repeat u = 0..3
            (local.set $d0 (f32x4.relaxed_madd (v128.load offset=${u * 16}       align=4 (local.get $qp)) (v128.load offset=${u * 16}       align=4 (local.get $kp)) (local.get $d0)))
            (local.set $d1 (f32x4.relaxed_madd (v128.load offset=${64 + u * 16}  align=4 (local.get $qp)) (v128.load offset=${64 + u * 16}  align=4 (local.get $kp)) (local.get $d1)))
            (local.set $d2 (f32x4.relaxed_madd (v128.load offset=${128 + u * 16} align=4 (local.get $qp)) (v128.load offset=${128 + u * 16} align=4 (local.get $kp)) (local.get $d2)))
            ;;@endrepeat
            (f32.store (i32.add (local.get $scores) (i32.shl (local.get $s) (i32.const 2)))
              (f32.mul (call $hsum_f32x4 (f32x4.add (f32x4.add (local.get $d0) (local.get $d1)) (local.get $d2))) (f32.const 0.14433756729740643)))
          )
        )
        (call $softmax_inplace (local.get $scores) (local.get $T_enc))
        (if (local.get $xattn_out)
          (then
            (memory.copy
              (i32.add (local.get $xattn_out) (i32.shl (i32.mul (i32.add (i32.shl (local.get $j) (i32.const 3)) (local.get $h)) (local.get $T_enc)) (i32.const 2)))
              (local.get $scores) (i32.shl (local.get $T_enc) (i32.const 2)))
          )
        )
        (local.set $op (i32.add (local.get $Out) (i32.add (i32.shl (local.get $j) (i32.const 11)) (i32.shl (local.get $h) (i32.const 8)))))
        (local.set $o0 (v128.const f32x4 0 0 0 0)) (local.set $o1 (v128.const f32x4 0 0 0 0))
        (local.set $o2 (v128.const f32x4 0 0 0 0)) (local.set $o3 (v128.const f32x4 0 0 0 0))
        (local.set $o4 (v128.const f32x4 0 0 0 0)) (local.set $o5 (v128.const f32x4 0 0 0 0))
        (local.set $o6 (v128.const f32x4 0 0 0 0)) (local.set $o7 (v128.const f32x4 0 0 0 0))
        (local.set $vp (local.get $cv_h))
        (local.set $s (i32.const 0))
        (loop $v0
          (local.set $sw (f32x4.splat (f32.load (i32.add (local.get $scores) (i32.shl (local.get $s) (i32.const 2))))))
          ;;@repeat u = 0..7
          (local.set $o${u} (f32x4.relaxed_madd (local.get $sw) (v128.load offset=${u * 16} align=4 (local.get $vp)) (local.get $o${u})))
          ;;@endrepeat
          (local.set $vp (i32.add (local.get $vp) (i32.const 256)))
          (local.set $s (i32.add (local.get $s) (i32.const 1)))
          (br_if $v0 (i32.lt_u (local.get $s) (local.get $T_enc)))
        )
        ;;@repeat u = 0..7
        (v128.store offset=${u * 16} align=4 (local.get $op) (local.get $o${u}))
        ;;@endrepeat
        (local.set $o0 (v128.const f32x4 0 0 0 0)) (local.set $o1 (v128.const f32x4 0 0 0 0))
        (local.set $o2 (v128.const f32x4 0 0 0 0)) (local.set $o3 (v128.const f32x4 0 0 0 0))
        (local.set $o4 (v128.const f32x4 0 0 0 0)) (local.set $o5 (v128.const f32x4 0 0 0 0))
        (local.set $o6 (v128.const f32x4 0 0 0 0)) (local.set $o7 (v128.const f32x4 0 0 0 0))
        (local.set $vp (local.get $cv_h))
        (local.set $s (i32.const 0))
        (loop $v1
          (local.set $sw (f32x4.splat (f32.load (i32.add (local.get $scores) (i32.shl (local.get $s) (i32.const 2))))))
          ;;@repeat u = 0..7
          (local.set $o${u} (f32x4.relaxed_madd (local.get $sw) (v128.load offset=${128 + u * 16} align=4 (local.get $vp)) (local.get $o${u})))
          ;;@endrepeat
          (local.set $vp (i32.add (local.get $vp) (i32.const 256)))
          (local.set $s (i32.add (local.get $s) (i32.const 1)))
          (br_if $v1 (i32.lt_u (local.get $s) (local.get $T_enc)))
        )
        ;;@repeat u = 0..7
        (v128.store offset=${128 + u * 16} align=4 (local.get $op) (local.get $o${u}))
        ;;@endrepeat
        (local.set $h (i32.add (local.get $h) (i32.const 1)))
        (br $hloop)
      )
    )
    (local.set $j (i32.add (local.get $j) (i32.const 1)))
    (br_if $jloop (i32.lt_u (local.get $j) (local.get $J)))
  )
)

;; Ultra-fast in-WASM beam slot copy (copies ONLY `len` active steps of KV/hist/engram/tokens! ~1-2 us!)
(func (export "copy_beam_slot")
  (param $dd i32) (param $tokens_base i32) (param $src_slot i32) (param $dst_slot i32) (param $len i32) (param $num_layers i32)
  (local $l i32) (local $ld i32) (local $eg i32) (local $b i32)
  (if (i32.eq (local.get $src_slot) (local.get $dst_slot)) (then (return)))
  ;; Copy tokens
  (memory.copy (i32.add (local.get $tokens_base) (i32.mul (local.get $dst_slot) (i32.const 1280)))
               (i32.add (local.get $tokens_base) (i32.mul (local.get $src_slot) (i32.const 1280)))
               (i32.shl (local.get $len) (i32.const 2)))
  ;; Copy per-layer caches (only last 3 steps of q/k/v_hist needed, and `len` steps of self_kc/self_vc!)
  (local.set $l (i32.const 0))
  (loop $lloop
    (local.set $ld (i32.load (i32.add (local.get $dd) (i32.shl (local.get $l) (i32.const 2)))))
    ;; q_hist (stride 320*1536 = 491520), copy `len` * 1536? Even faster: only copy [max(0,len-2)..len)!
    (local.set $b (select (i32.sub (local.get $len) (i32.const 2)) (i32.const 0) (i32.gt_u (local.get $len) (i32.const 2))))
    (memory.copy (i32.add (i32.add (i32.load offset=124 (local.get $ld)) (i32.mul (local.get $dst_slot) (i32.const 491520))) (i32.mul (local.get $b) (i32.const 1536)))
                 (i32.add (i32.add (i32.load offset=124 (local.get $ld)) (i32.mul (local.get $src_slot) (i32.const 491520))) (i32.mul (local.get $b) (i32.const 1536)))
                 (i32.mul (i32.sub (local.get $len) (local.get $b)) (i32.const 1536)))
    (memory.copy (i32.add (i32.add (i32.load offset=128 (local.get $ld)) (i32.mul (local.get $dst_slot) (i32.const 122880))) (i32.mul (local.get $b) (i32.const 384)))
                 (i32.add (i32.add (i32.load offset=128 (local.get $ld)) (i32.mul (local.get $src_slot) (i32.const 122880))) (i32.mul (local.get $b) (i32.const 384)))
                 (i32.mul (i32.sub (local.get $len) (local.get $b)) (i32.const 384)))
    (memory.copy (i32.add (i32.add (i32.load offset=132 (local.get $ld)) (i32.mul (local.get $dst_slot) (i32.const 163840))) (i32.shl (local.get $b) (i32.const 9)))
                 (i32.add (i32.add (i32.load offset=132 (local.get $ld)) (i32.mul (local.get $src_slot) (i32.const 163840))) (i32.shl (local.get $b) (i32.const 9)))
                 (i32.shl (i32.sub (local.get $len) (local.get $b)) (i32.const 9)))
    ;; self_kc & self_vc: copy 0..len
    (memory.copy (i32.add (i32.load offset=136 (local.get $ld)) (i32.mul (local.get $dst_slot) (i32.const 122880)))
                 (i32.add (i32.load offset=136 (local.get $ld)) (i32.mul (local.get $src_slot) (i32.const 122880)))
                 (i32.mul (local.get $len) (i32.const 384)))
    (memory.copy (i32.add (i32.load offset=140 (local.get $ld)) (i32.mul (local.get $dst_slot) (i32.const 163840)))
                 (i32.add (i32.load offset=140 (local.get $ld)) (i32.mul (local.get $src_slot) (i32.const 163840)))
                 (i32.shl (local.get $len) (i32.const 9)))
    (local.set $l (i32.add (local.get $l) (i32.const 1)))
    (br_if $lloop (i32.lt_u (local.get $l) (local.get $num_layers)))
  )
  ;; Copy engram v_hist (only last 9 steps needed for dilation=3, 4-tap conv; skip dropped sites!)
  (local.set $b (select (i32.sub (local.get $len) (i32.const 9)) (i32.const 0) (i32.gt_u (local.get $len) (i32.const 9))))
  ;;@repeat s = 0..1
  (local.set $eg (i32.load offset=${80 + s * 4} (local.get $dd)))
  (if (local.get $eg)
    (then
      (local.set $eg (i32.load offset=28 (local.get $eg)))
      (memory.copy (i32.add (i32.add (local.get $eg) (i32.mul (local.get $dst_slot) (i32.const 655360))) (i32.shl (local.get $b) (i32.const 11)))
                   (i32.add (i32.add (local.get $eg) (i32.mul (local.get $src_slot) (i32.const 655360))) (i32.shl (local.get $b) (i32.const 11)))
                   (i32.shl (i32.sub (local.get $len) (local.get $b)) (i32.const 11)))
    )
  )
  ;;@endrepeat
)

;; ============================================================================
;; Unified Decoder Forward Step (Sequential J tokens OR Batched B Beams!)
;; ============================================================================
(func $run_decoder_step (export "run_decoder_step")
  (param $ctrl i32) (param $tokens_base i32) (param $beam_slots i32) (param $is_beam i32)
  (param $pos0 i32) (param $J i32) (param $T_enc i32)
  (param $dd i32) (param $ws i32) (param $ck_all i32) (param $cv_all i32)
  (param $layer_list i32) (param $num_layers i32) (param $use_2l_mhc i32)
  (param $logits_out i32) (param $xattn_out i32) (param $lm_mode i32)
  (local $li i32) (local $orig_l i32) (local $ld i32) (local $md i32) (local $j i32) (local $i i32)
  (local $tok i32) (local $slot_id i32) (local $es i32) (local $nbytes i32)
  (local $lanes i32) (local $u i32) (local $y i32) (local $h i32) (local $q i32) (local $k i32) (local $v i32) (local $g i32)
  (local $scr i32) (local $xq i32) (local $sx i32) (local $sumx i32)
  (local $ek0 i32) (local $ev0 i32) (local $ek1 i32) (local $ev1 i32)
  (local $vp0 i32) (local $vp1 i32) (local $ckp i32) (local $cvp i32) (local $vg v128)
  (local $emb_p i32) (local $emb_n i32) (local $cb2 i32) (local $cb4 i32)
  (local $p1 i32) (local $p2 i32) (local $rcos i32) (local $rsin i32)

  (local.set $lanes (i32.load offset=0  (local.get $ws)))
  (local.set $u     (i32.load offset=4  (local.get $ws)))
  (local.set $y     (i32.load offset=8  (local.get $ws)))
  (local.set $h     (i32.load offset=12 (local.get $ws)))
  (local.set $q     (i32.load offset=16 (local.get $ws)))
  (local.set $k     (i32.load offset=20 (local.get $ws)))
  (local.set $v     (i32.load offset=24 (local.get $ws)))
  (local.set $g     (i32.load offset=28 (local.get $ws)))
  (local.set $scr   (i32.load offset=48 (local.get $ws)))
  (local.set $xq    (i32.load offset=52 (local.get $ws)))
  (local.set $sx    (i32.load offset=56 (local.get $ws)))
  (local.set $sumx  (i32.load offset=60 (local.get $ws)))
  (local.set $ek0   (i32.load offset=64 (local.get $ws)))
  (local.set $ev0   (i32.load offset=68 (local.get $ws)))
  (local.set $ek1   (i32.load offset=72 (local.get $ws)))
  (local.set $ev1   (i32.load offset=76 (local.get $ws)))
  (local.set $p1    (i32.load offset=36 (local.get $dd)))
  (local.set $p2    (i32.load offset=40 (local.get $dd)))
  (local.set $rcos  (i32.load offset=44 (local.get $dd)))
  (local.set $rsin  (i32.load offset=48 (local.get $dd)))
  (local.set $emb_p (i32.load offset=52 (local.get $dd)))
  (local.set $emb_n (i32.load offset=56 (local.get $dd)))
  (local.set $cb2   (i32.load offset=72 (local.get $dd)))
  (local.set $cb4   (i32.load offset=76 (local.get $dd)))
  (local.set $nbytes (i32.shl (local.get $J) (i32.const 11)))

  ;; 1. Lookup input embeddings & broadcast to 4 mHC lanes
  (local.set $j (i32.const 0))
  (loop $emb_loop
    (if (local.get $is_beam)
      (then
        (local.set $slot_id (i32.load (i32.add (local.get $beam_slots) (i32.shl (local.get $j) (i32.const 2)))))
        (local.set $tok (i32.load (i32.add (i32.add (local.get $tokens_base) (i32.mul (local.get $slot_id) (i32.const 1280)))
                                           (i32.shl (local.get $pos0) (i32.const 2)))))
      )
      (else
        (local.set $slot_id (i32.load (local.get $beam_slots)))
        (local.set $tok (i32.load (i32.add (i32.add (local.get $tokens_base) (i32.mul (local.get $slot_id) (i32.const 1280)))
                                           (i32.shl (i32.add (local.get $pos0) (local.get $j)) (i32.const 2)))))
      )
    )
    (local.set $vp0 (i32.add (local.get $h) (i32.shl (local.get $j) (i32.const 11))))
    (call $dequant_emb_cq4_row
      (i32.add (local.get $emb_p) (i32.shl (local.get $tok) (i32.const 8)))
      (i32.add (local.get $emb_n) (i32.shl (local.get $tok) (i32.const 3)))
      (local.get $cb4) (local.get $vp0))
    (local.set $vp1 (i32.add (local.get $lanes) (i32.shl (local.get $j) (i32.const 13))))
    (memory.copy (local.get $vp1) (local.get $vp0) (i32.const 2048))
    (memory.copy (i32.add (local.get $vp1) (i32.const 2048)) (local.get $vp0) (i32.const 2048))
    (memory.copy (i32.add (local.get $vp1) (i32.const 4096)) (local.get $vp0) (i32.const 2048))
    (memory.copy (i32.add (local.get $vp1) (i32.const 6144)) (local.get $vp0) (i32.const 2048))
    (local.set $j (i32.add (local.get $j) (i32.const 1)))
    (br_if $emb_loop (i32.lt_u (local.get $j) (local.get $J)))
  )

  ;; 2. Precompute active Engram sites (skip null descriptors for compact English-only models!)
  (if (i32.and (i32.gt_u (local.get $num_layers) (i32.const 2)) (i32.ne (i32.load offset=80 (local.get $dd)) (i32.const 0)))
    (then
      (call $compute_engram_site (local.get $ctrl) (i32.load offset=80 (local.get $dd)) (local.get $cb2)
        (local.get $tokens_base) (local.get $beam_slots) (local.get $is_beam) (local.get $pos0) (local.get $J)
        (local.get $ek0) (local.get $ev0) (local.get $u) (local.get $y) (i32.load offset=32 (local.get $ws))
        (local.get $scr) (local.get $xq) (local.get $sx) (local.get $sumx))))
  (if (i32.ne (i32.load offset=84 (local.get $dd)) (i32.const 0))
    (then
      (call $compute_engram_site (local.get $ctrl) (i32.load offset=84 (local.get $dd)) (local.get $cb2)
        (local.get $tokens_base) (local.get $beam_slots) (local.get $is_beam) (local.get $pos0) (local.get $J)
        (local.get $ek1) (local.get $ev1) (local.get $u) (local.get $y) (i32.load offset=32 (local.get $ws))
        (local.get $scr) (local.get $xq) (local.get $sx) (local.get $sumx))))

  ;; 3. Decoder layers
  (local.set $li (i32.const 0))
  (loop $lloop
    (local.set $orig_l (i32.load (i32.add (local.get $layer_list) (i32.shl (local.get $li) (i32.const 2)))))
    (local.set $ld (i32.load (i32.add (local.get $dd) (i32.shl (local.get $orig_l) (i32.const 2)))))
    (local.set $md (i32.load offset=120 (local.get $ld)))
    (if (local.get $use_2l_mhc)
      (then (local.set $md (i32.load (i32.add (i32.add (local.get $dd) (i32.const 88)) (i32.shl (local.get $li) (i32.const 2)))))))

    (call $mhc_prep (local.get $ctrl) (local.get $lanes) (local.get $md) (local.get $J)
      (local.get $u) (i32.load offset=40 (local.get $ws)) (i32.load offset=44 (local.get $ws))
      (i32.load offset=32 (local.get $ws)) (i32.load offset=36 (local.get $ws))
      (local.get $scr) (local.get $xq) (local.get $sx) (local.get $sumx))
    (memory.copy (local.get $y) (local.get $u) (local.get $nbytes))

    (local.set $es (i32.load offset=144 (local.get $ld)))
    (if (i32.eq (local.get $es) (i32.const 0))
      (then (call $apply_engram_gate (local.get $y) (local.get $ek0) (local.get $ev0) (local.get $J))))
    (if (i32.eq (local.get $es) (i32.const 1))
      (then (call $apply_engram_gate (local.get $y) (local.get $ek1) (local.get $ev1) (local.get $J))))

    ;; Self-Attn projections: FUSED [Q(384); K(96); V(128); G(512)] -> N=1120 (1 barrier instead of 4!)
    (call $zcrmsnorm_rows (local.get $y) (i32.load offset=0 (local.get $ld)) (local.get $h) (local.get $J) (i32.const 512))
    (call $linear_dispatch (local.get $ctrl) (i32.load offset=4 (local.get $ld)) (i32.load offset=8 (local.get $ld))
      (local.get $h) (i32.load offset=32 (local.get $ws)) (local.get $scr) (local.get $xq) (local.get $sx) (local.get $sumx)
      (i32.const 1120) (local.get $J) (i32.const 512) (i32.const 10) (i32.const 0))
    (call $split_qkvg (i32.load offset=32 (local.get $ws)) (local.get $q) (local.get $k) (local.get $v) (local.get $g) (local.get $J))

    (call $qkv_3tap_causal (local.get $q) (i32.load offset=124 (local.get $ld)) (i32.load offset=28 (local.get $ld)) (local.get $q)
      (local.get $beam_slots) (local.get $is_beam) (local.get $pos0) (local.get $J) (i32.const 384))
    (call $qkv_3tap_causal (local.get $k) (i32.load offset=128 (local.get $ld)) (i32.load offset=32 (local.get $ld)) (local.get $k)
      (local.get $beam_slots) (local.get $is_beam) (local.get $pos0) (local.get $J) (i32.const 96))
    (call $qkv_3tap_causal (local.get $v) (i32.load offset=132 (local.get $ld)) (i32.load offset=36 (local.get $ld)) (local.get $v)
      (local.get $beam_slots) (local.get $is_beam) (local.get $pos0) (local.get $J) (i32.const 128))

    (call $zcrmsnorm_rows (local.get $q) (i32.load offset=40 (local.get $ld)) (local.get $q) (i32.shl (local.get $J) (i32.const 3)) (i32.const 48))
    (call $zcrmsnorm_rows (local.get $k) (i32.load offset=44 (local.get $ld)) (local.get $k) (i32.shl (local.get $J) (i32.const 1)) (i32.const 48))

    ;; RoPE + KV Cache write
    (if (local.get $is_beam)
      (then
        (local.set $j (i32.const 0))
        (loop $brp
          (call $apply_rope_48 (i32.add (local.get $q) (i32.mul (local.get $j) (i32.const 1536))) (local.get $rcos) (local.get $rsin) (i32.const 1) (i32.const 8) (local.get $pos0))
          (call $apply_rope_48 (i32.add (local.get $k) (i32.mul (local.get $j) (i32.const 384)))  (local.get $rcos) (local.get $rsin) (i32.const 1) (i32.const 2) (local.get $pos0))
          (local.set $slot_id (i32.load (i32.add (local.get $beam_slots) (i32.shl (local.get $j) (i32.const 2)))))
          (memory.copy (i32.add (i32.add (i32.load offset=136 (local.get $ld)) (i32.mul (local.get $slot_id) (i32.const 122880))) (i32.mul (local.get $pos0) (i32.const 384)))
                       (i32.add (local.get $k) (i32.mul (local.get $j) (i32.const 384))) (i32.const 384))
          (memory.copy (i32.add (i32.add (i32.load offset=140 (local.get $ld)) (i32.mul (local.get $slot_id) (i32.const 163840))) (i32.shl (local.get $pos0) (i32.const 9)))
                       (i32.add (local.get $v) (i32.shl (local.get $j) (i32.const 9))) (i32.const 512))
          (local.set $j (i32.add (local.get $j) (i32.const 1)))
          (br_if $brp (i32.lt_u (local.get $j) (local.get $J)))
        )
      )
      (else
        (local.set $slot_id (i32.load (local.get $beam_slots)))
        (call $apply_rope_48 (local.get $q) (local.get $rcos) (local.get $rsin) (local.get $J) (i32.const 8) (local.get $pos0))
        (call $apply_rope_48 (local.get $k) (local.get $rcos) (local.get $rsin) (local.get $J) (i32.const 2) (local.get $pos0))
        (memory.copy (i32.add (i32.add (i32.load offset=136 (local.get $ld)) (i32.mul (local.get $slot_id) (i32.const 122880))) (i32.mul (local.get $pos0) (i32.const 384)))
                     (local.get $k) (i32.mul (local.get $J) (i32.const 384)))
        (memory.copy (i32.add (i32.add (i32.load offset=140 (local.get $ld)) (i32.mul (local.get $slot_id) (i32.const 163840))) (i32.shl (local.get $pos0) (i32.const 9)))
                     (local.get $v) (i32.shl (local.get $J) (i32.const 9)))
      )
    )

    (call $dec_self_gqa (local.get $q) (i32.load offset=136 (local.get $ld)) (i32.load offset=140 (local.get $ld))
      (local.get $h) (local.get $scr) (local.get $beam_slots) (local.get $is_beam) (local.get $pos0) (local.get $J))
    (local.set $i (i32.const 0))
    (loop $sgmul
      (v128.store align=4 (i32.add (local.get $h) (local.get $i))
        (f32x4.mul (v128.load align=4 (i32.add (local.get $h) (local.get $i)))
                   (call $sigmoid4_f32 (v128.load align=4 (i32.add (local.get $g) (local.get $i))))))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $sgmul (i32.lt_u (local.get $i) (local.get $nbytes)))
    )
    (call $linear_dispatch (local.get $ctrl) (i32.load offset=56 (local.get $ld)) (i32.load offset=60 (local.get $ld))
      (local.get $h) (local.get $g) (local.get $scr) (local.get $xq) (local.get $sx) (local.get $sumx)
      (i32.const 512) (local.get $J) (i32.const 512) (i32.const 10) (i32.const 0))
    (call $zcrmsnorm_rows (local.get $g) (i32.load offset=64 (local.get $ld)) (local.get $h) (local.get $J) (i32.const 512))
    (local.set $vg (f32x4.splat (f32.load offset=68 (local.get $ld))))
    (local.set $i (i32.const 0))
    (loop $sadd
      (v128.store align=4 (i32.add (local.get $y) (local.get $i))
        (f32x4.relaxed_madd (local.get $vg) (v128.load align=4 (i32.add (local.get $h) (local.get $i)))
                           (v128.load align=4 (i32.add (local.get $y) (local.get $i)))))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $sadd (i32.lt_u (local.get $i) (local.get $nbytes)))
    )

    ;; Cross-Attention: FUSED [CQ(384); CG(512)] -> N=896 (1 barrier instead of 2!)
    (call $zcrmsnorm_rows (local.get $y) (i32.load offset=72 (local.get $ld)) (local.get $h) (local.get $J) (i32.const 512))
    (call $linear_dispatch (local.get $ctrl) (i32.load offset=76 (local.get $ld)) (i32.load offset=80 (local.get $ld))
      (local.get $h) (i32.load offset=32 (local.get $ws)) (local.get $scr) (local.get $xq) (local.get $sx) (local.get $sumx)
      (i32.const 896) (local.get $J) (i32.const 512) (i32.const 10) (i32.const 0))
    (call $split_cqg (i32.load offset=32 (local.get $ws)) (local.get $q) (local.get $g) (local.get $J))
    (call $zcrmsnorm_rows (local.get $q) (i32.load offset=84 (local.get $ld)) (local.get $q) (i32.shl (local.get $J) (i32.const 3)) (i32.const 48))

    (local.set $ckp (i32.add (local.get $ck_all) (i32.mul (local.get $orig_l) (i32.mul (local.get $T_enc) (i32.const 1536)))))
    (local.set $cvp (i32.add (local.get $cv_all) (i32.mul (local.get $orig_l) (i32.shl (local.get $T_enc) (i32.const 11)))))
    ;; Capture configured alignment layer (dd+96, default 4) cross-attention weights [J, 8, T_enc] for AlignAtt!
    (call $dispatch_dec_cross (local.get $ctrl) (local.get $q) (local.get $ckp) (local.get $cvp) (local.get $h) (local.get $scr)
      (select (local.get $xattn_out)
              (i32.const 0)
              (i32.and (i32.ne (local.get $xattn_out) (i32.const 0)) (i32.eq (local.get $orig_l) (i32.load offset=96 (local.get $dd)))))
      (local.get $J) (local.get $T_enc))

    (local.set $i (i32.const 0))
    (loop $cgmul
      (v128.store align=4 (i32.add (local.get $h) (local.get $i))
        (f32x4.mul (v128.load align=4 (i32.add (local.get $h) (local.get $i)))
                   (call $sigmoid4_f32 (v128.load align=4 (i32.add (local.get $g) (local.get $i))))))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $cgmul (i32.lt_u (local.get $i) (local.get $nbytes)))
    )
    (call $linear_dispatch (local.get $ctrl) (i32.load offset=96 (local.get $ld)) (i32.load offset=100 (local.get $ld))
      (local.get $h) (local.get $g) (local.get $scr) (local.get $xq) (local.get $sx) (local.get $sumx)
      (i32.const 512) (local.get $J) (i32.const 512) (i32.const 10) (i32.const 0))
    (call $zcrmsnorm_rows (local.get $g) (i32.load offset=104 (local.get $ld)) (local.get $h) (local.get $J) (i32.const 512))
    (local.set $vg (f32x4.splat (f32.load offset=108 (local.get $ld))))
    (local.set $i (i32.const 0))
    (loop $cadd
      (v128.store align=4 (i32.add (local.get $y) (local.get $i))
        (f32x4.relaxed_madd (local.get $vg) (v128.load align=4 (i32.add (local.get $h) (local.get $i)))
                           (v128.load align=4 (i32.add (local.get $y) (local.get $i)))))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $cadd (i32.lt_u (local.get $i) (local.get $nbytes)))
    )

    ;; HadamardMLP
    (call $zcrmsnorm_rows (local.get $y) (i32.load offset=112 (local.get $ld)) (local.get $h) (local.get $J) (i32.const 512))
    (call $dispatch_hada (local.get $ctrl) (local.get $h) (i32.load offset=116 (local.get $ld)) (local.get $p1) (local.get $p2)
      (local.get $y) (local.get $scr) (local.get $J) (f32.const 1.0))

    ;; mHC lane update
    (call $mhc_update (local.get $ctrl) (local.get $lanes) (local.get $u) (local.get $y)
      (i32.load offset=40 (local.get $ws)) (i32.load offset=44 (local.get $ws)) (local.get $J))

    (local.set $li (i32.add (local.get $li) (i32.const 1)))
    (br_if $lloop (i32.lt_u (local.get $li) (local.get $num_layers)))
  )

  ;; 4. Final norm + Tied LM Head: lm_mode=0 (SKIP!), 1 (all J), 2 (last row J-1 only!)
  (if (i32.eqz (local.get $lm_mode)) (then (return)))
  (if (i32.eq (local.get $lm_mode) (i32.const 2))
    (then
      (local.set $vp0 (i32.add (local.get $lanes) (i32.shl (i32.sub (local.get $J) (i32.const 1)) (i32.const 13))))
      (local.set $i (i32.const 0))
      (loop $mean_last
        (v128.store align=4 (i32.add (local.get $h) (local.get $i))
          (f32x4.mul (v128.const f32x4 0.25 0.25 0.25 0.25)
            (f32x4.add (f32x4.add (v128.load offset=0    align=4 (i32.add (local.get $vp0) (local.get $i)))
                                  (v128.load offset=2048 align=4 (i32.add (local.get $vp0) (local.get $i))))
                       (f32x4.add (v128.load offset=4096 align=4 (i32.add (local.get $vp0) (local.get $i)))
                                  (v128.load offset=6144 align=4 (i32.add (local.get $vp0) (local.get $i)))))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br_if $mean_last (i32.lt_u (local.get $i) (i32.const 2048)))
      )
      (call $zcrmsnorm_rows (local.get $h) (i32.load offset=32 (local.get $dd)) (local.get $y) (i32.const 1) (i32.const 512))
      (call $linear_dispatch (local.get $ctrl) (i32.load offset=60 (local.get $dd)) (i32.load offset=64 (local.get $dd))
        (local.get $y) (local.get $logits_out) (local.get $scr) (local.get $xq) (local.get $sx) (local.get $sumx)
        (i32.load offset=68 (local.get $dd)) (i32.const 1) (i32.const 512) (i32.const 64) (i32.const 0))
      (return)
    )
  )
  (local.set $j (i32.const 0))
  (loop $mean_j
    (local.set $vp0 (i32.add (local.get $lanes) (i32.shl (local.get $j) (i32.const 13))))
    (local.set $vp1 (i32.add (local.get $h) (i32.shl (local.get $j) (i32.const 11))))
    (local.set $i (i32.const 0))
    (loop $mean_i
      (v128.store align=4 (i32.add (local.get $vp1) (local.get $i))
        (f32x4.mul (v128.const f32x4 0.25 0.25 0.25 0.25)
          (f32x4.add (f32x4.add (v128.load offset=0    align=4 (i32.add (local.get $vp0) (local.get $i)))
                                (v128.load offset=2048 align=4 (i32.add (local.get $vp0) (local.get $i))))
                     (f32x4.add (v128.load offset=4096 align=4 (i32.add (local.get $vp0) (local.get $i)))
                                (v128.load offset=6144 align=4 (i32.add (local.get $vp0) (local.get $i)))))))
      (local.set $i (i32.add (local.get $i) (i32.const 16)))
      (br_if $mean_i (i32.lt_u (local.get $i) (i32.const 2048)))
    )
    (local.set $j (i32.add (local.get $j) (i32.const 1)))
    (br_if $mean_j (i32.lt_u (local.get $j) (local.get $J)))
  )
  (call $zcrmsnorm_rows (local.get $h) (i32.load offset=32 (local.get $dd)) (local.get $y) (local.get $J) (i32.const 512))
  (call $linear_dispatch (local.get $ctrl) (i32.load offset=60 (local.get $dd)) (i32.load offset=64 (local.get $dd))
    (local.get $y) (local.get $logits_out) (local.get $scr) (local.get $xq) (local.get $sx) (local.get $sumx)
    (i32.load offset=68 (local.get $dd)) (local.get $J) (i32.const 512) (i32.const 64) (i32.const 0))
)
