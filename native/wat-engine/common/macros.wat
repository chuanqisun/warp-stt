;; SPDX-License-Identifier: Apache-2.0
;; Whistle WAT Engine — Zero-Overhead Inline Macros (WABT 1.0.42 + Relaxed SIMD)

;; 4x4 transpose horizontal sum of 4 i32x4 accumulators -> lane-aligned i32x4 in a0 (clobbers a2)
;;@macro HSUM4(a0, a1, a2, a3)
(local.set ${a0} (i32x4.add
  (i8x16.shuffle 0 1 2 3 16 17 18 19 4 5 6 7 20 21 22 23 (local.get ${a0}) (local.get ${a1}))
  (i8x16.shuffle 8 9 10 11 24 25 26 27 12 13 14 15 28 29 30 31 (local.get ${a0}) (local.get ${a1}))))
(local.set ${a2} (i32x4.add
  (i8x16.shuffle 0 1 2 3 16 17 18 19 4 5 6 7 20 21 22 23 (local.get ${a2}) (local.get ${a3}))
  (i8x16.shuffle 8 9 10 11 24 25 26 27 12 13 14 15 28 29 30 31 (local.get ${a2}) (local.get ${a3}))))
(local.set ${a0} (i32x4.add
  (i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (local.get ${a0}) (local.get ${a2}))
  (i8x16.shuffle 8 9 10 11 12 13 14 15 24 25 26 27 28 29 30 31 (local.get ${a0}) (local.get ${a2}))))
;;@endmacro

;; 4x4 transpose horizontal sum of 4 f32x4 accumulators -> lane-aligned f32x4 in a0 (clobbers a2)
;;@macro HSUM4_F32(a0, a1, a2, a3)
(local.set ${a0} (f32x4.add
  (i8x16.shuffle 0 1 2 3 16 17 18 19 4 5 6 7 20 21 22 23 (local.get ${a0}) (local.get ${a1}))
  (i8x16.shuffle 8 9 10 11 24 25 26 27 12 13 14 15 28 29 30 31 (local.get ${a0}) (local.get ${a1}))))
(local.set ${a2} (f32x4.add
  (i8x16.shuffle 0 1 2 3 16 17 18 19 4 5 6 7 20 21 22 23 (local.get ${a2}) (local.get ${a3}))
  (i8x16.shuffle 8 9 10 11 24 25 26 27 12 13 14 15 28 29 30 31 (local.get ${a2}) (local.get ${a3}))))
(local.set ${a0} (f32x4.add
  (i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (local.get ${a0}) (local.get ${a2}))
  (i8x16.shuffle 8 9 10 11 12 13 14 15 24 25 26 27 28 29 30 31 (local.get ${a0}) (local.get ${a2}))))
;;@endmacro

;; Round 4 floats in memory (ptr + off) * vinv to i32x4 via IEEE-754 magic bias (+ 12582912.0)
;;@macro QUANT_ROUND4(ptr, off, vinv, dst)
(local.set ${dst}
  (i32x4.sub
    (f32x4.relaxed_madd
      (v128.load offset=${off} align=4 (local.get ${ptr}))
      (local.get ${vinv})
      (v128.const f32x4 12582912.0 12582912.0 12582912.0 12582912.0))
    (v128.const i32x4 0x4b400000 0x4b400000 0x4b400000 0x4b400000)))
;;@endmacro

;; Butterfly step on two f32x4 locals u, v using temp t: (u, v) = (u+v, u-v)
;;@macro BFLY_F32X4(u, v, t)
(local.set ${t} (f32x4.sub (local.get ${u}) (local.get ${v})))
(local.set ${u} (f32x4.add (local.get ${u}) (local.get ${v})))
(local.set ${v} (local.get ${t}))
;;@endmacro

;; In-register 4-point WHT inside a single f32x4 v (clobbers t0, t1):
;; [a, b, c, d] -> [a+b+c+d, a-b+c-d, a+b-c-d, a-b-c+d]
;;@macro WHT4_INREG(v, t0, t1)
;; Stage 0 (stride 1): t0 = [a, a, c, c], t1 = [b, -b, d, -d] -> v = [a+b, a-b, c+d, c-d]
(local.set ${t0} (i8x16.shuffle 0 1 2 3 0 1 2 3 8 9 10 11 8 9 10 11 (local.get ${v}) (local.get ${v})))
(local.set ${t1} (i8x16.shuffle 4 5 6 7 4 5 6 7 12 13 14 15 12 13 14 15 (local.get ${v}) (local.get ${v})))
(local.set ${v} (f32x4.add (local.get ${t0}) (v128.xor (local.get ${t1}) (v128.const i32x4 0 0x80000000 0 0x80000000))))
;; Stage 1 (stride 2): t0 = [x0, x1, x0, x1], t1 = [x2, x3, -x2, -x3]
(local.set ${t0} (i8x16.shuffle 0 1 2 3 4 5 6 7 0 1 2 3 4 5 6 7 (local.get ${v}) (local.get ${v})))
(local.set ${t1} (i8x16.shuffle 8 9 10 11 12 13 14 15 8 9 10 11 12 13 14 15 (local.get ${v}) (local.get ${v})))
(local.set ${v} (f32x4.add (local.get ${t0}) (v128.xor (local.get ${t1}) (v128.const i32x4 0 0 0x80000000 0x80000000))))
;;@endmacro
