//! Author: Joe Ricks
//! File: src/repack/mod.rs
//! Description: Weight layouts the kernels read better than GGUF's, and the lossless
//! repacking between them (`design/weight-layouts.md`).
//!
//! A GGUF q6_K row is a run of 210-byte blocks of 256 values, each mixing their low
//! nibbles, high bits, sixteen scales and an f16 factor. 210 is even but not a multiple
//! of 16, so a kernel reads it two bytes at a time: 35 loads for every 32 values. The
//! `q6_K_r` row keeps the same bits grouped by what they are, every 32 values' share at
//! a fixed place, and starts on 16 bytes:
//!
//! ```text
//! [low nibbles, 16 B per 32 values][high bits, 8 B per 32][scales, 2 B per 32]
//! [factors, 2 B per 256][zeros to a multiple of 16 B]
//! ```
//!
//! q4_K's rows are already on 16 bytes, but each 64 values' quants interleave two 32s'
//! nibbles, and a block's factors and scales sit in front of its quants: `q4_K_r` puts
//! every 32 values' 16 bytes of quants together, the row's quants first and then each
//! block's 16 bytes of factors and packed scales, so a row stays the same size.
//!
//! Within the 32 values `c` of a q6_K_r row, value `l`'s low nibble is in byte `l % 16` of the
//! low part's 16, the low half for `l < 16` and the high for the rest; its high two bits
//! are in byte `l % 8` of the 8, at bit `2 * (l / 8)`; its scale is byte `l / 16` of the
//! 2. So the 32 values take four loads, of 16, 8, 2 and 2 bytes, and a warp reading
//! along a row reads each part as one contiguous run.

/// ggml's q4_K.
pub const Q4_K: u32 = 12;

/// The `q4_K_r` row: q4_K's quants, every 32 values' 16 bytes together, then each block's
/// 16 bytes of factors and packed scales, unchanged. The same size as q4_K's row.
pub const Q4_K_R: u32 = 1012;

/// ggml's q6_K.
pub const Q6_K: u32 = 14;

/// The `q6_K_r` row: q6_K's bits, grouped. Not a ggml type: the plan names it, and only
/// these kernels read it.
pub const Q6_K_R: u32 = 1014;

/// Purpose: This function gives the bytes of a `q6_K_r` row of `k` values, `k` a multiple
/// of 256: its parts, rounded up to 16 bytes.
pub fn q6k_r_row_bytes(
    k: u64,
) -> u64
{
    (13 * k / 16 + k / 128).div_ceil(16) * 16
}

/// Purpose: This function gives where each part of a `q6_K_r` row of `k` values starts:
/// the low nibbles, the high bits, the scales and the factors.
pub fn q6k_r_parts(
    k: u64,
) -> [u64; 4]
{
    [0, k / 2, 3 * k / 4, 13 * k / 16]
}

/// Purpose: This function repacks one q6_K row of `k` values into a `q6_K_r` row.
///
/// Inputs:
/// - `src`: the row's `k / 256` blocks, 210 bytes each.
/// - `k`: its values, a multiple of 256.
/// - `dst`: [`q6k_r_row_bytes`] bytes, which it fills, padding included.
pub fn q6k_to_r(
    src: &[u8],
    k: usize,
    dst: &mut [u8],
)
{
    let [_, hi_at, sc_at, d_at] = q6k_r_parts(k as u64).map(|x| x as usize);
    dst.fill(0);
    for b in 0..k / 256 {
        let blk = &src[b * 210..b * 210 + 210];
        for is in 0..8usize {
            let (half, q) = (is >> 2, is & 3);
            let ql = |l: usize| (blk[half * 64 + (q & 1) * 32 + l] >> ((q >> 1) * 4)) & 0xF;
            let qh = |l: usize| (blk[128 + half * 32 + l] >> (2 * q)) & 3;
            let c = b * 8 + is;
            for j in 0..16 {
                dst[c * 16 + j] = ql(j) | (ql(j + 16) << 4);
            }
            for j in 0..8 {
                dst[hi_at + c * 8 + j] = qh(j) | (qh(j + 8) << 2) | (qh(j + 16) << 4) | (qh(j + 24) << 6);
            }
            for h in 0..2 {
                dst[sc_at + c * 2 + h] = blk[192 + half * 8 + q * 2 + h];
            }
        }
        dst[d_at + b * 2..d_at + b * 2 + 2].copy_from_slice(&blk[208..210]);
    }
}

/// Purpose: This function turns a `q6_K_r` row back into q6_K blocks, [`q6k_to_r`]'s
/// inverse.
///
/// Inputs:
/// - `src`: the `q6_K_r` row.
/// - `k`: its values, a multiple of 256.
/// - `dst`: `k / 256` blocks of 210 bytes, which it fills.
pub fn r_to_q6k(
    src: &[u8],
    k: usize,
    dst: &mut [u8],
)
{
    let [_, hi_at, sc_at, d_at] = q6k_r_parts(k as u64).map(|x| x as usize);
    for b in 0..k / 256 {
        let blk = &mut dst[b * 210..b * 210 + 210];
        blk.fill(0);
        for is in 0..8usize {
            let (half, q) = (is >> 2, is & 3);
            let c = b * 8 + is;
            for l in 0..32 {
                let lo = (src[c * 16 + l % 16] >> (4 * (l / 16))) & 0xF;
                let hi = (src[hi_at + c * 8 + l % 8] >> (2 * (l / 8))) & 3;
                blk[half * 64 + (q & 1) * 32 + l] |= lo << ((q >> 1) * 4);
                blk[128 + half * 32 + l] |= hi << (2 * q);
            }
            for h in 0..2 {
                blk[192 + half * 8 + q * 2 + h] = src[sc_at + c * 2 + h];
            }
        }
        blk[208..210].copy_from_slice(&src[d_at + b * 2..d_at + b * 2 + 2]);
    }
}

/// Purpose: This function gives the layout dovata repacks a ggml type into for NVIDIA's
/// kernels, or `None` for a type it keeps as the file has it.
pub fn repacked(
    ggml_type: u32,
) -> Option<u32>
{
    match ggml_type {
        Q4_K => Some(Q4_K_R),
        Q6_K => Some(Q6_K_R),
        _ => None,
    }
}

/// Purpose: This function gives the bytes of a row of `k` values, `k` a multiple of 256,
/// of a repacked layout, and of the ggml type it comes from.
///
/// Outputs: (the type's row, the layout's row), or `None` for a type not repacked.
pub fn rows_of(
    layout: u32,
    k: u64,
) -> Option<(u64, u64)>
{
    match layout {
        Q4_K_R => Some((k / 256 * 144, k / 256 * 144)),
        Q6_K_R => Some((k / 256 * 210, q6k_r_row_bytes(k))),
        _ => None,
    }
}

/// Purpose: This function repacks one row of `k` values of the ggml type `layout` comes
/// from into `layout`.
pub fn repack_row(
    layout: u32,
    src: &[u8],
    k: usize,
    dst: &mut [u8],
)
{
    match layout {
        Q4_K_R => q4k_to_r(src, k, dst),
        Q6_K_R => q6k_to_r(src, k, dst),
        other => unreachable!("{other} is not a repacked layout"),
    }
}

/// Purpose: This function repacks one q4_K row of `k` values into a `q4_K_r` row: for the
/// 32 values `c` of the row, byte `j` of their 16 holds value `j`'s 4 bits low and value
/// `j + 16`'s high; after the `k / 2` bytes of quants, each block's first 16 bytes, its
/// two factors and twelve packed scales, as q4_K has them.
pub fn q4k_to_r(
    src: &[u8],
    k: usize,
    dst: &mut [u8],
)
{
    let hdr_at = k / 2;
    for b in 0..k / 256 {
        let blk = &src[b * 144..b * 144 + 144];
        for is in 0..8usize {
            let (group, shift) = (is / 2, (is & 1) * 4);
            let q = |l: usize| (blk[16 + group * 32 + l] >> shift) & 0xF;
            let c = b * 8 + is;
            for j in 0..16 {
                dst[c * 16 + j] = q(j) | (q(j + 16) << 4);
            }
        }
        dst[hdr_at + b * 16..hdr_at + b * 16 + 16].copy_from_slice(&blk[..16]);
    }
}

/// Purpose: This function turns a `q4_K_r` row back into q4_K blocks, [`q4k_to_r`]'s
/// inverse.
pub fn r_to_q4k(
    src: &[u8],
    k: usize,
    dst: &mut [u8],
)
{
    let hdr_at = k / 2;
    for b in 0..k / 256 {
        let blk = &mut dst[b * 144..b * 144 + 144];
        blk[16..].fill(0);
        blk[..16].copy_from_slice(&src[hdr_at + b * 16..hdr_at + b * 16 + 16]);
        for is in 0..8usize {
            let (group, shift) = (is / 2, (is & 1) * 4);
            let c = b * 8 + is;
            for l in 0..32 {
                let q = (src[c * 16 + l % 16] >> (4 * (l / 16))) & 0xF;
                blk[16 + group * 32 + l] |= q << shift;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Purpose: This function makes deterministic pseudo-random test bytes with xorshift.
    ///
    /// Inputs:
    /// - `seed`: the generator's starting state.
    /// - `len`: how many bytes to make.
    ///
    /// Outputs: the bytes.
    fn xorshift_bytes(
        seed: u32,
        len: usize,
    ) -> Vec<u8>
    {
        let mut x = seed;
        let mut bytes = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            bytes.push(x as u8);
        }
        bytes
    }

    #[test]
    fn a_q6k_row_survives_repacking_both_ways()
    {
        for k in [256usize, 768, 2048] {
            let src = xorshift_bytes(0x9E37_79B9u32, k / 256 * 210);
            let mut r = vec![0xAAu8; q6k_r_row_bytes(k as u64) as usize];
            q6k_to_r(&src, k, &mut r);
            let mut back = vec![0u8; src.len()];
            r_to_q6k(&r, k, &mut back);
            assert_eq!(back, src, "k {k}");
            assert_eq!(r.len() % 16, 0);
        }
        assert_eq!(q6k_r_row_bytes(768), 640);
        assert_eq!(q6k_r_row_bytes(2048), 1680);
        assert_eq!(q6k_r_row_bytes(5120), 4208);
    }

    #[test]
    fn a_q4k_row_survives_repacking_both_ways()
    {
        for k in [256usize, 768, 2048] {
            let src = xorshift_bytes(0x1234_5678u32, k / 256 * 144);
            let (from, to) = rows_of(Q4_K_R, k as u64).unwrap();
            assert_eq!((from, to), (src.len() as u64, src.len() as u64), "the same size");
            let mut r = vec![0u8; to as usize];
            repack_row(Q4_K_R, &src, k, &mut r);
            let mut back = vec![0u8; src.len()];
            r_to_q4k(&r, k, &mut back);
            assert_eq!(back, src, "k {k}");
        }
        assert_eq!(repacked(Q4_K), Some(Q4_K_R));
        assert_eq!(repacked(13), None, "q5_K stays as it is, for now");
    }

    #[test]
    fn value_l_of_each_32_is_where_the_layout_says()
    {
        // One block whose value 37 (second 32, l = 5) is 0x2B: low nibble 0xB, high bits 2.
        let mut src = vec![0u8; 210];
        // Value 37: half 0, quarter 1, l 5: ql[32 + 5] low nibble, qh[5] bits 2..4.
        src[37] = 0x0B;
        src[128 + 5] = 2 << 2;
        let mut r = vec![0u8; q6k_r_row_bytes(256) as usize];
        q6k_to_r(&src, 256, &mut r);
        let [_, hi, _, _] = q6k_r_parts(256).map(|x| x as usize);
        assert_eq!(r[16 + 5] & 0xF, 0xB, "chunk 1, byte 5, low half");
        assert_eq!(r[hi + 8 + 5] & 3, 2, "chunk 1, byte 5, bits 0 and 1");
    }
}
