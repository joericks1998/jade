//! Each NVIDIA kernel run on this machine's GPU and checked against a
//! reference computed on the CPU in f64, for every weight type the kernels
//! read. The reference decodes ggml's blocks from their definitions in
//! ggml-quants.c, written here independently of `kernels.rs`, so a kernel that
//! reads a block wrong disagrees with it. Every test skips, saying why, on a
//! machine without NVIDIA's driver.

use std::ffi::CString;
use std::sync::Mutex;

use super::kernels::{ATTN_BLOCK, BLOCK, MM_BLOCK, abi, ptx};
use crate::infer::plan::{KERNELS, block, threads};

type R = i32;

/// Purpose: This struct holds the driver, a context and the loaded kernels.
struct Gpu {
    _lib: libloading::Library,
    module: *mut u8,
    alloc: unsafe extern "C" fn(*mut u64, usize) -> R,
    free: unsafe extern "C" fn(u64) -> R,
    htod: unsafe extern "C" fn(u64, *const u8, usize) -> R,
    dtoh: unsafe extern "C" fn(*mut u8, u64, usize) -> R,
    get_fn: unsafe extern "C" fn(*mut *mut u8, *mut u8, *const u8) -> R,
    launch: unsafe extern "C" fn(
        *mut u8,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut u8,
        *mut *mut u8,
        *mut *mut u8,
    ) -> R,
    sync: unsafe extern "C" fn() -> R,
    attr: unsafe extern "C" fn(*mut i32, i32, *mut u8) -> R,
    set_current: unsafe extern "C" fn(*mut u8) -> R,
    alloc_host: unsafe extern "C" fn(*mut *mut u8, usize) -> R,
    free_host: unsafe extern "C" fn(*mut u8) -> R,
    ctx: *mut u8,
}

// SAFETY: the tests take `GPU`'s lock around every use, and make the context
// current on the thread that holds it.
unsafe impl Send for Gpu {}

static GPU: Mutex<Option<Option<Gpu>>> = Mutex::new(None);

/// Purpose: This function runs `body` with the GPU, or says why it skips.
fn with_gpu(body: impl FnOnce(&Gpu)) {
    let mut g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none() {
        *g = Some(open());
    }
    match g.as_ref().unwrap() {
        Some(gpu) => {
            // SAFETY: the context `open` retained.
            assert_eq!(unsafe { (gpu.set_current)(gpu.ctx) }, 0);
            body(gpu)
        }
        None => eprintln!("skipped: no NVIDIA GPU and driver on this machine"),
    }
}

/// Purpose: This function opens the driver, the first GPU and the kernels.
fn open() -> Option<Gpu> {
    // SAFETY: NVIDIA's driver library, called with the signatures cuda.h gives.
    unsafe {
        let lib = libloading::Library::new("libcuda.so.1").ok()?;
        let init: unsafe extern "C" fn(u32) -> R = *lib.get(b"cuInit").ok()?;
        if init(0) != 0 {
            return None;
        }
        let get: unsafe extern "C" fn(*mut i32, i32) -> R = *lib.get(b"cuDeviceGet").ok()?;
        let retain: unsafe extern "C" fn(*mut *mut u8, i32) -> R =
            *lib.get(b"cuDevicePrimaryCtxRetain").ok()?;
        let set_current: unsafe extern "C" fn(*mut u8) -> R = *lib.get(b"cuCtxSetCurrent").ok()?;
        let load: unsafe extern "C" fn(*mut *mut u8, *const u8) -> R =
            *lib.get(b"cuModuleLoadData").ok()?;
        let mut dev = 0;
        if get(&mut dev, 0) != 0 {
            return None;
        }
        let mut ctx = std::ptr::null_mut();
        assert_eq!(retain(&mut ctx, dev), 0);
        assert_eq!(set_current(ctx), 0);
        let text = CString::new(ptx().unwrap()).unwrap();
        let mut module = std::ptr::null_mut();
        assert_eq!(load(&mut module, text.as_ptr().cast()), 0, "the driver refused the PTX");
        Some(Gpu {
            module,
            alloc: *lib.get(b"cuMemAlloc_v2").ok()?,
            free: *lib.get(b"cuMemFree_v2").ok()?,
            htod: *lib.get(b"cuMemcpyHtoD_v2").ok()?,
            dtoh: *lib.get(b"cuMemcpyDtoH_v2").ok()?,
            get_fn: *lib.get(b"cuModuleGetFunction").ok()?,
            launch: *lib.get(b"cuLaunchKernel").ok()?,
            sync: *lib.get(b"cuCtxSynchronize").ok()?,
            attr: *lib.get(b"cuFuncGetAttribute").ok()?,
            alloc_host: *lib.get(b"cuMemAllocHost_v2").ok()?,
            free_host: *lib.get(b"cuMemFreeHost").ok()?,
            set_current,
            ctx,
            _lib: lib,
        })
    }
}

/// Purpose: This struct holds one tensor: its bytes on the host, its shape and
/// strides as ggml gives them, and its type.
#[derive(Clone)]
struct T {
    bytes: Vec<u8>,
    ne: [i64; 4],
    nb: [i64; 4],
    ty: i64,
}

impl T {
    /// A contiguous tensor of zeros.
    fn zeros(ty: i64, ne: [i64; 4]) -> T {
        let (blk, size) = block(ty).unwrap();
        let row = ne[0] / blk * size;
        let nb = [size, row, row * ne[1], row * ne[1] * ne[2]];
        T { bytes: vec![0; (row * ne[1] * ne[2] * ne[3]) as usize], ne, nb, ty }
    }
    /// A contiguous f32 tensor holding `vals`.
    fn f32s(ne: [i64; 4], vals: &[f32]) -> T {
        let mut t = T::zeros(0, ne);
        for (i, v) in vals.iter().enumerate() {
            t.bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        t
    }
    /// A contiguous tensor holding `vals`, rounded to f16 or bf16, or f32.
    fn floats(ty: i64, ne: [i64; 4], vals: &[f32]) -> T {
        let mut t = T::zeros(ty, ne);
        for (i, v) in vals.iter().enumerate() {
            match ty {
                0 => t.bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes()),
                1 => t.bytes[i * 2..i * 2 + 2].copy_from_slice(&f16_bits(*v).to_le_bytes()),
                30 => t.bytes[i * 2..i * 2 + 2]
                    .copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes()),
                _ => unreachable!(),
            }
        }
        t
    }
    /// A contiguous i32 tensor.
    fn i32s(ne: [i64; 4], vals: &[i32]) -> T {
        let mut t = T::zeros(26, ne);
        for (i, v) in vals.iter().enumerate() {
            t.bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        t
    }
    /// A contiguous i64 tensor.
    fn i64s(ne: [i64; 4], vals: &[i64]) -> T {
        let mut t = T::zeros(27, ne);
        for (i, v) in vals.iter().enumerate() {
            t.bytes[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        t
    }
    /// The f32, f16 or bf16 element at `i`, as f64.
    fn get(&self, i: [i64; 4]) -> f64 {
        let off = (0..4).map(|d| i[d] * self.nb[d]).sum::<i64>() as usize;
        match self.ty {
            0 => f32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap()) as f64,
            1 => f16_val(u16::from_le_bytes(self.bytes[off..off + 2].try_into().unwrap())) as f64,
            30 => f32::from_bits(
                (u16::from_le_bytes(self.bytes[off..off + 2].try_into().unwrap()) as u32) << 16,
            ) as f64,
            _ => unreachable!(),
        }
    }
    /// Row `(i1, i2, i3)` decoded, as ggml dequantizes it.
    fn row(&self, i1: i64, i2: i64, i3: i64) -> Vec<f64> {
        let off = (i1 * self.nb[1] + i2 * self.nb[2] + i3 * self.nb[3]) as usize;
        if self.ty == Q6_K_R {
            // Back to q6_K blocks, and decoded as those.
            let k = self.ne[0] as usize;
            let mut blocks = vec![0u8; k / 256 * 210];
            dovata::repack::r_to_q6k(&self.bytes[off..off + self.nb[1] as usize], k, &mut blocks);
            return blocks.chunks(210).flat_map(|b| dequant(14, b)).collect();
        }
        if self.ty == Q4_K_R {
            let k = self.ne[0] as usize;
            let mut blocks = vec![0u8; k / 256 * 144];
            dovata::repack::r_to_q4k(&self.bytes[off..off + self.nb[1] as usize], k, &mut blocks);
            return blocks.chunks(144).flat_map(|b| dequant(12, b)).collect();
        }
        let (blk, size) = block(self.ty).unwrap();
        if blk == 1 {
            return (0..self.ne[0]).map(|k| self.get([k, i1, i2, i3])).collect();
        }
        let mut out = Vec::new();
        for b in 0..(self.ne[0] / blk) as usize {
            let start = off + b * size as usize;
            out.extend(dequant(self.ty, &self.bytes[start..start + size as usize]));
        }
        out
    }
}

/// Purpose: This function rounds an f32 to f16's bits, to nearest even, for
/// the normal and zero values the tests use.
fn f16_bits(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    assert!(exp < 31, "{v} is too large for an f16");
    if exp < 1 {
        // A subnormal: a multiple of 2^-24, rounded to nearest even.
        let units = v.abs() as f64 / 2f64.powi(-24);
        let mut q = units.floor();
        let rest = units - q;
        if rest > 0.5 || (rest == 0.5 && q % 2.0 == 1.0) {
            q += 1.0;
        }
        return sign | q as u16;
    }
    let mant = b & 0x7F_FFFF;
    let mut h = ((exp as u32) << 10) | (mant >> 13);
    let rest = mant & 0x1FFF;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

/// Purpose: This function reads f16 bits as an f32.
fn f16_val(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x3FF) as f32;
    match exp {
        0 => sign * mant * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        e => sign * (1.0 + mant / 1024.0) * 2f32.powi(e - 15),
    }
}

/// Purpose: This function decodes one block of a quantized type, as
/// ggml-quants.c's `dequantize_row_*` does.
fn dequant(ty: i64, b: &[u8]) -> Vec<f64> {
    let h = |o: usize| f16_val(u16::from_le_bytes([b[o], b[o + 1]])) as f64;
    let scale_min = |j: usize, q: &[u8]| -> (f64, f64) {
        if j < 4 {
            ((q[j] & 63) as f64, (q[j + 4] & 63) as f64)
        } else {
            (
                ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as f64,
                ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f64,
            )
        }
    };
    let mut y = vec![0.0; 256];
    match ty {
        8 => return (0..32).map(|i| h(0) * (b[2 + i] as i8) as f64).collect(),
        2 => {
            let mut y = vec![0.0; 32];
            for j in 0..16 {
                y[j] = h(0) * ((b[2 + j] & 0xF) as f64 - 8.0);
                y[j + 16] = h(0) * ((b[2 + j] >> 4) as f64 - 8.0);
            }
            return y;
        }
        3 => {
            let q = |j: usize| f64::from((b[4 + j % 16] >> (j / 16 * 4)) & 0xF);
            return (0..32).map(|j| h(0) * q(j) + h(2)).collect();
        }
        6 => {
            let bits = u32::from_le_bytes(b[2..6].try_into().unwrap());
            let mut y = vec![0.0; 32];
            for (j, y) in y.iter_mut().enumerate() {
                let low = (b[6 + j % 16] >> (j / 16 * 4)) & 0xF;
                let q = u32::from(low) | ((bits >> j) & 1) << 4;
                *y = h(0) * (f64::from(q) - 16.0);
            }
            return y;
        }
        12 | 13 => {
            let (d, min) = (h(0), h(2));
            let scales = &b[4..16];
            let (qh, ql) =
                if ty == 13 { (&b[16..48], &b[48..176]) } else { (&b[0..0], &b[16..144]) };
            let (mut is, mut u1, mut u2) = (0, 1u8, 2u8);
            for j in (0..256).step_by(64) {
                let q = &ql[j / 2..j / 2 + 32];
                let (sc, m) = scale_min(is, scales);
                let (d1, m1) = (d * sc, min * m);
                let (sc, m) = scale_min(is + 1, scales);
                let (d2, m2) = (d * sc, min * m);
                for l in 0..32 {
                    let hi1 = if ty == 13 && qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                    let hi2 = if ty == 13 && qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                    y[j + l] = d1 * ((q[l] & 0xF) as f64 + hi1) - m1;
                    y[j + 32 + l] = d2 * ((q[l] >> 4) as f64 + hi2) - m2;
                }
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        14 => {
            let d = h(208);
            for n in 0..2 {
                let ql = &b[n * 64..];
                let qh = &b[128 + n * 32..];
                let sc = &b[192 + n * 8..];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    let s = |k: usize| (sc[is + k] as i8) as f64;
                    y[n * 128 + l] = d * s(0) * q1 as f64;
                    y[n * 128 + l + 32] = d * s(2) * q2 as f64;
                    y[n * 128 + l + 64] = d * s(4) * q3 as f64;
                    y[n * 128 + l + 96] = d * s(6) * q4 as f64;
                }
            }
        }
        _ => unreachable!("type {ty}"),
    }
    y
}

/// Purpose: This struct makes random numbers, the same ones every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A float in [-1, 1).
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    fn floats(&mut self, n: i64) -> Vec<f32> {
        (0..n).map(|_| self.f()).collect()
    }
}

/// Purpose: This function makes a random weight tensor of type `ty`: random
/// quants, and every block's scales a small normal f16.
fn weights(rng: &mut Rng, ty: i64, ne: [i64; 4]) -> T {
    if ty == Q6_K_R {
        return repack_q6k(&weights(rng, 14, ne));
    }
    if ty == Q4_K_R {
        return repack(&weights(rng, 12, ne), dovata::repack::Q4_K_R);
    }
    if [0, 1, 30].contains(&ty) {
        let vals = rng.floats(ne.iter().product());
        return T::floats(ty, ne, &vals);
    }
    let mut t = T::zeros(ty, ne);
    for byte in t.bytes.iter_mut() {
        *byte = rng.next() as u8;
    }
    let (_, size) = block(ty).unwrap();
    let scales: &[usize] = match ty {
        8 | 2 | 6 => &[0],
        3 | 12 | 13 => &[0, 2],
        14 => &[208],
        _ => unreachable!(),
    };
    for blk in t.bytes.chunks_mut(size as usize) {
        for &o in scales {
            let v = 0.001 + 0.01 * (rng.f().abs());
            blk[o..o + 2].copy_from_slice(&f16_bits(v).to_le_bytes());
        }
    }
    t
}

/// `dovata::repack`'s q6_K_r, as an op record names it.
const Q6_K_R: i64 = dovata::repack::Q6_K_R as i64;

/// `dovata::repack`'s q4_K_r.
const Q4_K_R: i64 = dovata::repack::Q4_K_R as i64;

/// Purpose: This function repacks a tensor's rows into `layout`, as dovata does when it
/// loads one.
fn repack(t: &T, layout: u32) -> T {
    let k = t.ne[0] as usize;
    let (_, row) = dovata::repack::rows_of(layout, k as u64).unwrap();
    let row = row as i64;
    let rows = t.ne[1] * t.ne[2] * t.ne[3];
    let mut bytes = vec![0u8; (row * rows) as usize];
    for r in 0..rows as usize {
        let src = &t.bytes[r * t.nb[1] as usize..(r + 1) * t.nb[1] as usize];
        dovata::repack::repack_row(
            layout,
            src,
            k,
            &mut bytes[r * row as usize..(r + 1) * row as usize],
        );
    }
    let nb = [t.nb[0], row, row * t.ne[1], row * t.ne[1] * t.ne[2]];
    T { bytes, ne: t.ne, nb, ty: i64::from(layout) }
}

/// Purpose: This function repacks a q6_K tensor's rows into q6_K_r, as dovata does
/// when it loads one.
fn repack_q6k(t: &T) -> T {
    let k = t.ne[0] as usize;
    let row = dovata::repack::q6k_r_row_bytes(k as u64) as i64;
    let rows = t.ne[1] * t.ne[2] * t.ne[3];
    let mut bytes = vec![0u8; (row * rows) as usize];
    for r in 0..rows as usize {
        let src = &t.bytes[r * t.nb[1] as usize..(r + 1) * t.nb[1] as usize];
        dovata::repack::q6k_to_r(src, k, &mut bytes[r * row as usize..(r + 1) * row as usize]);
    }
    let nb = [210, row, row * t.ne[1], row * t.ne[1] * t.ne[2]];
    T { bytes, ne: t.ne, nb, ty: Q6_K_R }
}

/// Purpose: This function gives the `per` code `run` and `time_kernel` take
/// for a `k_mul_mat` kernel of `rows` rows a group and `slices` warps a group.
fn mv(rows: i64, slices: i64) -> i64 {
    -(1000 + rows * 10 + slices)
}

/// Purpose: This function gives the blocks, their width and int 4, the
/// slices, for a `k_mul_mat` kernel's `per` code, as the step launches one.
fn mv_launch(count: i64, per: i64) -> (i64, i64, i64) {
    let code = -per - 1000;
    let (rows, slices) = (code / 10, code % 10);
    let per_block = rows * (super::kernels::MV_WARPS / slices);
    ((count + per_block - 1) / per_block, 32 * super::kernels::MV_WARPS, slices)
}

thread_local! {
    /// A second kernel the next `run` launches after the first, over the same
    /// buffers, with its own count and threads per output, as `run` takes them.
    static THEN: std::cell::RefCell<Option<(&'static str, i64, i64)>> = const { std::cell::RefCell::new(None) };
    /// Buffers the next `run` copies to the GPU and passes as int `i` of the op,
    /// each its device address.
    static EXTRA: std::cell::RefCell<Vec<(usize, T)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The second kernel `run` last launched, its parameters and its blocks, which
    /// `JADE_KERNEL_TIME` times with the first.
    static KEPT: std::cell::Cell<Option<(*mut u8, [i64; abi::WORDS], u32)>> = const { std::cell::Cell::new(None) };
    /// The pieces the next `run`'s second kernel joins, its int 0, or 0.
    static JOINS: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
    /// Where the next `run`'s matmuls past the first write, for a
    /// `k_mul_mv_cols` launch of several: the slot of each one's weights, its
    /// byte offset in the destination, and the bytes of one of its columns.
    static FOLLOWERS: std::cell::RefCell<Vec<(usize, i64, i64)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// A source the next `run` gives back instead of the destination, by its
    /// slot, for a kernel that writes one, as a fused norm does its sum.
    static READ_SLOT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// An `EXTRA` buffer the next `run` gives back instead of the destination,
    /// by the int it went as, for a kernel that writes one, as an expert
    /// matmul does its pick counts.
    static READ_INT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Byte offsets into src0 the next `run` turns into a table of device addresses
    /// and passes as int 1, as the step passes a split expert tensor's table.
    static EXPERT_TABLE: std::cell::RefCell<Vec<i64>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Whether `time_kernel` puts src0 in page-locked host memory, which the GPU
    /// reads over PCIe, as it reads experts dovata offloads.
    static HOST_SRC0: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// How many launches `JADE_KERNEL_TIME` times: enough for the GPU to reach the
/// clock it holds at its power limit, which a few launches do not.
const TIMED_LAUNCHES: i32 = 400;

/// Purpose: This function runs `k_expert_picks` for the expert matmul `words`
/// describes, as the step does before `k_mul_mm_id`, over the lists at int 4.
///
/// # Safety
/// `words` holds device addresses of live buffers, the lists' among them.
unsafe fn sort_picks(gpu: &Gpu, mut words: [i64; abi::WORDS]) {
    let experts = words[abi::tensor(0) + 2];
    words[abi::INTS + 7] = experts;
    let mut size = std::mem::size_of_val(&words);
    let mut extra: [*mut u8; 5] = [
        std::ptr::without_provenance_mut::<u8>(1),
        words.as_mut_ptr().cast(),
        std::ptr::without_provenance_mut::<u8>(2),
        (&mut size as *mut usize).cast(),
        std::ptr::null_mut(),
    ];
    let mut f = std::ptr::null_mut();
    let blocks = ((experts * 32 + BLOCK - 1) / BLOCK) as u32;
    let (stream, params) = (std::ptr::null_mut(), std::ptr::null_mut());
    let extra = extra.as_mut_ptr();
    // SAFETY: the caller's promise, and a kernel of the loaded module.
    unsafe {
        assert_eq!((gpu.get_fn)(&mut f, gpu.module, c"k_expert_picks".as_ptr().cast()), 0);
        let r = (gpu.launch)(f, blocks, 1, 1, BLOCK as u32, 1, 1, 0, stream, params, extra);
        assert_eq!(r, 0, "launching k_expert_picks");
    }
}

/// Purpose: This function makes room in VRAM for the lists `k_expert_picks`
/// writes for the expert matmul `words` describes, filled with ones so that a
/// word it leaves unwritten shows, and puts their address in int 4.
///
/// # Safety
/// The caller frees the address given back once no kernel uses it.
unsafe fn pick_lists(gpu: &Gpu, words: &mut [i64; abi::WORDS]) -> u64 {
    let (experts, tokens) = (words[abi::tensor(0) + 2], words[abi::tensor(2) + 1]);
    let filler = vec![0xFFu8; (experts * (tokens + 1) * 4) as usize];
    let mut p = 0u64;
    // SAFETY: a fresh allocation as long as what is copied into it.
    unsafe {
        assert_eq!((gpu.alloc)(&mut p, filler.len()), 0);
        assert_eq!((gpu.htod)(p, filler.as_ptr(), filler.len()), 0);
    }
    words[abi::INTS + 4] = p as i64;
    p
}

/// Purpose: This function runs one kernel on the GPU and gives back the
/// destination. `k_mul_mm_id` runs after the sort of its picks.
///
/// Inputs:
/// - `kernel`: its name.
/// - `srcs`: up to four sources, `None` for one the op does not take.
/// - `dst`: the destination as it starts.
/// - `floats`, `ints`: the op's parameters; the last two ints are set here.
/// - `count`: the number of outputs; `per`: threads per output, or 0 for a
///   `k_mul_mm` tile's block.
/// - `cells`: the KV cells that hold tokens.
#[allow(clippy::too_many_arguments)]
fn run(
    gpu: &Gpu,
    kernel: &str,
    srcs: [Option<&T>; 4],
    dst: &T,
    floats: [f32; 8],
    ints: [i64; 6],
    count: i64,
    per: i64,
    cells: i64,
) -> T {
    // SAFETY: device memory allocated, copied and freed here, and a kernel
    // launched with the parameters its ABI takes.
    unsafe {
        let mut words = [0i64; abi::WORDS];
        let mut bufs = Vec::new();
        for (slot, t) in srcs.iter().map(|s| s.cloned()).chain([Some(dst.clone())]).enumerate() {
            let Some(t) = t else { continue };
            let mut p = 0u64;
            assert_eq!((gpu.alloc)(&mut p, t.bytes.len().max(16)), 0);
            assert_eq!((gpu.htod)(p, t.bytes.as_ptr(), t.bytes.len()), 0);
            bufs.push(p);
            words[slot] = p as i64;
            let b = abi::tensor(slot);
            words[b..b + 4].copy_from_slice(&t.ne);
            words[b + 4..b + 8].copy_from_slice(&t.nb);
            words[b + 8] = t.ty;
        }
        for k in 0..4 {
            words[abi::FLOATS + k] =
                (floats[2 * k].to_bits() as i64) | ((floats[2 * k + 1].to_bits() as i64) << 32);
        }
        words[abi::INTS..abi::INTS + 6].copy_from_slice(&ints);
        for (slot, offset, column) in FOLLOWERS.with(|f| std::mem::take(&mut *f.borrow_mut())) {
            words[abi::tensor(slot) + 2] = words[4] + offset;
            words[abi::tensor(slot) + 3] = column;
        }
        // Buffers a test hands over as ints, such as a spilled cache's cells.
        let mut extras = Vec::new();
        let table = EXPERT_TABLE.with(|t| std::mem::take(&mut *t.borrow_mut()));
        if !table.is_empty() {
            let addrs: Vec<u8> =
                table.iter().flat_map(|off| (words[0] + off).to_le_bytes()).collect();
            let mut p = 0u64;
            assert_eq!((gpu.alloc)(&mut p, addrs.len()), 0);
            assert_eq!((gpu.htod)(p, addrs.as_ptr(), addrs.len()), 0);
            bufs.push(p);
            words[abi::INTS + 1] = p as i64;
        }
        for (i, t) in EXTRA.with(|e| std::mem::take(&mut *e.borrow_mut())) {
            let mut p = 0u64;
            assert_eq!((gpu.alloc)(&mut p, t.bytes.len().max(16)), 0);
            assert_eq!((gpu.htod)(p, t.bytes.as_ptr(), t.bytes.len()), 0);
            bufs.push(p);
            words[abi::INTS + i] = p as i64;
            extras.push((i, p, t));
        }
        let mut at = 0u64;
        assert_eq!((gpu.alloc)(&mut at, 8), 0);
        assert_eq!((gpu.htod)(at, cells.to_le_bytes().as_ptr(), 8), 0);
        bufs.push(at);
        words[abi::INTS + 6] = at as i64;
        words[abi::INTS + 7] = count;
        let name = CString::new(kernel).unwrap();
        let mut f = std::ptr::null_mut();
        assert_eq!((gpu.get_fn)(&mut f, gpu.module, name.as_ptr().cast()), 0);
        let (blocks, width) = match per {
            0 => (count, MM_BLOCK),
            -1 => (count, ATTN_BLOCK),
            -2 => (count, super::kernels::FA_THREADS),
            -3 => (count, super::kernels::TC_THREADS),
            -4 => (count, super::kernels::FAT_THREADS),
            -5 => (count, super::kernels::SPLIT_THREADS),
            p if p <= -2000 => (count, -p - 2000),
            p if p <= -1000 => {
                let (b, w, sl) = mv_launch(count, p);
                words[abi::INTS + 4] = sl;
                (b, w)
            }
            _ => ((count * per + BLOCK - 1) / BLOCK, BLOCK),
        };
        let then = THEN.with(|t| t.borrow().map(|(name, _, _)| name));
        if kernel == "k_mul_mm_id" || then == Some("k_mul_mm_id_blocks") {
            bufs.push(pick_lists(gpu, &mut words));
            sort_picks(gpu, words);
        }
        let mut size = std::mem::size_of_val(&words);
        let mut extra: [*mut u8; 5] = [
            std::ptr::without_provenance_mut::<u8>(1),
            words.as_mut_ptr().cast(),
            std::ptr::without_provenance_mut::<u8>(2),
            (&mut size as *mut usize).cast(),
            std::ptr::null_mut(),
        ];
        let r = (gpu.launch)(
            f,
            blocks as u32,
            1,
            1,
            width as u32,
            1,
            1,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            extra.as_mut_ptr(),
        );
        assert_eq!(r, 0, "launching {kernel}");
        assert_eq!((gpu.sync)(), 0, "running {kernel}");
        if let Some((second, count, per)) = THEN.with(|t| t.borrow_mut().take()) {
            let name = CString::new(second).unwrap();
            let mut g = std::ptr::null_mut();
            assert_eq!((gpu.get_fn)(&mut g, gpu.module, name.as_ptr().cast()), 0);
            let (blocks, width) = match per {
                -5 => (count, super::kernels::SPLIT_THREADS),
                p if p <= -2000 => (count, -p - 2000),
                _ => ((count * per + BLOCK - 1) / BLOCK, BLOCK),
            };
            let mut words2 = words;
            words2[abi::INTS + 7] = count;
            let joins = JOINS.with(|j| j.take());
            if joins > 0 {
                words2[abi::INTS] = joins;
            }
            let mut size2 = std::mem::size_of_val(&words2);
            let mut extra2: [*mut u8; 5] = [
                std::ptr::without_provenance_mut::<u8>(1),
                words2.as_mut_ptr().cast(),
                std::ptr::without_provenance_mut::<u8>(2),
                (&mut size2 as *mut usize).cast(),
                std::ptr::null_mut(),
            ];
            let r = (gpu.launch)(
                g,
                blocks as u32,
                1,
                1,
                width as u32,
                1,
                1,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                extra2.as_mut_ptr(),
            );
            assert_eq!(r, 0, "launching {second}");
            assert_eq!((gpu.sync)(), 0, "running {second}");
            KEPT.with(|k| k.set(Some((g, words2, blocks as u32))));
        }
        if std::env::var_os("JADE_KERNEL_TIME").is_some() {
            let joined =
                kernel.starts_with("k_flash_attn_tc").then(|| KEPT.with(|k| k.take())).flatten();
            let t = std::time::Instant::now();
            for _ in 0..TIMED_LAUNCHES {
                if let Some((g, mut words, blocks)) = joined {
                    let mut size = std::mem::size_of_val(&words);
                    let mut extra: [*mut u8; 5] = [
                        std::ptr::without_provenance_mut::<u8>(1),
                        words.as_mut_ptr().cast(),
                        std::ptr::without_provenance_mut::<u8>(2),
                        (&mut size as *mut usize).cast(),
                        std::ptr::null_mut(),
                    ];
                    let (stream, none) = (std::ptr::null_mut(), std::ptr::null_mut());
                    let extra = extra.as_mut_ptr();
                    let wide = super::kernels::SPLIT_THREADS as u32;
                    let r = (gpu.launch)(g, blocks, 1, 1, wide, 1, 1, 0, stream, none, extra);
                    assert_eq!(r, 0);
                }
                let r = (gpu.launch)(
                    f,
                    blocks as u32,
                    1,
                    1,
                    width as u32,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    extra.as_mut_ptr(),
                );
                assert_eq!(r, 0);
            }
            assert_eq!((gpu.sync)(), 0);
            eprintln!(
                "{kernel}: {:.3} ms a launch, {blocks} blocks of {width}",
                t.elapsed().as_secs_f64() * 1e3 / f64::from(TIMED_LAUNCHES)
            );
        }
        if let Some(i) = READ_INT.with(|r| r.take()) {
            let (_, p, t) = extras.iter().find(|x| x.0 == i).expect("an extra buffer to read");
            let mut out = t.clone();
            assert_eq!((gpu.dtoh)(out.bytes.as_mut_ptr(), *p, out.bytes.len()), 0);
            for p in bufs {
                (gpu.free)(p);
            }
            return out;
        }
        let slot = READ_SLOT.with(|r| r.take()).unwrap_or(4);
        let mut out =
            if slot == 4 { dst.clone() } else { srcs[slot].expect("a source to read").clone() };
        assert_eq!((gpu.dtoh)(out.bytes.as_mut_ptr(), words[slot] as u64, out.bytes.len()), 0);
        for p in bufs {
            (gpu.free)(p);
        }
        out
    }
}

/// Purpose: This function checks `got` against `want` within `tol`, scaled by
/// `scale`, naming the first value that is off.
fn close(what: &str, got: f64, want: f64, tol: f64) {
    assert!(
        (got - want).abs() <= tol,
        "{what}: got {got}, want {want} (off by {}, allowed {tol})",
        (got - want).abs()
    );
}

/// The weight types, and for each a row length it allows.
const TYPES: &[(i64, &str, i64)] = &[
    (0, "f32", 80),
    (1, "f16", 80),
    (30, "bf16", 80),
    (8, "q8_0", 96),
    (2, "q4_0", 96),
    (3, "q4_1", 96),
    (6, "q5_0", 96),
    (12, "q4_K", 512),
    (13, "q5_K", 512),
    (14, "q6_K", 512),
    (Q6_K_R, "q6_K_r", 512),
    (Q4_K_R, "q4_K_r", 512),
];

/// Purpose: This function checks `mul_mat` of each weight type against the
/// CPU, for `n` tokens: one runs `k_mul_mat`, more run `k_mul_mm`'s tiles.
fn check_mul_mat(n: i64) {
    with_gpu(|gpu| {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for &(ty, name, k) in TYPES {
            let rows = 70;
            let w = weights(&mut rng, ty, [k, rows, 1, 1]);
            let x = T::f32s([k, n, 1, 1], &rng.floats(k * n));
            let dst = T::zeros(0, [rows, n, 1, 1]);
            let (kernel, count, per) = if n == 1 {
                ("k_mul_mat", rows * n, threads::GROUP)
            } else {
                let tiles = ((rows + 31) / 32) * ((n + 31) / 32);
                ("k_mul_mm", tiles, 0)
            };
            let out = run(
                gpu,
                kernel,
                [Some(&w), Some(&x), None, None],
                &dst,
                [0.0; 8],
                [0; 6],
                count,
                per,
                0,
            );
            for r in 0..rows {
                let wr = w.row(r, 0, 0);
                for c in 0..n {
                    let xr = x.row(c, 0, 0);
                    let want: f64 = wr.iter().zip(&xr).map(|(a, b)| a * b).sum();
                    let mag: f64 = wr.iter().zip(&xr).map(|(a, b)| (a * b).abs()).sum();
                    let tol = mag * 1e-5 + 1e-6;
                    close(
                        &format!("{kernel} {name} row {r} token {c}"),
                        out.get([r, c, 0, 0]),
                        want,
                        tol,
                    );
                }
            }
        }
    });
}

#[test]
fn mul_mat_of_one_token_matches_the_cpu_for_every_weight_type() {
    check_mul_mat(1);
}

#[test]
fn mul_mat_of_many_tokens_matches_the_cpu_for_every_weight_type() {
    check_mul_mat(45);
}

/// Every `k_mul_mv` kernel, each layout of rows and slices the plan can pick,
/// matches the CPU for every float type, the ones those kernels take, with rows
/// long enough that each of four slices has values to take, and that end part
/// way through a chunk of 32.
#[test]
fn every_one_token_matmul_layout_matches_the_cpu_for_every_float_type() {
    with_gpu(|gpu| {
        let mut rng = Rng(53);
        for &(ty, name, short) in TYPES {
            if ![0, 1, 30].contains(&ty) {
                continue;
            }
            let k = 3072 + short;
            let rows = 64;
            let w = weights(&mut rng, ty, [k, rows, 1, 1]);
            let x = T::f32s([k, 1, 1, 1], &rng.floats(k));
            let dst = T::zeros(0, [rows, 1, 1, 1]);
            for (kernel, r, sl) in super::kernels::MV_KERNELS {
                let srcs = [Some(&w), Some(&x), None, None];
                let out = run(gpu, kernel, srcs, &dst, [0.0; 8], [0; 6], rows, mv(r, sl), 0);
                for row in 0..rows {
                    let wr = w.row(row, 0, 0);
                    let xr = x.row(0, 0, 0);
                    let want: f64 = wr.iter().zip(&xr).map(|(a, b)| a * b).sum();
                    let mag: f64 = wr.iter().zip(&xr).map(|(a, b)| (a * b).abs()).sum();
                    close(
                        &format!("{kernel} {name} row {row}"),
                        out.get([row, 0, 0, 0]),
                        want,
                        mag * 1e-5 + 1e-6,
                    );
                }
            }
        }
    });
}

/// Every `k_mul_mv_cols` kernel, a batch step's matmul of a few tokens,
/// matches the CPU for every block type, within the rounding of its columns
/// to bytes, gives every column the same bits as every other kernel, and for
/// batches that fill its
/// columns, leave some empty, and take several passes.
#[test]
fn every_batch_matmul_matches_the_cpu_for_every_weight_type() {
    with_gpu(|gpu| {
        let mut rng = Rng(67);
        let per_block = super::kernels::MVC_ROWS * super::kernels::MVC_WARPS;
        for &(ty, name, short) in TYPES {
            if !super::kernels::MVC_TYPES.contains(&ty) {
                continue;
            }
            let k = 3072 + short;
            let rows = 64;
            let w = weights(&mut rng, ty, [k, rows, 1, 1]);
            for n in [1i64, 2, 3, 5, 8, 11, 16] {
                let x = T::f32s([k, n, 1, 1], &rng.floats(k * n));
                let dst = T::zeros(0, [rows, n, 1, 1]);
                // Every kernel's column is the same bits: a reply's token must
                // not depend on how many others shared its step.
                let mut first: Option<T> = None;
                for (kernel, cols) in super::kernels::MVC_KERNELS {
                    let blocks = rows / per_block * ((n + cols - 1) / cols);
                    let width = 32 * super::kernels::MVC_WARPS;
                    let srcs = [Some(&w), Some(&x), None, None];
                    // k_mul_mv_q8 readies the columns at int 5 first.
                    let entries = n * (k / 32);
                    let groups = n * ((k + 1023) / 1024);
                    let q8 = T::zeros(0, [groups * super::kernels::MVC_GROUP_BYTES / 4, 1, 1, 1]);
                    EXTRA.with(|e| e.borrow_mut().push((5, q8)));
                    THEN.with(|t| *t.borrow_mut() = Some((kernel, blocks, -2000 - width)));
                    let out = run(gpu, "k_mul_mv_q8", srcs, &dst, [0.0; 8], [0; 6], entries, 1, 0);
                    match &first {
                        None => first = Some(out.clone()),
                        Some(f) => {
                            for r in 0..rows {
                                for c in 0..n {
                                    let (a, b) = (f.get([r, c, 0, 0]), out.get([r, c, 0, 0]));
                                    assert!(
                                        a.to_bits() == b.to_bits(),
                                        "{kernel} {name} row {r} token {c} of {n}: {b} where \
                                         k_mul_mv_c1 gave {a}"
                                    );
                                }
                            }
                        }
                    }
                    for r in 0..rows {
                        let wr = w.row(r, 0, 0);
                        for c in 0..n {
                            let xr = x.row(c, 0, 0);
                            let want: f64 = wr.iter().zip(&xr).map(|(a, b)| a * b).sum();
                            let mag: f64 = wr.iter().zip(&xr).map(|(a, b)| (a * b).abs()).sum();
                            // Each 32 values of the column are rounded to a
                            // 127th of their largest, so each is off by at most
                            // half that.
                            let rounding: f64 = wr
                                .chunks(32)
                                .zip(xr.chunks(32))
                                .map(|(w, x)| {
                                    let step = x.iter().fold(0.0f64, |m, v| m.max(v.abs())) / 127.0;
                                    w.iter().map(|v| v.abs()).sum::<f64>() * step / 2.0
                                })
                                .sum();
                            close(
                                &format!("{kernel} {name} row {r} token {c} of {n}"),
                                out.get([r, c, 0, 0]),
                                want,
                                rounding * 1.01 + mag * 1e-5 + 1e-6,
                            );
                        }
                    }
                }
            }
        }
    });
}

/// One `k_mul_mv_cols` launch of two or three matmuls that read the same
/// columns gives each the bits a launch of its own does, for matmuls of
/// different weight types and row counts, as a layer's q, k and v are.
#[test]
fn matmuls_in_one_launch_give_the_bits_of_their_own() {
    with_gpu(|gpu| {
        let mut rng = Rng(71);
        let per_block = super::kernels::MVC_ROWS * super::kernels::MVC_WARPS;
        let width = 32 * super::kernels::MVC_WARPS;
        let k = 2304i64;
        let types = super::kernels::MVC_TYPES;
        for (i, ty) in types.iter().enumerate() {
            let rows = [64i64, 32, 16];
            let ws: Vec<T> = (0..3)
                .map(|j| weights(&mut rng, types[(i + j) % types.len()], [k, rows[j], 1, 1]))
                .collect();
            for (n, (kernel, cols)) in [1i64, 2, 5, 11].into_iter().zip(super::kernels::MVC_KERNELS)
            {
                let x = T::f32s([k, n, 1, 1], &rng.floats(k * n));
                let passes = (n + cols - 1) / cols;
                let launch = |srcs: [Option<&T>; 4], dst: &T, blocks: i64| {
                    let groups = n * ((k + 1023) / 1024);
                    let q8 = T::zeros(0, [groups * super::kernels::MVC_GROUP_BYTES / 4, 1, 1, 1]);
                    EXTRA.with(|e| e.borrow_mut().push((5, q8)));
                    THEN.with(|t| *t.borrow_mut() = Some((kernel, blocks, -2000 - width)));
                    run(gpu, "k_mul_mv_q8", srcs, dst, [0.0; 8], [0; 6], n * (k / 32), 1, 0).bytes
                };
                let alone: Vec<Vec<u8>> = (0..3)
                    .map(|j| {
                        let dst = T::zeros(0, [rows[j], n, 1, 1]);
                        let blocks = rows[j] / per_block * passes;
                        launch([Some(&ws[j]), Some(&x), None, None], &dst, blocks)
                    })
                    .collect();
                for of in [2usize, 3] {
                    // The second and third write past the first, one after another.
                    let dst = T::zeros(0, [rows[0], n, 2, 1]);
                    let starts = [0, rows[0] * n * 4, (rows[0] + rows[1]) * n * 4];
                    for (j, slot) in super::kernels::MVC_FOLLOWERS.into_iter().enumerate() {
                        if j + 1 < of {
                            let follower = (slot, starts[j + 1], rows[j + 1] * 4);
                            FOLLOWERS.with(|f| f.borrow_mut().push(follower));
                        }
                    }
                    let third = (of == 3).then_some(&ws[2]);
                    let blocks = rows[..of].iter().sum::<i64>() / per_block * passes;
                    let got = launch([Some(&ws[0]), Some(&x), Some(&ws[1]), third], &dst, blocks);
                    for j in 0..of {
                        let at = starts[j] as usize;
                        let mine = &got[at..at + alone[j].len()];
                        assert!(mine == alone[j], "type {ty}, {kernel}, matmul {j} of {of}");
                    }
                    let end = starts[of - 1] as usize + alone[of - 1].len();
                    assert!(got[end..].iter().all(|b| *b == 0), "wrote past the matmuls");
                }
            }
        }
    });
}

/// Purpose: This function gives how far a dot product may be off when
/// `k_mul_mv_q8` rounds its column: each 32 values to a 127th of their largest,
/// so each is off by at most half that.
fn byte_rounding(row: &[f64], column: &[f64]) -> f64 {
    let mut off = 0.0;
    for (w, x) in row.chunks(32).zip(column.chunks(32)) {
        let step = x.iter().fold(0.0f64, |m, v| m.max(v.abs())) / 127.0;
        off += w.iter().map(|v| v.abs()).sum::<f64>() * step / 2.0;
    }
    off
}

/// A prompt's matmul in bytes, `k_mul_mm_q8` for both repacked layouts and
/// `k_mul_mm_blocks`, matches the CPU within the rounding of its columns, with a last tile of rows and of tokens
/// only partly full, and writes nothing past them.
#[test]
fn byte_mul_mat_matches_the_cpu_for_every_layout_it_reads() {
    with_gpu(|gpu| {
        let mut rng = Rng(83);
        let (tall, wide) = (super::kernels::MMQ_ROWS, super::kernels::MMQ_COLS);
        let width = super::kernels::MMQ_THREADS;
        for (ty, k, rows, n) in [
            (Q4_K_R, 1280i64, 150i64, 90i64),
            (Q4_K_R, 256, 64, 2),
            (Q6_K_R, 1280, 150, 90),
            (Q6_K_R, 2304, 16, 65),
            (2, 1856, 150, 90),
            (2, 2688, 64, 3),
            (2, 64, 16, 65),
            (3, 1856, 150, 90),
            (6, 3712, 70, 90),
            (8, 2688, 150, 90),
            (8, 32, 64, 2),
        ] {
            let w = weights(&mut rng, ty, [k, rows, 1, 1]);
            let x = T::f32s([k, n, 1, 1], &rng.floats(k * n));
            let dst = T::zeros(0, [rows, n, 1, 1]);
            let blocks = super::kernels::BLOCKS_OF_32.iter().any(|(t, _)| *t == ty);
            let kernel = if blocks { "k_mul_mm_blocks" } else { "k_mul_mm_q8" };
            let tiles = ((rows + tall - 1) / tall) * ((n + wide - 1) / wide);
            let groups = n * ((k + 1023) / 1024);
            let q8 = T::zeros(0, [groups * super::kernels::MVC_GROUP_BYTES / 4, 1, 1, 1]);
            EXTRA.with(|e| e.borrow_mut().push((5, q8)));
            THEN.with(|t| *t.borrow_mut() = Some((kernel, tiles, -2000 - width)));
            let srcs = [Some(&w), Some(&x), None, None];
            let out = run(gpu, "k_mul_mv_q8", srcs, &dst, [0.0; 8], [0; 6], n * (k / 32), 1, 0);
            for r in 0..rows {
                let wr = w.row(r, 0, 0);
                for c in 0..n {
                    let xr = x.row(c, 0, 0);
                    let want: f64 = wr.iter().zip(&xr).map(|(a, b)| a * b).sum();
                    let mag: f64 = wr.iter().zip(&xr).map(|(a, b)| (a * b).abs()).sum();
                    let rounding = byte_rounding(&wr, &xr);
                    close(
                        &format!("type {ty} k {k} row {r} token {c}"),
                        out.get([r, c, 0, 0]),
                        want,
                        rounding * 1.01 + mag * 1e-5 + 1e-6,
                    );
                }
            }
        }
    });
}

/// The tensor-core matmul a step of many tokens runs matches the CPU for
/// every weight type, with a last tile of rows and of tokens only partly
/// full, within what rounding both sides to f16 allows.
#[test]
fn tensor_core_mul_mat_matches_the_cpu_for_every_weight_type() {
    with_gpu(|gpu| {
        let mut rng = Rng(0x51ED_2702);
        let tile = super::kernels::TC_TILE;
        for &(ty, name, k) in TYPES {
            let (rows, n) = (70i64, 90i64);
            let w = weights(&mut rng, ty, [k, rows, 1, 1]);
            let x = T::f32s([k, n, 1, 1], &rng.floats(k * n));
            let dst = T::zeros(0, [rows, n, 1, 1]);
            let tiles = ((rows + tile - 1) / tile) * ((n + tile - 1) / tile);
            let out = run(
                gpu,
                "k_mul_mm_tc",
                [Some(&w), Some(&x), None, None],
                &dst,
                [0.0; 8],
                [0; 6],
                tiles,
                -3,
                0,
            );
            for r in 0..rows {
                let wr = w.row(r, 0, 0);
                for c in 0..n {
                    let xr = x.row(c, 0, 0);
                    let want: f64 = wr.iter().zip(&xr).map(|(a, b)| a * b).sum();
                    let mag: f64 = wr.iter().zip(&xr).map(|(a, b)| (a * b).abs()).sum();
                    close(
                        &format!("k_mul_mm_tc {name} row {r} token {c}"),
                        out.get([r, c, 0, 0]),
                        want,
                        mag * 2e-3 + 1e-5,
                    );
                }
            }
        }
    });
}

#[test]
fn mul_mat_reads_f16_and_bf16_activations() {
    with_gpu(|gpu| {
        let mut rng = Rng(7);
        for xt in [1, 30] {
            for n in [1, 3] {
                let (k, rows) = (256, 33);
                let w = weights(&mut rng, 12, [k, rows, 1, 1]);
                let x = T::floats(xt, [k, n, 1, 1], &rng.floats(k * n));
                let dst = T::zeros(0, [rows, n, 1, 1]);
                let (kernel, count, per) =
                    if n == 1 { ("k_mul_mat", rows, 32) } else { ("k_mul_mm", 2, 0) };
                let out = run(
                    gpu,
                    kernel,
                    [Some(&w), Some(&x), None, None],
                    &dst,
                    [0.0; 8],
                    [0; 6],
                    count,
                    per,
                    0,
                );
                for r in 0..rows {
                    for c in 0..n {
                        let want: f64 =
                            w.row(r, 0, 0).iter().zip(x.row(c, 0, 0)).map(|(a, b)| a * b).sum();
                        close(&format!("{kernel} x type {xt}"), out.get([r, c, 0, 0]), want, 1e-3);
                    }
                }
            }
        }
    });
}

#[test]
fn get_rows_decodes_every_weight_type() {
    with_gpu(|gpu| {
        let mut rng = Rng(11);
        for &(ty, name, k) in TYPES {
            let table = weights(&mut rng, ty, [k, 9, 1, 1]);
            let ids = [4, 0, 8, 4];
            let rows = T::i32s([4, 1, 1, 1], &ids);
            let dst = T::zeros(0, [k, 4, 1, 1]);
            let out = run(
                gpu,
                "k_get_rows",
                [Some(&table), Some(&rows), None, None],
                &dst,
                [0.0; 8],
                [0; 6],
                k * 4,
                1,
                0,
            );
            for (r, id) in ids.iter().enumerate() {
                let want = table.row(*id as i64, 0, 0);
                for (c, v) in want.iter().enumerate() {
                    close(
                        &format!("get_rows {name} [{c}, {r}]"),
                        out.get([c as i64, r as i64, 0, 0]),
                        *v,
                        v.abs() * 1e-6 + 1e-7,
                    );
                }
            }
        }
    });
}

/// The `per` code that launches a norm as the step does: a block for every
/// row, as wide as the plan gives for rows of `n` values.
fn norm_launch(n: i64) -> i64 {
    -2000 - crate::infer::plan::norm_threads(n)
}

#[test]
fn rms_norm_matches_the_cpu() {
    with_gpu(|gpu| {
        let mut rng = Rng(3);
        let eps = 1e-6f32;
        let floats = [eps, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        // Rows narrower than a block, wider, and not a multiple of 32.
        for (n, rows) in [(128i64, 6i64), (1000, 5), (5120, 3)] {
            let x = T::f32s([n, rows, 1, 1], &rng.floats(n * rows));
            let res = T::f32s([n, rows, 1, 1], &rng.floats(n * rows));
            let w = T::f32s([n, 1, 1, 1], &rng.floats(n));
            let dst = T::zeros(0, [n, rows, 1, 1]);
            let sum = T::zeros(0, [n, rows, 1, 1]);
            // Plain; with a weight after; with a residual before, its sum kept
            // or not.
            for (weight, residual, keep) in [
                (false, false, false),
                (true, false, false),
                (true, true, true),
                (false, true, false),
            ] {
                let srcs = [
                    Some(&x),
                    weight.then_some(&w),
                    residual.then_some(&res),
                    keep.then_some(&sum),
                ];
                let out =
                    run(gpu, "k_rms_norm", srcs, &dst, floats, [0; 6], rows, norm_launch(n), 0);
                let what = format!("rms_norm n {n} weight {weight} residual {residual}");
                for r in 0..rows {
                    let row: Vec<f64> = (0..n)
                        .map(|c| {
                            let v = x.get([c, r, 0, 0]);
                            if residual { v + res.get([c, r, 0, 0]) } else { v }
                        })
                        .collect();
                    let mean = row.iter().map(|v| v * v).sum::<f64>() / n as f64;
                    let scale = 1.0 / (mean + eps as f64).sqrt();
                    for (c, v) in row.iter().enumerate() {
                        let c = c as i64;
                        let want = v * scale * if weight { w.get([c, 0, 0, 0]) } else { 1.0 };
                        close(&what, out.get([c, r, 0, 0]), want, 1e-4);
                    }
                }
            }
        }
    });
}

/// A row of packed f32s is normed with all its loads in flight; the same
/// values held as f16 go through the loop. Both give the same bits.
#[test]
fn a_norm_gives_the_same_bits_on_both_paths() {
    with_gpu(|gpu| {
        let mut rng = Rng(6);
        let floats = [1e-6f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        // Fewer values than threads, 4 a thread, 5, 8, and more than 8.
        for n in [20i64, 128, 1000, 3072, 4096, 5120, 8192, 9000] {
            let rows = 3i64;
            // Exact in an f16 with every bit of it used, so a sum rounds and
            // shows the order it was added in.
            let half = |v: &f32| {
                let v = if v.abs() < 0.001 { 0.001 } else { *v };
                f32::from_bits(v.to_bits() & !0x1FFF)
            };
            let halves = |rng: &mut Rng, len: i64| -> Vec<f32> {
                rng.floats(len).iter().map(half).collect()
            };
            let (x, res) = (halves(&mut rng, n * rows), halves(&mut rng, n * rows));
            let w = halves(&mut rng, n);
            let normed = |ty: i64, slot: usize, residual: bool| {
                let wide = [n, rows, 1, 1];
                let (x, res) = (T::floats(ty, wide, &x), T::floats(ty, wide, &res));
                let w = T::floats(ty, [n, 1, 1, 1], &w);
                let (sum, dst) = (T::zeros(0, wide), T::zeros(0, wide));
                let srcs = [Some(&x), Some(&w), residual.then_some(&res), residual.then_some(&sum)];
                READ_SLOT.with(|r| r.set(Some(slot)));
                run(gpu, "k_rms_norm", srcs, &dst, floats, [0; 6], rows, norm_launch(n), 0).bytes
            };
            assert!(normed(0, 4, false) == normed(1, 4, false), "n {n}, no residual");
            assert!(normed(0, 4, true) == normed(1, 4, true), "n {n}, with a residual");
            assert!(normed(0, 3, true) == normed(1, 3, true), "n {n}, the kept sum");
        }
    });
}

/// A norm that adds a residual writes the sum, src0 + src2, into src3, as the
/// `add` it replaces did, for the later ops that read it.
#[test]
fn a_norm_that_adds_a_residual_keeps_the_sum() {
    with_gpu(|gpu| {
        let mut rng = Rng(4);
        let (n, rows) = (1000i64, 3i64);
        let x = T::f32s([n, rows, 1, 1], &rng.floats(n * rows));
        let res = T::f32s([n, rows, 1, 1], &rng.floats(n * rows));
        let sum = T::zeros(0, [n, rows, 1, 1]);
        let dst = T::zeros(0, [n, rows, 1, 1]);
        let floats = [1e-6f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        READ_SLOT.with(|r| r.set(Some(3)));
        let srcs = [Some(&x), None, Some(&res), Some(&sum)];
        let got = run(gpu, "k_rms_norm", srcs, &dst, floats, [0; 6], rows, norm_launch(n), 0);
        for r in 0..rows {
            for c in 0..n {
                let want = x.get([c, r, 0, 0]) + res.get([c, r, 0, 0]);
                close("the kept sum", got.get([c, r, 0, 0]), want, 1e-6);
            }
        }
    });
}

#[test]
fn rope_matches_the_cpu_in_both_modes() {
    with_gpu(|gpu| {
        let mut rng = Rng(5);
        // [head dim, heads, tokens]: positions far into a long context.
        let (d, heads, tokens) = (128i64, 3i64, 4i64);
        let pos = [0i32, 1, 1000, 4095];
        let base = 1_000_000f64;
        for mode in [0i64, 2] {
            let x = T::f32s([d, heads, tokens, 1], &rng.floats(d * heads * tokens));
            let p = T::i32s([tokens, 1, 1, 1], &pos);
            let dst = T::zeros(0, [d, heads, tokens, 1]);
            let floats = [base as f32, 1.0, 1.0, base.log2() as f32, 0.0, 0.0, 0.0, 0.0];
            let out = run(
                gpu,
                "k_rope",
                [Some(&x), Some(&p), None, None],
                &dst,
                floats,
                [d, mode, 0, 0, 0, 0],
                d * heads * tokens,
                1,
                0,
            );
            for t in 0..tokens {
                for h in 0..heads {
                    let row = x.row(h, t, 0);
                    for pair in 0..d / 2 {
                        let (a, b) =
                            if mode == 2 { (pair, pair + d / 2) } else { (2 * pair, 2 * pair + 1) };
                        let theta =
                            pos[t as usize] as f64 * base.powf(-2.0 * pair as f64 / d as f64);
                        let (s, c) = theta.sin_cos();
                        let (x0, x1) = (row[a as usize], row[b as usize]);
                        // f32 itself holds theta near 4095 only to about 2^-12.
                        let tol = 2e-3;
                        close(
                            &format!("rope mode {mode} pos {} first", pos[t as usize]),
                            out.get([a, h, t, 0]),
                            x0 * c - x1 * s,
                            tol,
                        );
                        close(
                            &format!("rope mode {mode} pos {} second", pos[t as usize]),
                            out.get([b, h, t, 0]),
                            x0 * s + x1 * c,
                            tol,
                        );
                    }
                }
            }
        }
    });
}

/// `kv.slide` turns cached keys back with `k_rope` itself: one position, -d,
/// read at stride 0 for every cell. Keys roped at positions p and then turned
/// by -d must match keys roped at p - d, in f16 as the cache holds them.
#[test]
fn rope_turns_cached_keys_back_by_a_shift() {
    with_gpu(|gpu| {
        let mut rng = Rng(23);
        let (d, heads, cells) = (128i64, 2i64, 5i64);
        let pos = [300i32, 301, 302, 2000, 4095];
        let shift = 150i32;
        let base = 1_000_000f64;
        let floats = [base as f32, 1.0, 1.0, base.log2() as f32, 0.0, 0.0, 0.0, 0.0];
        for mode in [0i64, 2] {
            let raw = rng.floats(d * heads * cells);
            let x = T::floats(1, [d, heads, cells, 1], &raw);
            let rope = |src: &T, p: &T| {
                let dst = T::zeros(1, [d, heads, cells, 1]);
                run(
                    gpu,
                    "k_rope",
                    [Some(src), Some(p), None, None],
                    &dst,
                    floats,
                    [d, mode, 0, 0, 0, 0],
                    d * heads * cells,
                    1,
                    0,
                )
            };
            let cached = rope(&x, &T::i32s([cells, 1, 1, 1], &pos));
            let mut back = T::i32s([1, 1, 1, 1], &[-shift]);
            back.ne = [cells, 1, 1, 1];
            back.nb = [0; 4];
            let turned = rope(&cached, &back);
            let moved: Vec<i32> = pos.iter().map(|p| p - shift).collect();
            let want = rope(&x, &T::i32s([cells, 1, 1, 1], &moved));
            for c in 0..cells {
                for h in 0..heads {
                    for e in 0..d {
                        // Two f16 roundings against one.
                        close(
                            &format!("mode {mode} cell {c} head {h} value {e}"),
                            turned.get([e, h, c, 0]),
                            want.get([e, h, c, 0]),
                            4e-3,
                        );
                    }
                }
            }
        }
    });
}

/// Purpose: This function builds an attention op's fourth source: each
/// token's position, the last cell it sees.
fn positions(tokens: i64, last: impl Fn(i64) -> i64) -> T {
    let all: Vec<i32> = (0..tokens).map(|t| last(t) as i32).collect();
    T::i32s([tokens, 1, 1, 1], &all)
}

#[test]
fn flash_attention_matches_a_softmax_on_the_cpu() {
    with_gpu(|gpu| {
        let mut rng = Rng(13);
        // Grouped heads: four query heads share each of two KV heads.
        let (d, tokens, heads, kv_heads, cells, used) = (128i64, 3i64, 8i64, 2i64, 64i64, 40i64);
        let q = T::f32s([d, tokens, heads, 1], &rng.floats(d * tokens * heads));
        let k = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
        let v = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
        // Each token sees the cells up to its own position, 37 + t.
        let sees = |t: i64| 37 + t;
        let m = positions(tokens, sees);
        let dst = T::zeros(0, [d, heads, tokens, 1]);
        let scale = 1.0 / (d as f32).sqrt();
        let floats = [scale, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let out = run(
            gpu,
            "k_flash_attn",
            [Some(&q), Some(&k), Some(&v), Some(&m)],
            &dst,
            floats,
            [0; 6],
            tokens * heads,
            -1,
            used,
        );
        for t in 0..tokens {
            for h in 0..heads {
                let hk = h / (heads / kv_heads);
                let qr = q.row(t, h, 0);
                let mut s = Vec::new();
                for j in 0..used {
                    if j > sees(t) {
                        continue;
                    }
                    let kr = k.row(j, hk, 0);
                    s.push((j, qr.iter().zip(&kr).map(|(a, b)| a * b).sum::<f64>() * scale as f64));
                }
                let max = s.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
                let denom: f64 = s.iter().map(|x| (x.1 - max).exp()).sum();
                for e in 0..d {
                    let want: f64 = s
                        .iter()
                        .map(|(j, x)| (x - max).exp() / denom * v.get([e, *j, hk, 0]))
                        .sum();
                    close(
                        &format!("attention token {t} head {h} value {e}"),
                        out.get([e, h, t, 0]),
                        want,
                        1e-4,
                    );
                }
            }
        }
    });
}

/// The tiled attention a step of many tokens runs matches a softmax on the
/// CPU: grouped heads, a last tile only partly full, tokens that see
/// different cells, and cells past those in use, for two head widths.
#[test]
fn tiled_flash_attention_matches_a_softmax_on_the_cpu() {
    with_gpu(|gpu| {
        let mut rng = Rng(29);
        for d in [128i64, 64] {
            let (tokens, heads, kv_heads, cells, used) = (70i64, 8i64, 2i64, 128i64, 110i64);
            let q = T::f32s([d, tokens, heads, 1], &rng.floats(d * tokens * heads));
            let k = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
            let v = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
            // Token t sees the cells up to 39 + t, past `used` for the last ones.
            let sees = |t: i64, j: i64| j <= 39 + t;
            let m = positions(tokens, |t| 39 + t);
            let dst = T::zeros(0, [d, heads, tokens, 1]);
            let scale = 1.0 / (d as f32).sqrt();
            // The last cut leaves a piece with no cells.
            for (kernel, per_block, per, tol, pieces) in [
                ("k_flash_attn_tile", super::kernels::FA_TOKENS, -2, 1e-4, 1),
                ("k_flash_attn_tc", super::kernels::FAT_TOKENS, -4, 3e-3, 1),
                ("k_flash_attn_tc", super::kernels::FAT_TOKENS, -4, 3e-3, 2),
                ("k_flash_attn_tc", super::kernels::FAT_TOKENS, -4, 3e-3, 5),
                ("k_flash_attn_tc_128", super::kernels::FAT_TOKENS, -4, 3e-3, 1),
                ("k_flash_attn_tc_128", super::kernels::FAT_TOKENS, -4, 3e-3, 2),
            ] {
                if kernel.ends_with("_128") && d != 128 {
                    continue;
                }
                let tiles = (tokens + per_block - 1) / per_block;
                join_pieces(pieces, heads, tokens, d);
                let out = run(
                    gpu,
                    kernel,
                    [Some(&q), Some(&k), Some(&v), Some(&m)],
                    &dst,
                    [scale, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0; 6],
                    heads * tiles * pieces,
                    per,
                    used,
                );
                for t in 0..tokens {
                    for h in 0..heads {
                        let hk = h / (heads / kv_heads);
                        let qr = q.row(t, h, 0);
                        let s: Vec<(i64, f64)> = (0..used)
                            .filter(|&j| sees(t, j))
                            .map(|j| {
                                (
                                    j,
                                    qr.iter()
                                        .zip(&k.row(j, hk, 0))
                                        .map(|(a, b)| a * b)
                                        .sum::<f64>()
                                        * scale as f64,
                                )
                            })
                            .collect();
                        let max = s.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
                        let denom: f64 = s.iter().map(|x| (x.1 - max).exp()).sum();
                        for e in 0..d {
                            let want: f64 = s
                                .iter()
                                .map(|(j, x)| (x - max).exp() / denom * v.get([e, *j, hk, 0]))
                                .sum();
                            close(
                                &format!("{kernel} d {d} token {t} head {h} value {e}"),
                                out.get([e, h, t, 0]),
                                want,
                                tol,
                            );
                        }
                    }
                }
            }
        }
    });
}

/// Every attention kernel reads a cache that spills: cells from the split on
/// in a second buffer, whose address ints 1 and 2 carry, as host memory's
/// would be. The output matches the same cache in one buffer.
#[test]
fn attention_reads_a_cache_that_spills() {
    with_gpu(|gpu| {
        let mut rng = Rng(37);
        let (d, tokens, heads, kv_heads, cells, used, split) =
            (128i64, 70i64, 8i64, 2i64, 128i64, 110i64, 50i64);
        let q = T::f32s([d, tokens, heads, 1], &rng.floats(d * tokens * heads));
        let kv = |rng: &mut Rng| rng.floats(d * cells * kv_heads);
        let (kf, vf) = (kv(&mut rng), kv(&mut rng));
        // A cache laid out as dovata lays one out, a row of every head per cell,
        // cut at `split`: the first cells, and the rest in a buffer of their own.
        let part = |f: &[f32], from: i64, n: i64| {
            let mut v = Vec::new();
            for h in 0..kv_heads {
                for c in from..from + n {
                    let at = ((h * cells + c) * d) as usize;
                    v.extend_from_slice(&f[at..at + d as usize]);
                }
            }
            let mut t = T::floats(1, [d, n, kv_heads, 1], &v);
            // Cell-major, as the cache is: heads within a row.
            let row = d * kv_heads * 2;
            t.nb = [2, row, d * 2, row * n];
            let mut bytes = vec![0u8; (row * n) as usize];
            for h in 0..kv_heads {
                for c in 0..n {
                    for e in 0..d {
                        let src = (((h * n + c) * d + e) * 2) as usize;
                        let dst = (c * row + h * d * 2 + e * 2) as usize;
                        bytes[dst..dst + 2].copy_from_slice(&t.bytes[src..src + 2]);
                    }
                }
            }
            t.bytes = bytes;
            t
        };
        let m = positions(tokens, |t| 39 + t);
        let dst = T::zeros(0, [d, heads, tokens, 1]);
        let fl = [1.0 / (d as f32).sqrt(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let parts = super::kernels::ATTN_PARTS;
        for (kernel, count, per) in [
            ("k_flash_attn_tile", heads * 3, -2),
            ("k_flash_attn_tc", heads * 2, -4),
            ("k_flash_attn", heads * tokens, -1),
            ("k_attn_part", kv_heads * parts * tokens, -5),
        ] {
            split_then(kernel, heads, tokens, d);
            let one = run(
                gpu,
                kernel,
                [Some(&q), Some(&part(&kf, 0, cells)), Some(&part(&vf, 0, cells)), Some(&m)],
                &dst,
                fl,
                [0; 6],
                count,
                per,
                used,
            );
            EXTRA.with(|e| {
                e.borrow_mut().extend([
                    (1, part(&kf, split, cells - split)),
                    (2, part(&vf, split, cells - split)),
                ])
            });
            split_then(kernel, heads, tokens, d);
            // The view of a cache that spills still spans every cell; its own
            // buffer holds only those before the split.
            let first = |f: &[f32]| {
                let mut t = part(f, 0, split);
                t.ne[1] = cells;
                t
            };
            let two = run(
                gpu,
                kernel,
                [Some(&q), Some(&first(&kf)), Some(&first(&vf)), Some(&m)],
                &dst,
                fl,
                [split, 0, 0, 0, 0, 0],
                count,
                per,
                used,
            );
            for i in 0..(d * heads * tokens) {
                let at = [i % d, (i / d) % heads, i / (d * heads), 0];
                close(&format!("{kernel} split value {at:?}"), two.get(at), one.get(at), 1e-6);
            }
        }
    });
}

/// Every attention kernel reads a sequence through its page table: the
/// cache's 16-cell pages shuffled, the table in int 3 and the page's log2 in
/// int 4, with and without a spill past the split. The output matches the
/// same cells in order. See design/dovata-paged-kv.md.
#[test]
fn attention_reads_cells_through_a_page_table() {
    with_gpu(|gpu| {
        let mut rng = Rng(53);
        let (d, tokens, heads, kv_heads, cells, used, split) =
            (128i64, 70i64, 8i64, 2i64, 128i64, 110i64, 50i64);
        let (page, shift) = (16i64, 4i64);
        // Logical page i is physical page table[i].
        let table: Vec<i32> = vec![5, 2, 7, 0, 3, 6, 1, 4];
        let phys = |l: i64| table[(l / page) as usize] as i64 * page + l % page;
        let q = T::f32s([d, tokens, heads, 1], &rng.floats(d * tokens * heads));
        let kv = |rng: &mut Rng| rng.floats(d * cells * kv_heads);
        let (kf, vf) = (kv(&mut rng), kv(&mut rng));
        // The same cells, each at its physical place.
        let shuffle = |f: &[f32]| {
            let mut out = vec![0f32; f.len()];
            for h in 0..kv_heads {
                for l in 0..cells {
                    let (src, dst) =
                        (((h * cells + l) * d) as usize, ((h * cells + phys(l)) * d) as usize);
                    out[dst..dst + d as usize].copy_from_slice(&f[src..src + d as usize]);
                }
            }
            out
        };
        let (pk, pv) = (shuffle(&kf), shuffle(&vf));
        let part = |f: &[f32], from: i64, n: i64| {
            let mut v = Vec::new();
            for h in 0..kv_heads {
                for c in from..from + n {
                    let at = ((h * cells + c) * d) as usize;
                    v.extend_from_slice(&f[at..at + d as usize]);
                }
            }
            let mut t = T::floats(1, [d, n, kv_heads, 1], &v);
            let row = d * kv_heads * 2;
            t.nb = [2, row, d * 2, row * n];
            let mut bytes = vec![0u8; (row * n) as usize];
            for h in 0..kv_heads {
                for c in 0..n {
                    for e in 0..d {
                        let src = (((h * n + c) * d + e) * 2) as usize;
                        let dst = (c * row + h * d * 2 + e * 2) as usize;
                        bytes[dst..dst + 2].copy_from_slice(&t.bytes[src..src + 2]);
                    }
                }
            }
            t.bytes = bytes;
            t
        };
        let m = positions(tokens, |t| 39 + t);
        let tab = page_table(&vec![(table.clone(), used); tokens as usize]);
        let dst = T::zeros(0, [d, heads, tokens, 1]);
        let fl = [1.0 / (d as f32).sqrt(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let parts = super::kernels::ATTN_PARTS;
        for (kernel, count, per) in [
            ("k_flash_attn_tile", heads * 3, -2),
            ("k_flash_attn_tc", heads * 2, -4),
            ("k_flash_attn", heads * tokens, -1),
            ("k_attn_part", kv_heads * parts * tokens, -5),
        ] {
            split_then(kernel, heads, tokens, d);
            let one = run(
                gpu,
                kernel,
                [Some(&q), Some(&part(&kf, 0, cells)), Some(&part(&vf, 0, cells)), Some(&m)],
                &dst,
                fl,
                [0; 6],
                count,
                per,
                used,
            );
            EXTRA.with(|e| e.borrow_mut().push((3, tab.clone())));
            split_then(kernel, heads, tokens, d);
            let paged = run(
                gpu,
                kernel,
                [Some(&q), Some(&part(&pk, 0, cells)), Some(&part(&pv, 0, cells)), Some(&m)],
                &dst,
                fl,
                [0, 0, 0, 0, shift, 0],
                count,
                per,
                used,
            );
            EXTRA.with(|e| {
                e.borrow_mut().extend([
                    (1, part(&pk, split, cells - split)),
                    (2, part(&pv, split, cells - split)),
                    (3, tab.clone()),
                ])
            });
            split_then(kernel, heads, tokens, d);
            let first = |f: &[f32]| {
                let mut t = part(f, 0, split);
                t.ne[1] = cells;
                t
            };
            let spilled = run(
                gpu,
                kernel,
                [Some(&q), Some(&first(&pk)), Some(&first(&pv)), Some(&m)],
                &dst,
                fl,
                [split, 0, 0, 0, shift, 0],
                count,
                per,
                used,
            );
            for i in 0..(d * heads * tokens) {
                let at = [i % d, (i / d) % heads, i / (d * heads), 0];
                close(&format!("{kernel} paged value {at:?}"), paged.get(at), one.get(at), 1e-6);
                close(
                    &format!("{kernel} paged, spilled {at:?}"),
                    spilled.get(at),
                    one.get(at),
                    1e-6,
                );
            }
        }
    });
}

/// Purpose: This function readies the next `run` of `k_attn_part`, and does
/// nothing for any other kernel: its scratch, the partial softmaxes, as int
/// 5, and `k_attn_merge` after it, one block per head and token.
/// A batch step's attention: each query token is a sequence of its own,
/// with its own pages in one shared cache and its own length, and reads only
/// its own cells. `k_flash_attn` and the split attention, over five
/// sequences at once, match each sequence run alone over its cells in order.
#[test]
fn batch_attention_reads_each_tokens_own_sequence() {
    with_gpu(|gpu| {
        let mut rng = Rng(61);
        let (d, heads, kv_heads, page, shift) = (128i64, 8i64, 2i64, 16i64, 4i64);
        let lens = [7i64, 40, 100, 16, 63];
        let b = lens.len() as i64;
        // Each sequence's pages, from one shuffled pool of sixteen.
        let pool: Vec<i32> = vec![9, 3, 14, 0, 7, 12, 5, 1, 15, 10, 2, 8, 13, 4, 11, 6];
        let mut rows = Vec::new();
        let mut next = 0;
        for &l in &lens {
            let n = ((l + page - 1) / page) as usize;
            rows.push((pool[next..next + n].to_vec(), l));
            next += n;
        }
        let cells = pool.len() as i64 * page;
        let (kf, vf) = (rng.floats(d * cells * kv_heads), rng.floats(d * cells * kv_heads));
        // A cache tensor of the given cells, packed along each cell.
        let pack = |f: &[f32], which: &[i64]| {
            let n = which.len() as i64;
            let mut v = Vec::new();
            for h in 0..kv_heads {
                for &c in which {
                    let at = ((h * cells + c) * d) as usize;
                    v.extend_from_slice(&f[at..at + d as usize]);
                }
            }
            let mut t = T::floats(1, [d, n, kv_heads, 1], &v);
            let row = d * kv_heads * 2;
            t.nb = [2, row, d * 2, row * n];
            let mut bytes = vec![0u8; (row * n) as usize];
            for h in 0..kv_heads {
                for c in 0..n {
                    for e in 0..d {
                        let src = (((h * n + c) * d + e) * 2) as usize;
                        let dst = (c * row + h * d * 2 + e * 2) as usize;
                        bytes[dst..dst + 2].copy_from_slice(&t.bytes[src..src + 2]);
                    }
                }
            }
            t.bytes = bytes;
            t
        };
        let all: Vec<i64> = (0..cells).collect();
        let (pk, pv) = (pack(&kf, &all), pack(&vf, &all));
        let qf = rng.floats(d * b * heads);
        let q = T::f32s([d, b, heads, 1], &qf);
        // Each token is its own sequence's last.
        let m = positions(b, |t| lens[t as usize] - 1);
        let fl = [1.0 / (d as f32).sqrt(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let parts = super::kernels::ATTN_PARTS;
        let longest = *lens.iter().max().unwrap();
        for (kernel, per_token, per) in
            [("k_flash_attn", heads, -1), ("k_attn_part", kv_heads * parts, -5)]
        {
            EXTRA.with(|e| e.borrow_mut().push((3, page_table(&rows))));
            split_then(kernel, heads, b, d);
            let dst = T::zeros(0, [d, heads, b, 1]);
            let batch = run(
                gpu,
                kernel,
                [Some(&q), Some(&pk), Some(&pv), Some(&m)],
                &dst,
                fl,
                [0, 0, 0, 0, shift, 0],
                per_token * b,
                per,
                longest,
            );
            for (t, (pages, l)) in rows.iter().enumerate() {
                let mine: Vec<i64> =
                    (0..*l).map(|c| pages[(c / page) as usize] as i64 * page + c % page).collect();
                let mut qt = Vec::new();
                for h in 0..heads {
                    let at = ((h * b + t as i64) * d) as usize;
                    qt.extend_from_slice(&qf[at..at + d as usize]);
                }
                let q1 = T::f32s([d, 1, heads, 1], &qt);
                let m1 = positions(1, |_| *l - 1);
                split_then(kernel, heads, 1, d);
                let dst1 = T::zeros(0, [d, heads, 1, 1]);
                let alone = run(
                    gpu,
                    kernel,
                    [Some(&q1), Some(&pack(&kf, &mine)), Some(&pack(&vf, &mine)), Some(&m1)],
                    &dst1,
                    fl,
                    [0; 6],
                    per_token,
                    per,
                    *l,
                );
                for i in 0..(d * heads) {
                    let (e, h) = (i % d, i / d);
                    close(
                        &format!("{kernel} sequence {t} value {e} of head {h}"),
                        batch.get([e, h, t as i64, 0]),
                        alone.get([e, h, 0, 0]),
                        1e-5,
                    );
                }
            }
        }
    });
}

/// Purpose: This function builds an attention op's page table as the step
/// writes it: for each query token, where its sequence's pages start and the
/// cells it holds, then each token's pages (design/dovata-batching.md).
fn page_table(rows: &[(Vec<i32>, i64)]) -> T {
    let n = rows.len();
    let mut words: Vec<i32> = Vec::new();
    let mut at = 2 * n;
    for (pages, _) in rows {
        words.push(at as i32);
        at += pages.len();
    }
    words.extend(rows.iter().map(|(_, cells)| *cells as i32));
    for (pages, _) in rows {
        words.extend(pages);
    }
    T::i32s([words.len() as i64, 1, 1, 1], &words)
}

/// Purpose: This function makes the next `run`, of `k_flash_attn_tc` over a cache
/// cut into `pieces`, join them after, as the step does; nothing for one piece.
fn join_pieces(pieces: i64, heads: i64, tokens: i64, dv: i64) {
    if pieces == 1 {
        return;
    }
    let n = heads * tokens * pieces * (dv + 2);
    EXTRA.with(|e| e.borrow_mut().push((5, T::zeros(0, [n, 1, 1, 1]))));
    JOINS.with(|j| j.set(pieces));
    THEN.with(|t| *t.borrow_mut() = Some(("k_flash_attn_join", heads * tokens, -5)));
}

fn split_then(kernel: &str, heads: i64, tokens: i64, dv: i64) {
    if kernel != "k_attn_part" {
        return;
    }
    let n = heads * tokens * super::kernels::ATTN_PARTS * (dv + 2);
    EXTRA.with(|e| e.borrow_mut().push((5, T::zeros(0, [n, 1, 1, 1]))));
    THEN.with(|t| *t.borrow_mut() = Some(("k_attn_merge", heads * tokens, -5)));
}

/// A step of one token's attention split along the cache, `k_attn_part` then
/// `k_attn_merge`, matches a softmax on the CPU: query heads one, two and five
/// to a KV head, the last a group past `SPLIT_GROUP`; heads 128 and 64 wide;
/// cells past the token; and caches from a few cells, most pieces empty, to thousands.
#[test]
fn split_attention_for_one_token_matches_a_softmax_on_the_cpu() {
    with_gpu(|gpu| {
        let mut rng = Rng(43);
        for (d, heads, kv_heads, cells, used) in [
            (128i64, 16i64, 8i64, 3000i64, 2500i64),
            (128, 40, 8, 700, 650),
            (64, 4, 4, 300, 5),
            (128, 8, 2, 64, 64),
        ] {
            let q = T::f32s([d, 1, heads, 1], &rng.floats(d * heads));
            let k = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
            let v = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
            // The cells in use past the token itself are another's.
            let last = used - 1 - used / 9;
            let sees = |j: i64| j <= last;
            let m = positions(1, |_| last);
            let dst = T::zeros(0, [d, heads, 1, 1]);
            let scale = 1.0 / (d as f32).sqrt();
            let group = heads / kv_heads;
            let subs = (group + super::kernels::SPLIT_GROUP - 1) / super::kernels::SPLIT_GROUP;
            split_then("k_attn_part", heads, 1, d);
            let out = run(
                gpu,
                "k_attn_part",
                [Some(&q), Some(&k), Some(&v), Some(&m)],
                &dst,
                [scale, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0; 6],
                kv_heads * subs * super::kernels::ATTN_PARTS,
                -5,
                used,
            );
            for h in 0..heads {
                let hk = h / group;
                let qr = q.row(0, h, 0);
                let s: Vec<(i64, f64)> = (0..used)
                    .filter(|&j| sees(j))
                    .map(|j| {
                        let dot: f64 = qr.iter().zip(&k.row(j, hk, 0)).map(|(a, b)| a * b).sum();
                        (j, dot * scale as f64)
                    })
                    .collect();
                let max = s.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
                let denom: f64 = s.iter().map(|x| (x.1 - max).exp()).sum();
                for e in 0..d {
                    let want: f64 = s
                        .iter()
                        .map(|(j, x)| (x - max).exp() / denom * v.get([e, *j, hk, 0]))
                        .sum();
                    close(
                        &format!(
                            "split d {d} heads {heads}/{kv_heads} used {used} head {h} value {e}"
                        ),
                        out.get([e, h, 0, 0]),
                        want,
                        1e-4,
                    );
                }
            }
        }
    });
}

/// A q8_0 or q4_0 cache: `set_rows` quantizes each row a step writes, block
/// by block as ggml does, and the attention kernels read it back through the
/// same blocks, matching a softmax on the CPU over the decoded values.
#[test]
fn a_quantized_cache_is_written_and_attended() {
    with_gpu(|gpu| {
        let mut rng = Rng(41);
        let (d, kv_heads, cells, tokens, heads) = (128i64, 2i64, 40i64, 3i64, 4i64);
        let row = d * kv_heads;
        for (ty, step) in [(8i64, 1.0 / 127.0), (2, 1.0 / 8.0)] {
            // Write every cell with set_rows, from f32 rows, in reverse order.
            let write = |rng: &mut Rng| {
                let src = T::f32s([row, cells, 1, 1], &rng.floats(row * cells));
                let idx: Vec<i64> = (0..cells).rev().collect();
                let ids = T::i64s([cells, 1, 1, 1], &idx);
                let dst = T::zeros(ty, [row, cells, 1, 1]);
                let out = run(
                    gpu,
                    "k_set_rows",
                    [Some(&dst), Some(&src), Some(&ids), None],
                    &dst,
                    [0.0; 8],
                    [0; 6],
                    row * cells,
                    1,
                    0,
                );
                for c in 0..cells {
                    let (got, want) = (out.row(cells - 1 - c, 0, 0), src.row(c, 0, 0));
                    let amax = want.iter().fold(0f64, |m, x| m.max(x.abs()));
                    for (g, w) in got.iter().zip(&want) {
                        close(&format!("set_rows type {ty} cell {c}"), *g, *w, amax * step + 1e-6);
                    }
                }
                out
            };
            let (k, v) = (write(&mut rng), write(&mut rng));
            // The cache as attention reads it: [D, cells, KV heads], a row per cell.
            let view = |t: &T| {
                let mut t = t.clone();
                let block = if ty == 8 { 34 } else { 18 };
                let head = d / 32 * block;
                t.ne = [d, cells, kv_heads, 1];
                t.nb = [block, head * kv_heads, head, head * kv_heads * cells];
                t
            };
            let (kq, vq) = (view(&k), view(&v));
            let q = T::f32s([d, tokens, heads, 1], &rng.floats(d * tokens * heads));
            let m = positions(tokens, |_| cells - 1);
            let dst = T::zeros(0, [d, heads, tokens, 1]);
            let scale = 1.0 / (d as f32).sqrt();
            let fl = [scale, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            for (kernel, count, per) in
                [("k_flash_attn_tile", heads, -2), ("k_flash_attn", heads * tokens, -1)]
            {
                let out = run(
                    gpu,
                    kernel,
                    [Some(&q), Some(&kq), Some(&vq), Some(&m)],
                    &dst,
                    fl,
                    [0; 6],
                    count,
                    per,
                    cells,
                );
                for t in 0..tokens {
                    for h in 0..heads {
                        let hk = h / (heads / kv_heads);
                        let qr = q.row(t, h, 0);
                        let kr = |c: i64| {
                            k.row(c, 0, 0)[(hk * d) as usize..((hk + 1) * d) as usize].to_vec()
                        };
                        let vr = |c: i64| {
                            v.row(c, 0, 0)[(hk * d) as usize..((hk + 1) * d) as usize].to_vec()
                        };
                        let s: Vec<f64> = (0..cells)
                            .map(|c| {
                                qr.iter().zip(&kr(c)).map(|(a, b)| a * b).sum::<f64>()
                                    * scale as f64
                            })
                            .collect();
                        let max = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let den: f64 = s.iter().map(|x| (x - max).exp()).sum();
                        for e in 0..d {
                            let want: f64 = (0..cells)
                                .map(|c| (s[c as usize] - max).exp() / den * vr(c)[e as usize])
                                .sum();
                            close(
                                &format!("{kernel} type {ty} token {t} head {h} value {e}"),
                                out.get([e, h, t, 0]),
                                want,
                                1e-4,
                            );
                        }
                    }
                }
            }
        }
    });
}

#[test]
fn the_elementwise_ops_match_the_cpu() {
    with_gpu(|gpu| {
        let mut rng = Rng(17);
        let (n, rows) = (64i64, 6i64);
        let a = T::f32s([n, rows, 1, 1], &rng.floats(n * rows));
        let b = T::f32s([n, rows, 1, 1], &rng.floats(n * rows));
        // A weight row broadcast over every row, as a norm's weight is.
        let w = T::f32s([n, 1, 1, 1], &rng.floats(n));
        let dst = T::zeros(0, [n, rows, 1, 1]);
        let all = n * rows;
        let mul =
            run(gpu, "k_mul", [Some(&a), Some(&w), None, None], &dst, [0.0; 8], [0; 6], all, 1, 0);
        let add =
            run(gpu, "k_add", [Some(&a), Some(&b), None, None], &dst, [0.0; 8], [0; 6], all, 1, 0);
        let glu = run(
            gpu,
            "k_swiglu",
            [Some(&a), Some(&b), None, None],
            &dst,
            [0.0; 8],
            [0; 6],
            all,
            1,
            0,
        );
        let half = T::zeros(1, [n, rows, 1, 1]);
        let cpy =
            run(gpu, "k_cpy", [Some(&a), None, None, None], &half, [0.0; 8], [0; 6], all, 1, 0);
        for r in 0..rows {
            for c in 0..n {
                let (x, y, z) = (a.get([c, r, 0, 0]), b.get([c, r, 0, 0]), w.get([c, 0, 0, 0]));
                close("mul", mul.get([c, r, 0, 0]), x * z, 1e-6);
                close("add", add.get([c, r, 0, 0]), x + y, 1e-6);
                close("swiglu", glu.get([c, r, 0, 0]), x / (1.0 + (-x).exp()) * y, 1e-5);
                close("cpy to f16", cpy.get([c, r, 0, 0]), f16_val(f16_bits(x as f32)) as f64, 0.0);
            }
        }
        // set_rows: two rows written into a cache of 10 cells, at cells 7 and 2.
        let cache = T::zeros(1, [n, 10, 1, 1]);
        let src = T::f32s([n, 2, 1, 1], &rng.floats(n * 2));
        let at = T::i64s([2, 1, 1, 1], &[7, 2]);
        let out = run(
            gpu,
            "k_set_rows",
            [Some(&cache), Some(&src), Some(&at), None],
            &cache,
            [0.0; 8],
            [0; 6],
            n * 2,
            1,
            0,
        );
        for c in 0..n {
            close(
                "set_rows cell 7",
                out.get([c, 7, 0, 0]),
                f16_val(f16_bits(src.get([c, 0, 0, 0]) as f32)) as f64,
                0.0,
            );
            close(
                "set_rows cell 2",
                out.get([c, 2, 0, 0]),
                f16_val(f16_bits(src.get([c, 1, 0, 0]) as f32)) as f64,
                0.0,
            );
            close("set_rows cell 0", out.get([c, 0, 0, 0]), 0.0, 0.0);
        }
    });
}

#[test]
fn the_routing_ops_match_the_cpu() {
    with_gpu(|gpu| {
        let mut rng = Rng(23);
        // A router's rows: 128 experts, as Qwen3-30B-A3B has, for 5 tokens.
        let (n, rows) = (128i64, 5i64);
        let vals: Vec<f32> = rng.floats(n * rows).iter().map(|v| v * 6.0).collect();
        let logits = T::f32s([n, rows, 1, 1], &vals);
        let dst = T::zeros(0, [n, rows, 1, 1]);
        let probs = run(
            gpu,
            "k_soft_max",
            [Some(&logits), None, None, None],
            &dst,
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0; 6],
            rows,
            threads::GROUP,
            0,
        );
        for r in 0..rows {
            let row: Vec<f64> = (0..n).map(|c| logits.get([c, r, 0, 0]) * 0.5).collect();
            let big = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = row.iter().map(|x| (x - big).exp()).sum();
            for c in 0..n {
                let want = (row[c as usize] - big).exp() / sum;
                close(&format!("soft_max row {r} col {c}"), probs.get([c, r, 0, 0]), want, 1e-6);
            }
        }
        // argsort, both ways, with a tie: equal values keep their order.
        let mut tied = vals.clone();
        tied[3] = tied[70];
        let src = T::f32s([n, rows, 1, 1], &tied);
        for order in [0i64, 1] {
            let out = run(
                gpu,
                "k_argsort",
                [Some(&src), None, None, None],
                &T::zeros(26, [n, rows, 1, 1]),
                [0.0; 8],
                [order, 0, 0, 0, 0, 0],
                rows,
                threads::GROUP,
                0,
            );
            for r in 0..rows {
                let mut want: Vec<i32> = (0..n as i32).collect();
                let v = |i: i32| src.get([i as i64, r, 0, 0]);
                want.sort_by(|&a, &b| {
                    let o = v(a).partial_cmp(&v(b)).unwrap();
                    if order == 1 { o.reverse() } else { o }
                });
                let got: Vec<i32> = (0..n as usize)
                    .map(|c| {
                        let off = c * 4 + r as usize * n as usize * 4;
                        i32::from_le_bytes(out.bytes[off..off + 4].try_into().unwrap())
                    })
                    .collect();
                assert_eq!(got, want, "argsort order {order} row {r}");
            }
        }
        // sum_rows, clamp and div, as the router normalizes its top weights.
        let (u, t) = (8i64, 6i64);
        let w = T::f32s([u, t, 1, 1], &rng.floats(u * t));
        let sums = run(
            gpu,
            "k_sum_rows",
            [Some(&w), None, None, None],
            &T::zeros(0, [1, t, 1, 1]),
            [0.0; 8],
            [0; 6],
            t,
            threads::GROUP,
            0,
        );
        for r in 0..t {
            let want: f64 = (0..u).map(|c| w.get([c, r, 0, 0])).sum();
            close(&format!("sum_rows row {r}"), sums.get([0, r, 0, 0]), want, 1e-5);
        }
        let all = u * t;
        let clamped = run(
            gpu,
            "k_clamp",
            [Some(&w), None, None, None],
            &T::zeros(0, [u, t, 1, 1]),
            [-0.25, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0; 6],
            all,
            1,
            0,
        );
        let quot = run(
            gpu,
            "k_div",
            [Some(&w), Some(&sums), None, None],
            &T::zeros(0, [u, t, 1, 1]),
            [0.0; 8],
            [0; 6],
            all,
            1,
            0,
        );
        for r in 0..t {
            for c in 0..u {
                let x = w.get([c, r, 0, 0]);
                close("clamp", clamped.get([c, r, 0, 0]), x.max(-0.25), 0.0);
                let want = x / sums.get([0, r, 0, 0]);
                close("div", quot.get([c, r, 0, 0]), want, want.abs() * 1e-6);
            }
        }
    });
}

/// Purpose: This function makes the experts each of `t` tokens picks, `u` of
/// `e`, laid out as the router's top-k view lays them out: the first `u` of
/// each token's `e` sorted indices, so a token's ids are `4 * e` bytes apart.
/// Expert 0 and expert `e - 2` are picked by every token, more than one tile
/// of 32 holds, and expert `e - 1` by none.
fn expert_ids(rng: &mut Rng, u: i64, t: i64, e: i64) -> T {
    let mut full = Vec::new();
    for _ in 0..t {
        let mut row: Vec<i32> = vec![0, (e - 2) as i32];
        while (row.len() as i64) < u {
            let x = (rng.next() % (e as u64 - 1)) as i32;
            if !row.contains(&x) {
                row.push(x);
            }
        }
        for x in 0..e as i32 {
            if !row.contains(&x) {
                row.push(x);
            }
        }
        full.extend(row);
    }
    let mut ids = T::i32s([e, t, 1, 1], &full);
    ids.ne = [u, t, 1, 1];
    ids.nb = [4, 4 * e, 4 * e * t, 4 * e * t];
    ids
}

/// Purpose: This function gives the blocks `k_mul_mm_id` runs for `e` experts of
/// `rows` rows.
fn expert_blocks(rows: i64, e: i64) -> i64 {
    (rows as u64).div_ceil(super::kernels::TC_TILE as u64) as i64 * e
}

/// Purpose: This function checks `mul_mat_id` of each weight type against the
/// CPU, for `t` tokens, with b's columns shared by every expert slot (`b` 1,
/// as the up and gate projections read) or one per slot (`b` `u`, as the down
/// projection reads), through `k_mul_mat_id` and through `k_mul_mm_id`.
fn check_mul_mat_id(t: i64, tiled: bool) {
    with_gpu(|gpu| {
        let mut rng = Rng(0x51_7CC1_B727_220A);
        let (u, e, rows) = (4i64, 8i64, 70i64);
        // The tensor cores multiply f16, as in k_mul_mm_tc's check.
        let rounding = if tiled { 2e-3 } else { 1e-5 };
        for &(ty, name, k) in TYPES {
            let w = weights(&mut rng, ty, [k, rows, e, 1]);
            let ids = expert_ids(&mut rng, u, t, e);
            let id = |s: i64, tok: i64| {
                let off = (s * ids.nb[0] + tok * ids.nb[1]) as usize;
                i32::from_le_bytes(ids.bytes[off..off + 4].try_into().unwrap()) as i64
            };
            for b in [1, u] {
                let x = T::f32s([k, b, t, 1], &rng.floats(k * b * t));
                let dst = T::zeros(0, [rows, u, t, 1]);
                let (kernel, count, per) = if tiled {
                    ("k_mul_mm_id", expert_blocks(rows, e), -3)
                } else {
                    ("k_mul_mat_id", rows * u * t, threads::GROUP)
                };
                let out = run(
                    gpu,
                    kernel,
                    [Some(&w), Some(&x), Some(&ids), None],
                    &dst,
                    [0.0; 8],
                    [0; 6],
                    count,
                    per,
                    0,
                );
                for tok in 0..t {
                    for s in 0..u {
                        let xr = x.row(s % b, tok, 0);
                        for r in 0..rows {
                            let wr = w.row(r, id(s, tok), 0);
                            let want: f64 = wr.iter().zip(&xr).map(|(a, c)| a * c).sum();
                            let mag: f64 = wr.iter().zip(&xr).map(|(a, c)| (a * c).abs()).sum();
                            close(
                                &format!("{kernel} {name} b {b} row {r} slot {s} token {tok}"),
                                out.get([r, s, tok, 0]),
                                want,
                                mag * rounding + 1e-5,
                            );
                        }
                    }
                }
            }
        }
    });
}

/// A layer's first expert matmul, given a row of pick counts as int 0, adds
/// each expert its tokens picked to it, once a pick, in both kernels; given
/// none, it counts nothing.
#[test]
fn an_expert_matmul_counts_its_picks() {
    with_gpu(|gpu| {
        let mut rng = Rng(11);
        let (u, e, rows, k) = (4i64, 8i64, 70i64, 96i64);
        let w = weights(&mut rng, 8, [k, rows, e, 1]);
        for (t, tiled) in [(1i64, false), (45, false), (45, true)] {
            let ids = expert_ids(&mut rng, u, t, e);
            let mut want = vec![0i64; e as usize];
            for tok in 0..t {
                for sl in 0..u {
                    let off = (sl * ids.nb[0] + tok * ids.nb[1]) as usize;
                    let id = i32::from_le_bytes(ids.bytes[off..off + 4].try_into().unwrap());
                    want[id as usize] += 1;
                }
            }
            let x = T::f32s([k, 1, t, 1], &rng.floats(k * t));
            let dst = T::zeros(0, [rows, u, t, 1]);
            let (kernel, count, per) = if tiled {
                ("k_mul_mm_id", expert_blocks(rows, e), -3)
            } else {
                ("k_mul_mat_id", rows * u * t, threads::GROUP)
            };
            // Counts start at 5, as a row other steps have added to.
            EXTRA.with(|x| x.borrow_mut().push((0, T::i32s([e, 1, 1, 1], &vec![5; e as usize]))));
            READ_INT.with(|r| r.set(Some(0)));
            let srcs = [Some(&w), Some(&x), Some(&ids), None];
            let got = run(gpu, kernel, srcs, &dst, [0.0; 8], [0; 6], count, per, 0);
            for (id, n) in want.iter().enumerate() {
                let off = id * 4;
                let c = i32::from_le_bytes(got.bytes[off..off + 4].try_into().unwrap());
                assert_eq!(c as i64, n + 5, "{kernel}, {t} tokens: expert {id}'s picks");
            }
        }
    });
}

/// An expert matmul over experts dovata split between VRAM and host memory finds
/// each through its table, int 1: here the experts are stored in another order,
/// and the table says where each is.
#[test]
fn an_expert_matmul_finds_its_experts_through_their_table() {
    with_gpu(|gpu| {
        let mut rng = Rng(12);
        let (u, e, rows) = (4i64, 8i64, 70i64);
        for &(ty, name, k) in TYPES {
            let w = weights(&mut rng, ty, [k, rows, e, 1]);
            let stride = w.nb[2] as usize;
            // Expert j is stored at place (3 j + 1) mod 8.
            let place = |j: i64| (3 * j + 1) % e;
            let mut moved = w.clone();
            for j in 0..e {
                let (from, to) = (j as usize * stride, place(j) as usize * stride);
                moved.bytes[to..to + stride].copy_from_slice(&w.bytes[from..from + stride]);
            }
            for (t, tiled) in [(1i64, false), (45, true)] {
                let ids = expert_ids(&mut rng, u, t, e);
                let x = T::f32s([k, 1, t, 1], &rng.floats(k * t));
                let dst = T::zeros(0, [rows, u, t, 1]);
                let (kernel, count, per) = if tiled {
                    ("k_mul_mm_id", expert_blocks(rows, e), -3)
                } else {
                    ("k_mul_mat_id", rows * u * t, threads::GROUP)
                };
                let srcs = [Some(&w), Some(&x), Some(&ids), None];
                let want = run(gpu, kernel, srcs, &dst, [0.0; 8], [0; 6], count, per, 0);
                EXPERT_TABLE.with(|tb| {
                    *tb.borrow_mut() = (0..e).map(|j| place(j) * stride as i64).collect()
                });
                let srcs = [Some(&moved), Some(&x), Some(&ids), None];
                let got = run(gpu, kernel, srcs, &dst, [0.0; 8], [0; 6], count, per, 0);
                assert_eq!(got.bytes, want.bytes, "{kernel} {name}: through the table");
            }
        }
    });
}

#[test]
fn mul_mat_id_of_one_token_matches_the_cpu_for_every_weight_type() {
    check_mul_mat_id(1, false);
}

#[test]
fn mul_mat_id_of_many_tokens_matches_the_cpu_for_every_weight_type() {
    check_mul_mat_id(45, true);
    check_mul_mat_id(45, false);
    check_mul_mat_id(2, true);
}

/// `k_mul_mm_id_blocks`, a prompt's expert matmul in bytes, matches the CPU within
/// the rounding of its columns, with a column for each
/// token and one for each pick, and with tiles exactly full and barely started.
#[test]
fn byte_mul_mat_id_matches_the_cpu_for_every_layout_it_reads() {
    with_gpu(|gpu| {
        let mut rng = Rng(89);
        let (u, e, rows) = (4i64, 8i64, 70i64);
        for (ty, k) in [(2i64, 1856i64), (2, 32), (3, 1856), (6, 96), (8, 96)] {
            let w = weights(&mut rng, ty, [k, rows, e, 1]);
            for (t, b) in [(2i64, 1i64), (45, u), (64, 1), (65, u), (150, 1)] {
                let ids = expert_ids(&mut rng, u, t, e);
                let x = T::f32s([k, b, t, 1], &rng.floats(k * b * t));
                let dst = T::zeros(0, [rows, u, t, 1]);
                let groups = b * t * ((k + 1023) / 1024);
                let q8 = T::zeros(0, [groups * super::kernels::MVC_GROUP_BYTES / 4, 1, 1, 1]);
                EXTRA.with(|x| x.borrow_mut().push((5, q8)));
                let width = super::kernels::TC_THREADS;
                let then = ("k_mul_mm_id_blocks", expert_blocks(rows, e), -2000 - width);
                THEN.with(|t| *t.borrow_mut() = Some(then));
                let srcs = [Some(&w), Some(&x), Some(&ids), None];
                let threads = b * t * (k / 32);
                let out = run(gpu, "k_mul_mv_q8", srcs, &dst, [0.0; 8], [0; 6], threads, 1, 0);
                for (tok, s) in (0..t).flat_map(|tok| (0..u).map(move |s| (tok, s))) {
                    let off = (s * ids.nb[0] + tok * ids.nb[1]) as usize;
                    let id = i32::from_le_bytes(ids.bytes[off..off + 4].try_into().unwrap());
                    let xr = x.row(s % b, tok, 0);
                    for r in 0..rows {
                        let wr = w.row(r, i64::from(id), 0);
                        let want: f64 = wr.iter().zip(&xr).map(|(a, c)| a * c).sum();
                        let mag: f64 = wr.iter().zip(&xr).map(|(a, c)| (a * c).abs()).sum();
                        close(
                            &format!("type {ty} k {k} row {r} slot {s} token {tok} of {t}"),
                            out.get([r, s, tok, 0]),
                            want,
                            byte_rounding(&wr, &xr) * 1.01 + mag * 1e-5 + 1e-6,
                        );
                    }
                }
            }
        }
    });
}

/// An expert every token picks fills a tile of 64 columns exactly, spills one
/// column into the next, and takes three tiles.
#[test]
fn mul_mm_id_matches_the_cpu_when_an_expert_fills_its_tiles() {
    for tokens in [64, 65, 150] {
        check_mul_mat_id(tokens, true);
    }
}

/// Every kernel the plan names is one the tests above reach, so a kernel added
/// to the plan without a check here is noticed.
/// `k_unary` matches the CPU for each of its functions, far from 0 on both
/// sides too.
#[test]
fn the_unary_ops_match_the_cpu() {
    use crate::infer::plan::unary;
    with_gpu(|gpu| {
        let vals: Vec<f32> = (0..300).map(|i| (i as f32 - 150.0) * 0.2).collect();
        let a = T::f32s([100, 3, 1, 1], &vals);
        let dst = T::zeros(0, [100, 3, 1, 1]);
        let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
        let ops: [(i64, &dyn Fn(f64) -> f64); 5] = [
            (unary::SILU, &|x| x * sigmoid(x)),
            (unary::RELU, &|x| x.max(0.0)),
            (unary::SQR, &|x| x * x),
            (unary::SIGMOID, &sigmoid),
            (unary::SCALE, &|x| x * 2.5 + 0.5),
        ];
        for (op, want) in ops {
            let floats = [2.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let ints = [op, 0, 0, 0, 0, 0];
            let out =
                run(gpu, "k_unary", [Some(&a), None, None, None], &dst, floats, ints, 300, 1, 0);
            for r in 0..3 {
                for c in 0..100 {
                    let want = want(a.get([c, r, 0, 0]));
                    let what = format!("unary {op} of {}", a.get([c, r, 0, 0]));
                    close(&what, out.get([c, r, 0, 0]), want, want.abs() * 2e-6 + 1e-7);
                }
            }
        }
    });
}

/// Purpose: This function gives the step's input that names each token's rows
/// of state: the row read and the row written.
fn state_rows(rows: &[(i32, i32)]) -> T {
    let flat: Vec<i32> = rows.iter().flat_map(|r| [r.0, r.1]).collect();
    T::i32s([2, rows.len() as i64, 1, 1], &flat)
}

/// Purpose: This function runs a Mamba kernel over `rows`' tokens and gives
/// back its output and its state after.
fn run_ssm(
    gpu: &Gpu,
    kernel: &str,
    srcs: [Option<&T>; 4],
    dst: &T,
    groups: i64,
    rows: &[(i32, i32)],
) -> (T, T) {
    let per = if kernel == "k_ssm_scan" { threads::GROUP } else { 1 };
    let ints = [groups, 0, 0, 0, 0, 0];
    let once = |slot: Option<usize>| {
        EXTRA.with(|e| e.borrow_mut().push((1, state_rows(rows))));
        READ_SLOT.with(|r| r.set(slot));
        run(gpu, kernel, srcs, dst, [0.0; 8], ints, dst.ne[0], per, 0)
    };
    (once(None), once(Some(0)))
}

/// Purpose: This function gives columns `from` to `to` of a matrix.
fn columns(t: &T, from: i64, to: i64) -> T {
    let mut out = T::zeros(t.ty, [t.ne[0], to - from, 1, 1]);
    let row = t.nb[1];
    out.bytes.copy_from_slice(&t.bytes[(from * row) as usize..(to * row) as usize]);
    out
}

/// Mamba-2's convolution matches the CPU, starts a new sequence from nothing,
/// and leaves its last three tokens in the row it writes and no other.
#[test]
fn ssm_convolution_matches_the_cpu() {
    with_gpu(|gpu| {
        let mut rng = Rng(101);
        let (channels, n) = (150i64, 7i64);
        let x = T::f32s([channels, n, 1, 1], &rng.floats(channels * n));
        let w = T::f32s([4, channels, 1, 1], &rng.floats(4 * channels));
        let state = T::f32s([3, channels, 4, 1], &rng.floats(12 * channels));
        let dst = T::zeros(0, [channels, n, 1, 1]);
        for from in [-1i32, 2] {
            let rows = vec![(from, 1); n as usize];
            let srcs = [Some(&state), Some(&x), Some(&w), None];
            let (y, after) = run_ssm(gpu, "k_ssm_conv", srcs, &dst, 0, &rows);
            for c in 0..channels {
                let mut seen = vec![0.0; 3];
                if from >= 0 {
                    seen = (0..3).map(|j| state.get([j, c, from as i64, 0])).collect();
                }
                seen.extend((0..n).map(|t| x.get([c, t, 0, 0])));
                for t in 0..n {
                    let want: f64 =
                        (0..4).map(|j| seen[(t + j) as usize] * w.get([j, c, 0, 0])).sum();
                    close("conv", y.get([c, t, 0, 0]), want, 1e-5);
                }
                for j in 0..3 {
                    close("last", after.get([j, c, 1, 0]), seen[(n + j) as usize], 0.0);
                    for row in [0, 2, 3] {
                        let was = state.get([j, c, row, 0]);
                        close("another row", after.get([j, c, row, 0]), was, 0.0);
                    }
                }
            }
        }
    });
}

/// The sizes of a small Mamba-2 scan: heads of 5 channels, in 2 groups.
const SCAN_HEADS: i64 = 8;
const SCAN_INNER: i64 = 40;
const SCAN_GROUPS: i64 = 2;

/// Purpose: This struct holds a small Mamba-2 scan's inputs.
struct Scan {
    x: T,
    dt: T,
    a: T,
    state: T,
}

/// Purpose: This function makes the inputs of a scan over `n` tokens, with 6
/// rows of state.
fn scan_inputs(rng: &mut Rng, n: i64) -> Scan {
    let width = SCAN_INNER + 2 * SCAN_GROUPS * 128;
    let dt: Vec<f32> = rng.floats(SCAN_HEADS * n).iter().map(|v| v * 6.0 - 3.0).collect();
    let a: Vec<f32> = rng.floats(SCAN_HEADS).iter().map(|v| -0.5 - v.abs() * 8.0).collect();
    Scan {
        x: T::f32s([width, n, 1, 1], &rng.floats(width * n)),
        dt: T::f32s([SCAN_HEADS, n, 1, 1], &dt),
        a: T::f32s([1, SCAN_HEADS, 1, 1], &a),
        state: T::f32s([128, SCAN_INNER, 6, 1], &rng.floats(128 * SCAN_INNER * 6)),
    }
}

/// Mamba-2's scan matches the CPU from a saved state and from nothing.
#[test]
fn ssm_scan_matches_the_cpu() {
    with_gpu(|gpu| {
        let n = 9i64;
        let s = scan_inputs(&mut Rng(102), n);
        let dst = T::zeros(0, [SCAN_INNER, n, 1, 1]);
        for from in [-1i32, 4] {
            let srcs = [Some(&s.state), Some(&s.x), Some(&s.dt), Some(&s.a)];
            let rows = vec![(from, 2); n as usize];
            let (y, after) = run_ssm(gpu, "k_ssm_scan", srcs, &dst, SCAN_GROUPS, &rows);
            for c in 0..SCAN_INNER {
                let head = c / (SCAN_INNER / SCAN_HEADS);
                let group = head / (SCAN_HEADS / SCAN_GROUPS);
                let b = SCAN_INNER + group * 128;
                let mut state = vec![0.0; 128];
                if from >= 0 {
                    state = (0..128).map(|i| s.state.get([i, c, from as i64, 0])).collect();
                }
                for t in 0..n {
                    let dt = s.dt.get([head, t, 0, 0]).exp().ln_1p();
                    let fade = (dt * s.a.get([0, head, 0, 0])).exp();
                    let mut want = 0.0;
                    for (i, v) in state.iter_mut().enumerate() {
                        let i = i as i64;
                        *v = *v * fade + s.x.get([b + i, t, 0, 0]) * s.x.get([c, t, 0, 0]) * dt;
                        want += *v * s.x.get([b + SCAN_GROUPS * 128 + i, t, 0, 0]);
                    }
                    close("scan", y.get([c, t, 0, 0]), want, 3e-4);
                }
                for (i, v) in state.iter().enumerate() {
                    close("state", after.get([i as i64, c, 2, 0]), *v, 1e-5);
                }
            }
        }
    });
}

/// A sequence's tokens give the same bits read in one step or split between
/// two, and alone or beside other sequences in a batch: what makes a reply the
/// same however its prompt was read.
#[test]
fn ssm_steps_give_the_same_bits_split_or_batched() {
    with_gpu(|gpu| {
        let n = 8i64;
        let s = scan_inputs(&mut Rng(103), n);
        let w = T::f32s([4, s.x.ne[0], 1, 1], &Rng(104).floats(4 * s.x.ne[0]));
        let last = T::f32s([3, s.x.ne[0], 6, 1], &Rng(105).floats(18 * s.x.ne[0]));
        let conv = |state: &T, from: i64, to: i64, rows: &[(i32, i32)]| {
            let x = columns(&s.x, from, to);
            let dst = T::zeros(0, x.ne);
            run_ssm(gpu, "k_ssm_conv", [Some(state), Some(&x), Some(&w), None], &dst, 0, rows)
        };
        let scan = |state: &T, from: i64, to: i64, rows: &[(i32, i32)]| {
            let (x, dt) = (columns(&s.x, from, to), columns(&s.dt, from, to));
            let dst = T::zeros(0, [SCAN_INNER, to - from, 1, 1]);
            let srcs = [Some(state), Some(&x), Some(&dt), Some(&s.a)];
            run_ssm(gpu, "k_ssm_scan", srcs, &dst, SCAN_GROUPS, rows)
        };
        type Step<'a> = &'a dyn Fn(&T, i64, i64, &[(i32, i32)]) -> (T, T);
        let kernels: [(&T, Step); 2] = [(&last, &conv), (&s.state, &scan)];
        for (state, step) in kernels {
            // Split after 5 tokens, the second part from the first's row into
            // another, so the first's is a saved state.
            let (whole, after) = step(state, 0, n, &[(3, 3); 8]);
            let (one, between) = step(state, 0, 5, &[(3, 0); 5]);
            let (two, end) = step(&between, 5, n, &[(0, 1); 3]);
            assert!(whole.bytes == [one.bytes, two.bytes].concat(), "the split changed a token");
            let row = state.nb[2] as usize;
            let of = |t: &T, r: usize| t.bytes[r * row..(r + 1) * row].to_vec();
            assert!(of(&after, 3) == of(&end, 1), "the split changed the state");
            assert!(of(&between, 0) == of(&end, 0), "the saved state changed");
            // One token each for three sequences, in place, against alone.
            let (batch, after) = step(state, 0, 3, &[(5, 5), (0, 0), (2, 2)]);
            for (j, r) in [(0i64, 5usize), (1, 0), (2, 2)] {
                let (alone, own) = step(state, j, j + 1, &[(r as i32, r as i32)]);
                assert!(columns(&batch, j, j + 1).bytes == alone.bytes, "member {j} differs");
                assert!(of(&after, r) == of(&own, r), "member {j}'s state differs");
            }
        }
    });
}

#[test]
fn every_kernel_is_checked() {
    let src = include_str!("tests.rs");
    for name in KERNELS {
        assert!(src.matches(&format!("\"{name}\"")).count() >= 1, "no check runs {name}");
    }
}

/// Purpose: This function times a kernel: the mean of `reps` launches, after
/// one to warm up, in microseconds.
#[allow(clippy::too_many_arguments)]
fn time_kernel(
    gpu: &Gpu,
    kernel: &str,
    srcs: [Option<&T>; 4],
    dst: &T,
    count: i64,
    per: i64,
    reps: u32,
) -> f64 {
    time_kernel_cells(gpu, kernel, srcs, dst, count, per, 0, reps)
}

/// Purpose: This function times a kernel as [`time_kernel`], with `cells` KV
/// cells in use.
#[allow(clippy::too_many_arguments)]
fn time_kernel_cells(
    gpu: &Gpu,
    kernel: &str,
    srcs: [Option<&T>; 4],
    dst: &T,
    count: i64,
    per: i64,
    cells: i64,
    reps: u32,
) -> f64 {
    // SAFETY: as `run`, launching the same kernel `reps` times.
    unsafe {
        let mut words = [0i64; abi::WORDS];
        let mut bufs = Vec::new();
        let mut host = std::ptr::null_mut();
        for (slot, t) in srcs.iter().map(|s| s.cloned()).chain([Some(dst.clone())]).enumerate() {
            let Some(t) = t else { continue };
            if slot == 0 && HOST_SRC0.with(|h| h.get()) {
                // Page-locked, and with unified addressing its host address is
                // its device address.
                assert_eq!((gpu.alloc_host)(&mut host, t.bytes.len().max(16)), 0);
                std::ptr::copy_nonoverlapping(t.bytes.as_ptr(), host, t.bytes.len());
                words[0] = host as i64;
                let b = abi::tensor(0);
                words[b..b + 4].copy_from_slice(&t.ne);
                words[b + 4..b + 8].copy_from_slice(&t.nb);
                words[b + 8] = t.ty;
                continue;
            }
            let mut p = 0u64;
            assert_eq!((gpu.alloc)(&mut p, t.bytes.len().max(16)), 0);
            assert_eq!((gpu.htod)(p, t.bytes.as_ptr(), t.bytes.len()), 0);
            bufs.push(p);
            words[slot] = p as i64;
            let b = abi::tensor(slot);
            words[b..b + 4].copy_from_slice(&t.ne);
            words[b + 4..b + 8].copy_from_slice(&t.nb);
            words[b + 8] = t.ty;
        }
        let mut at = 0u64;
        assert_eq!((gpu.alloc)(&mut at, 8), 0);
        assert_eq!((gpu.htod)(at, cells.to_le_bytes().as_ptr(), 8), 0);
        bufs.push(at);
        words[abi::INTS + 6] = at as i64;
        words[abi::INTS + 7] = count;
        words[abi::FLOATS] = 0.088f32.to_bits() as i64;
        let name = CString::new(kernel).unwrap();
        let mut f = std::ptr::null_mut();
        assert_eq!((gpu.get_fn)(&mut f, gpu.module, name.as_ptr().cast()), 0);
        let (blocks, width) = match per {
            0 => (count, MM_BLOCK),
            -1 => (count, ATTN_BLOCK),
            -2 => (count, super::kernels::FA_THREADS),
            -3 => (count, super::kernels::TC_THREADS),
            -4 => (count, super::kernels::FAT_THREADS),
            p if p <= -2000 => (count, -p - 2000),
            p if p <= -1000 => {
                let (b, w, sl) = mv_launch(count, p);
                words[abi::INTS + 4] = sl;
                (b, w)
            }
            _ => ((count * per + BLOCK - 1) / BLOCK, BLOCK),
        };
        let sorts = kernel == "k_mul_mm_id";
        if sorts {
            bufs.push(pick_lists(gpu, &mut words));
        }
        let launched = words;
        let mut size = std::mem::size_of_val(&words);
        let mut extra: [*mut u8; 5] = [
            std::ptr::without_provenance_mut::<u8>(1),
            words.as_mut_ptr().cast(),
            std::ptr::without_provenance_mut::<u8>(2),
            (&mut size as *mut usize).cast(),
            std::ptr::null_mut(),
        ];
        let mut go = || {
            if sorts {
                sort_picks(gpu, launched);
            }
            let r = (gpu.launch)(
                f,
                blocks as u32,
                1,
                1,
                width as u32,
                1,
                1,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                extra.as_mut_ptr(),
            );
            assert_eq!(r, 0);
        };
        go();
        assert_eq!((gpu.sync)(), 0);
        let start = std::time::Instant::now();
        for _ in 0..reps {
            go();
        }
        assert_eq!((gpu.sync)(), 0);
        let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(reps);
        for p in bufs {
            (gpu.free)(p);
        }
        if !host.is_null() {
            (gpu.free_host)(host);
        }
        us
    }
}

/// Times every `k_mul_mat` layout, rows a block by warps a block, at Qwen3
/// 0.6B's and 14B's shapes for one token, which is what the plan's choice of
/// layout (`infer::plan::mv_layout`) rests on:
/// `cargo test --release bench_mul_mat_layouts -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_mul_mat_layouts() {
    with_gpu(|gpu| {
        let mut rng = Rng(5);
        let shapes = [
            (1, 1024, 1024),
            (1, 1024, 2048),
            (1, 1024, 3072),
            (1, 3072, 1024),
            (1, 2048, 1024),
            (1, 1024, 151936),
            (1, 5120, 5120),
            (1, 5120, 1024),
            (1, 5120, 1024),
            (1, 5120, 17408),
            (1, 17408, 5120),
            (1, 5120, 151936),
        ];
        for (ty, k, rows) in shapes {
            let w = weights(&mut rng, ty, [k, rows, 1, 1]);
            let gb = w.bytes.len() as f64 / 1e9;
            let x = T::f32s([k, 1, 1, 1], &rng.floats(k));
            let dst = T::zeros(0, [rows, 1, 1, 1]);
            let mut line = format!("type {ty:2} {k:5} x {rows:6}:");
            for r in [4i64, 8] {
                for wp in [1i64, 2, 4] {
                    // wp: the warps that share a group of rows.
                    let name = super::kernels::MV_KERNELS
                        .iter()
                        .find(|m| m.1 == r && m.2 == wp)
                        .unwrap()
                        .0;
                    let srcs = [Some(&w), Some(&x), None, None];
                    let us = time_kernel(gpu, name, srcs, &dst, rows, mv(r, wp), 50);
                    line += &format!(" {r}x{wp} {us:6.1}us {:4.0}", gb / (us / 1e6));
                }
            }
            eprintln!("{line}");
        }
    });
}

/// Times `mul_mat` at Qwen3 0.6B's shapes, one token and a prompt's worth.
/// Run with `cargo test --release bench_ -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_mul_mat() {
    with_gpu(|gpu| {
        let mut rng = Rng(1);
        let shapes = [
            (12, 1024, 1024),
            (12, 1024, 2048),
            (12, 1024, 3072),
            (14, 3072, 1024),
            (14, 1024, 151936),
            // Qwen3 14B's: q and o, k and v, gate and up, down.
            (12, 5120, 5120),
            (12, 5120, 1024),
            (12, 5120, 17408),
            (14, 17408, 5120),
        ];
        let mut total = 0.0;
        for (ty, k, rows) in shapes {
            let w = weights(&mut rng, ty, [k, rows, 1, 1]);
            let gb = w.bytes.len() as f64 / 1e9;
            for n in [1i64, 64] {
                let x = T::f32s([k, n, 1, 1], &rng.floats(k * n));
                let dst = T::zeros(0, [rows, n, 1, 1]);
                let (kernel, count, per) = if n == 1 {
                    ("k_mul_mat", rows, 32)
                } else {
                    ("k_mul_mm", ((rows + 31) / 32) * ((n + 31) / 32), 0)
                };
                let us = time_kernel(
                    gpu,
                    kernel,
                    [Some(&w), Some(&x), None, None],
                    &dst,
                    count,
                    per,
                    50,
                );
                if n == 1 {
                    total += us;
                }
                eprintln!(
                    "{kernel:9} type {ty:2} {k:5} x {rows:6}, {n:3} tokens: {us:9.1} us, {:6.1} GB/s",
                    gb / (us / 1e6)
                );
            }
        }
        eprintln!("one of each, one token: {total:.0} us");
        // What NVIDIA's compiler made of each kernel: CU_FUNC_ATTRIBUTE_NUM_REGS
        // and CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, which is nonzero when it spills.
        let mv: Vec<&str> = super::kernels::MV_KERNELS.iter().map(|m| m.0).collect();
        for name in KERNELS.iter().chain(mv.iter()) {
            let c = CString::new(*name).unwrap();
            let mut f = std::ptr::null_mut();
            // SAFETY: a kernel of the loaded module, and two attributes cuda.h names.
            let (regs, local) = unsafe {
                assert_eq!((gpu.get_fn)(&mut f, gpu.module, c.as_ptr().cast()), 0);
                let (mut r, mut l) = (0, 0);
                (gpu.attr)(&mut r, 4, f);
                (gpu.attr)(&mut l, 3, f);
                (r, l)
            };
            eprintln!("{name:13} {regs:3} registers, {local:5} bytes of local memory");
        }
        // Attention for one token at Qwen3 0.6B's shapes, over a cache that
        // holds 100 and 1000 tokens.
        let (d, heads, kv_heads, cells) = (128i64, 16i64, 8i64, 4096i64);
        let q = T::f32s([d, 1, heads, 1], &rng.floats(d * heads));
        let kc =
            T::floats(1, [d, cells, kv_heads, 1], &vec![0.01; (d * cells * kv_heads) as usize]);
        let m = positions(1, |_| cells - 1);
        let dst = T::zeros(0, [d, heads, 1, 1]);
        for used in [100i64, 1000] {
            let us = {
                // SAFETY: as `time_kernel`, with the cells in use set.
                let t = |c| {
                    time_kernel_cells(
                        gpu,
                        "k_flash_attn",
                        [Some(&q), Some(&kc), Some(&kc), Some(&m)],
                        &dst,
                        heads,
                        -1,
                        c,
                        20,
                    )
                };
                t(used)
            };
            eprintln!("k_flash_attn, one token, {used:4} cells: {us:7.1} us");
        }
        // The floor: a launch of the smallest kernel.
        let a = T::f32s([32, 1, 1, 1], &[0.0; 32]);
        let us = time_kernel(gpu, "k_add", [Some(&a), Some(&a), None, None], &a, 32, 1, 1000);
        eprintln!("a launch of a trivial kernel: {us:.1} us");
    });
}

/// q4_K against its repacked layout, q4_K_r, as `bench_q6k_layouts` does q6_K:
/// `cargo test --release bench_q4k_layouts -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_q4k_layouts() {
    with_gpu(|gpu| {
        let mut rng = Rng(41);
        let pair = |w: &T| (w.clone(), repack(w, dovata::repack::Q4_K_R));
        // Qwen3-30B-A3B's gate experts: 128 experts of 2048 x 768.
        let (e, u, k, rows) = (128i64, 8i64, 2048i64, 768i64);
        let (q, r) = pair(&weights(&mut rng, 12, [k, rows, e, 1]));
        for t in [1i64, 512] {
            let mut picks = Vec::new();
            for _ in 0..t {
                let mut row: Vec<i32> = Vec::new();
                while (row.len() as i64) < u {
                    let x = (rng.next() % e as u64) as i32;
                    if !row.contains(&x) {
                        row.push(x);
                    }
                }
                picks.extend(row);
            }
            let ids = T::i32s([u, t, 1, 1], &picks);
            let x = T::f32s([k, 1, t, 1], &rng.floats(k * t));
            let dst = T::zeros(0, [rows, u, t, 1]);
            let (kernel, count, per) = if t == 1 {
                ("k_mul_mat_id", rows * u * t, threads::GROUP)
            } else {
                ("k_mul_mm_id", expert_blocks(rows, e), -3)
            };
            for host in [false, true] {
                HOST_SRC0.with(|h| h.set(host));
                let a = time_kernel(
                    gpu,
                    kernel,
                    [Some(&q), Some(&x), Some(&ids), None],
                    &dst,
                    count,
                    per,
                    5,
                );
                HOST_SRC0.with(|h| h.set(host));
                let b = time_kernel(
                    gpu,
                    kernel,
                    [Some(&r), Some(&x), Some(&ids), None],
                    &dst,
                    count,
                    per,
                    5,
                );
                HOST_SRC0.with(|h| h.set(false));
                eprintln!(
                    "{kernel:13} {t:3} tokens from {}: q4_K {a:9.0} us, q4_K_r {b:9.0} us, {:4.2}x",
                    if host { "RAM " } else { "VRAM" },
                    a / b
                );
            }
        }
        // A prompt of 512 tokens through 14B's gate projection on the tensor cores.
        let (k, rows, tokens) = (5120i64, 17408i64, 512i64);
        let (q, r) = pair(&weights(&mut rng, 12, [k, rows, 1, 1]));
        let x = T::f32s([k, tokens, 1, 1], &rng.floats(k * tokens));
        let dst = T::zeros(0, [rows, tokens, 1, 1]);
        let tc = super::kernels::TC_TILE;
        let tiles = ((rows + tc - 1) / tc) * ((tokens + tc - 1) / tc);
        for _ in 0..2 {
            let a = time_kernel(
                gpu,
                "k_mul_mm_tc",
                [Some(&q), Some(&x), None, None],
                &dst,
                tiles,
                -3,
                5,
            );
            let b = time_kernel(
                gpu,
                "k_mul_mm_tc",
                [Some(&r), Some(&x), None, None],
                &dst,
                tiles,
                -3,
                5,
            );
            eprintln!(
                "k_mul_mm_tc 5120 x 17408, 512 tokens: q4_K {a:8.0} us, q4_K_r {b:8.0} us, {:4.2}x",
                a / b
            );
        }
    });
}

/// q6_K against its repacked layout, q6_K_r, at the shapes models give it: the
/// best one-token layout for each; the expert kernels for one token and 512, from
/// VRAM and from page-locked host memory; and the tensor cores' prompt tiles:
/// `cargo test --release bench_q6k_layouts -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_q6k_layouts() {
    with_gpu(|gpu| {
        let mut rng = Rng(31);
        let pair = |w: &T| (w.clone(), repack_q6k(w));
        // Qwen3-30B-A3B's q6_K down experts: 128 experts of 768 x 2048.
        let (e, u, k, rows) = (128i64, 8i64, 768i64, 2048i64);
        let (q, r) = pair(&weights(&mut rng, 14, [k, rows, e, 1]));
        for t in [1i64, 512] {
            let mut picks = Vec::new();
            for _ in 0..t {
                let mut row: Vec<i32> = Vec::new();
                while (row.len() as i64) < u {
                    let x = (rng.next() % e as u64) as i32;
                    if !row.contains(&x) {
                        row.push(x);
                    }
                }
                picks.extend(row);
            }
            let ids = T::i32s([u, t, 1, 1], &picks);
            let x = T::f32s([k, u, t, 1], &rng.floats(k * u * t));
            let dst = T::zeros(0, [rows, u, t, 1]);
            let (kernel, count, per) = if t == 1 {
                ("k_mul_mat_id", rows * u * t, threads::GROUP)
            } else {
                ("k_mul_mm_id", expert_blocks(rows, e), -3)
            };
            for host in [false, true] {
                HOST_SRC0.with(|h| h.set(host));
                let a = time_kernel(
                    gpu,
                    kernel,
                    [Some(&q), Some(&x), Some(&ids), None],
                    &dst,
                    count,
                    per,
                    5,
                );
                HOST_SRC0.with(|h| h.set(host));
                let b = time_kernel(
                    gpu,
                    kernel,
                    [Some(&r), Some(&x), Some(&ids), None],
                    &dst,
                    count,
                    per,
                    5,
                );
                HOST_SRC0.with(|h| h.set(false));
                eprintln!(
                    "{kernel:13} {t:3} tokens from {}: q6_K {a:9.0} us, q6_K_r {b:9.0} us, {:4.2}x",
                    if host { "RAM " } else { "VRAM" },
                    a / b
                );
            }
        }
        // A prompt of 512 tokens through 14B's down projection on the tensor cores.
        let (k, rows, tokens) = (17408i64, 5120i64, 512i64);
        let (q, r) = pair(&weights(&mut rng, 14, [k, rows, 1, 1]));
        let x = T::f32s([k, tokens, 1, 1], &rng.floats(k * tokens));
        let dst = T::zeros(0, [rows, tokens, 1, 1]);
        let tc = super::kernels::TC_TILE;
        let tiles = ((rows + tc - 1) / tc) * ((tokens + tc - 1) / tc);
        let a =
            time_kernel(gpu, "k_mul_mm_tc", [Some(&q), Some(&x), None, None], &dst, tiles, -3, 5);
        let b =
            time_kernel(gpu, "k_mul_mm_tc", [Some(&r), Some(&x), None, None], &dst, tiles, -3, 5);
        eprintln!(
            "k_mul_mm_tc 17408 x 5120, 512 tokens: q6_K {a:8.0} us, q6_K_r {b:8.0} us, {:4.2}x",
            a / b
        );
    });
}

/// Purpose: This struct holds a layer of an expert pool on the CPU and the GPU, for tests
/// of the kernels that page its experts.
struct PagedLayer {
    layer: dovata::memplan::PoolLayer,
    /// Each tensor's bytes of one expert.
    strides: [usize; 2],
    /// Each tensor's part of a page.
    parts: [usize; 2],
    /// The tensors, in page-locked host memory.
    host: [*mut u8; 2],
    /// The pool: the pages, the count of pending ones, the tables; then each tensor's
    /// table of addresses, where the layer is, and the picks.
    dev: u64,
    pending_at: usize,
    addrs: usize,
    place: usize,
    ids: usize,
    bytes: usize,
}

impl PagedLayer {
    /// Purpose: This function sets up a layer of `experts` with `pages`, filled as dovata
    /// fills them from id order.
    fn new(gpu: &Gpu, rng: &mut Rng, experts: u32, pages: u32) -> PagedLayer {
        use super::kernels::pool;
        let (strides, parts) = ([4096 + 16, 1600], [0, 4352]);
        let page_bytes = 4352 + 1792;
        let pending_at = pages as usize * page_bytes;
        let mut layer = dovata::memplan::PoolLayer {
            layer: 0,
            experts,
            pages,
            at: 0,
            page_bytes: page_bytes as u64,
            tables: 0,
        };
        layer.tables = pending_at as u64 + 256;
        let addrs = (layer.tables + 4 * layer.words()).next_multiple_of(256) as usize;
        let place = addrs + 2 * 8 * experts as usize;
        let ids = place + 8 * pool::WORDS as usize;
        let bytes = ids + 4 * experts as usize;
        let order: Vec<u16> = (0..experts as u16).collect();
        // SAFETY: allocations of the sizes written, freed by `free`.
        unsafe {
            let mut host = [std::ptr::null_mut(); 2];
            for (h, stride) in host.iter_mut().zip(strides) {
                let data: Vec<u8> =
                    (0..stride * experts as usize).map(|_| rng.next() as u8).collect();
                assert_eq!((gpu.alloc_host)(h, data.len()), 0);
                std::ptr::copy_nonoverlapping(data.as_ptr(), *h, data.len());
            }
            let mut dev = 0u64;
            assert_eq!((gpu.alloc)(&mut dev, bytes), 0);
            let mut all = vec![0u8; bytes];
            for p in 0..pages as usize {
                for t in 0..2 {
                    let from = std::slice::from_raw_parts(host[t].add(p * strides[t]), strides[t]);
                    let to = p * page_bytes + parts[t];
                    all[to..to + strides[t]].copy_from_slice(from);
                }
            }
            let tables = layer.starting_tables(&order);
            let at = layer.tables as usize;
            all[at..at + tables.len()].copy_from_slice(&tables);
            let mut words = vec![0i64; pool::WORDS as usize];
            let dev_at = |at: usize| dev as i64 + at as i64;
            for (i, v) in [
                (pool::EXPERTS, experts.into()),
                (pool::PAGES, pages.into()),
                (pool::POPULAR, layer.popular().into()),
                (pool::TABLES, dev_at(at)),
                (pool::PENDING, dev_at(pending_at)),
                (pool::AT, dev_at(0)),
                (pool::PAGE_BYTES, page_bytes as i64),
                (pool::TENSORS, 2),
                (pool::IN_PAGE, layer.in_page() as i64),
                (pool::LAST, layer.last() as i64),
                (pool::SCORES, layer.scores() as i64),
            ] {
                words[i as usize] = v;
            }
            for t in 0..2 {
                let first = (pool::FIRST_TENSOR + t as i64 * pool::TENSOR_WORDS) as usize;
                let table = addrs + t * 8 * experts as usize;
                let of = [host[t] as i64, strides[t] as i64, parts[t] as i64, dev_at(table)];
                words[first..first + 4].copy_from_slice(&of);
            }
            for (i, w) in words.iter().enumerate() {
                all[place + 8 * i..place + 8 * i + 8].copy_from_slice(&w.to_le_bytes());
            }
            assert_eq!((gpu.htod)(dev, all.as_ptr(), bytes), 0);
            PagedLayer { layer, strides, parts, host, dev, pending_at, addrs, place, ids, bytes }
        }
    }

    /// The kernels' parameters for a token that picked `picks`.
    fn words(&self, picks: &[i32]) -> [i64; abi::WORDS] {
        let mut words = [0i64; abi::WORDS];
        words[2] = (self.dev + self.ids as u64) as i64;
        let b = abi::tensor(2);
        words[b..b + 4].copy_from_slice(&[picks.len() as i64, 1, 1, 1]);
        words[b + 4..b + 8].copy_from_slice(&[4, 4 * picks.len() as i64, 0, 0]);
        words[b + 8] = 26;
        words[abi::INTS + 2] = (self.dev + self.place as u64) as i64;
        words
    }

    /// Purpose: This function runs the kernels for a token that picked `picks`: the swap,
    /// and unless the program is to end there, the fetch and the clearing of the count.
    fn step(&self, gpu: &Gpu, picks: &[i32], ends: bool) {
        let mut words = self.words(picks);
        let threads = super::kernels::POOL_THREADS as u32;
        let launches =
            [(c"k_expert_swap", 1), (c"k_expert_fetch", super::kernels::FETCH_BLOCKS as u32)];
        // SAFETY: writes inside the allocation, and kernels launched with their ABI.
        unsafe {
            let at = self.dev + self.ids as u64;
            assert_eq!((gpu.htod)(at, picks.as_ptr().cast(), 4 * picks.len()), 0);
            for (name, blocks) in launches.into_iter().take(if ends { 1 } else { 2 }) {
                let mut size = std::mem::size_of_val(&words);
                let mut extra: [*mut u8; 5] = [
                    std::ptr::without_provenance_mut::<u8>(1),
                    words.as_mut_ptr().cast(),
                    std::ptr::without_provenance_mut::<u8>(2),
                    (&mut size as *mut usize).cast(),
                    std::ptr::null_mut(),
                ];
                let mut f = std::ptr::null_mut();
                assert_eq!((gpu.get_fn)(&mut f, gpu.module, name.as_ptr().cast()), 0);
                let (none, params) = (std::ptr::null_mut(), std::ptr::null_mut());
                let extra = extra.as_mut_ptr();
                let r = (gpu.launch)(f, blocks, 1, 1, threads, 1, 1, 0, none, params, extra);
                assert_eq!(r, 0, "launching {name:?}");
                assert_eq!((gpu.sync)(), 0, "running {name:?}");
            }
            if !ends {
                let none = 0i32.to_le_bytes();
                assert_eq!((gpu.htod)(self.dev + self.pending_at as u64, none.as_ptr(), 4), 0);
            }
        }
    }

    /// The whole of the layer's VRAM.
    fn read(&self, gpu: &Gpu) -> Vec<u8> {
        let mut all = vec![0u8; self.bytes];
        // SAFETY: the allocation's own length.
        unsafe { assert_eq!((gpu.dtoh)(all.as_mut_ptr(), self.dev, self.bytes), 0) };
        all
    }

    /// The expert in each page, from what [`PagedLayer::read`] gave.
    fn in_page(&self, all: &[u8]) -> Vec<i32> {
        let first = (self.layer.tables + 4 * self.layer.in_page()) as usize;
        (0..self.layer.pages as usize).map(|p| i32_at(all, first + 4 * p)).collect()
    }

    /// Asserts that every page holds its expert's bytes, and that the tables of addresses
    /// find `picks` there, or in host memory when they have no page.
    fn check(&self, all: &[u8], picks: &[i32]) {
        let in_page = self.in_page(all);
        let mut sorted = in_page.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), in_page.len(), "an expert has one page: {in_page:?}");
        let page_bytes = self.layer.page_bytes as usize;
        for t in 0..2 {
            let stride = self.strides[t];
            // SAFETY: the tensor's own bytes, which nothing writes.
            let expert = |e: i32| unsafe {
                std::slice::from_raw_parts(self.host[t].add(e as usize * stride), stride)
            };
            for (p, e) in in_page.iter().enumerate() {
                let at = p * page_bytes + self.parts[t];
                assert!(all[at..at + stride] == *expert(*e), "page {p} holds expert {e}");
            }
            for e in picks {
                let at = self.addrs + 8 * (t * self.layer.experts as usize + *e as usize);
                let addr = u64::from_le_bytes(all[at..at + 8].try_into().unwrap());
                let want = match in_page.iter().position(|x| x == e) {
                    Some(p) => self.dev + (p * page_bytes + self.parts[t]) as u64,
                    None => self.host[t] as u64 + (*e as usize * stride) as u64,
                };
                assert_eq!(addr, want, "where the matmul finds expert {e} of tensor {t}");
            }
        }
    }

    fn free(self, gpu: &Gpu) {
        // SAFETY: allocated by `new`, and no kernel is running.
        unsafe {
            (gpu.free)(self.dev);
            for h in self.host {
                (gpu.free_host)(h);
            }
        }
    }
}

/// The i32 at byte `at`.
fn i32_at(all: &[u8], at: usize) -> i32 {
    i32::from_le_bytes(all[at..at + 4].try_into().unwrap())
}

/// Purpose: This function draws `n` experts of `experts`, half the time among the first
/// few, as a router favors some.
fn draw_picks(rng: &mut Rng, experts: u32, n: usize) -> Vec<i32> {
    let mut picks: Vec<i32> = Vec::new();
    while picks.len() < n {
        let among = if rng.next().is_multiple_of(2) { experts / 4 + n as u32 } else { experts };
        let e = (rng.next() % u64::from(among.min(experts))) as i32;
        if !picks.contains(&e) {
            picks.push(e);
        }
    }
    picks
}

/// The policy, written again for the CPU: the best half by score stay, and a missing
/// expert takes the page of the one picked longest ago among the others.
#[test]
fn experts_are_paged_in_as_tokens_pick_them() {
    with_gpu(|gpu| {
        let mut rng = Rng(77);
        for (experts, pages, used) in
            [(16u32, 8u32, 3usize), (128, 64, 8), (300, 290, 6), (40, 5, 8), (12, 0, 4)]
        {
            let l = PagedLayer::new(gpu, &mut rng, experts, pages);
            let n = experts as usize;
            let mut score: Vec<f32> = (0..n).map(|e| 1.0 - e as f32 / n as f32).collect();
            let mut last = vec![0i64; n];
            let mut want: Vec<i32> = (0..pages as i32).collect();
            let decay = 0.5f64.powf(1.0 / 64.0) as f32;
            for step in 1..=60i64 {
                let picks = draw_picks(&mut rng, experts, used);
                l.step(gpu, &picks, false);
                score.iter_mut().for_each(|s| *s *= decay);
                for e in &picks {
                    score[*e as usize] += 1.0;
                    last[*e as usize] = step;
                }
                let mut by_score: Vec<usize> = (0..pages as usize).collect();
                by_score.sort_by(|a, b| {
                    let of = |p: &usize| score[want[*p] as usize];
                    of(b).partial_cmp(&of(a)).unwrap().then(a.cmp(b))
                });
                let popular = l.layer.popular() as usize;
                let mut buffer = by_score[popular.min(by_score.len())..].to_vec();
                buffer.sort_by_key(|p| (last[want[*p] as usize], *p));
                let kept = by_score[..popular.min(by_score.len())].iter().rev().copied();
                let free: Vec<usize> =
                    buffer.into_iter().chain(kept).filter(|p| !picks.contains(&want[*p])).collect();
                let missing: Vec<i32> =
                    picks.iter().copied().filter(|e| !want.contains(e)).collect();
                for (e, p) in missing.iter().zip(free) {
                    want[p] = *e;
                }
                let all = l.read(gpu);
                assert_eq!(l.in_page(&all), want, "{experts} experts, {pages} pages, step {step}");
                l.check(&all, &picks);
            }
            l.free(gpu);
        }
    });
}

#[test]
fn pages_a_killed_program_left_to_fill_are_filled_by_the_next_step() {
    with_gpu(|gpu| {
        let mut rng = Rng(5);
        let l = PagedLayer::new(gpu, &mut rng, 32, 12);
        // Programs that end after the swap, so the pages they gave are not filled.
        l.step(gpu, &[20, 21, 22, 3], true);
        l.step(gpu, &[25, 21, 4, 5], true);
        let all = l.read(gpu);
        assert_eq!(i32_at(&all, l.pending_at), 4, "20, 21, 22 and 25 are still to copy");
        l.step(gpu, &[1, 2, 3, 4], false);
        let all = l.read(gpu);
        assert!([20, 21, 22, 25].iter().all(|e| l.in_page(&all).contains(e)));
        l.check(&all, &[1, 2, 3, 4]);
        l.free(gpu);
    });
}

/// What paging a layer's experts costs a step of one token on the GPU, for Qwen3-30B-A3B's
/// layers with half their experts in VRAM: the swap and the fetch when every expert picked
/// has a page, as most steps find them.
/// `cargo test --release bench_expert_paging -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_expert_paging() {
    with_gpu(|gpu| {
        let mut rng = Rng(3);
        for (experts, pages) in [(128u32, 64u32), (128, 9), (128, 115)] {
            let l = PagedLayer::new(gpu, &mut rng, experts, pages);
            let picks: Vec<i32> = (0..8).collect();
            l.step(gpu, &picks, false);
            let (words, threads) = (l.words(&picks), super::kernels::POOL_THREADS as u32);
            for (name, blocks) in
                [(c"k_expert_swap", 1), (c"k_expert_fetch", super::kernels::FETCH_BLOCKS as u32)]
            {
                let mut w = words;
                let mut size = std::mem::size_of_val(&w);
                let mut extra: [*mut u8; 5] = [
                    std::ptr::without_provenance_mut::<u8>(1),
                    w.as_mut_ptr().cast(),
                    std::ptr::without_provenance_mut::<u8>(2),
                    (&mut size as *mut usize).cast(),
                    std::ptr::null_mut(),
                ];
                let mut f = std::ptr::null_mut();
                let (none, params) = (std::ptr::null_mut(), std::ptr::null_mut());
                let extra = extra.as_mut_ptr();
                // SAFETY: kernels launched with their ABI over live buffers.
                let us = unsafe {
                    assert_eq!((gpu.get_fn)(&mut f, gpu.module, name.as_ptr().cast()), 0);
                    let t0 = std::time::Instant::now();
                    for _ in 0..TIMED_LAUNCHES {
                        let r =
                            (gpu.launch)(f, blocks, 1, 1, threads, 1, 1, 0, none, params, extra);
                        assert_eq!(r, 0);
                    }
                    assert_eq!((gpu.sync)(), 0);
                    t0.elapsed().as_secs_f64() * 1e6 / f64::from(TIMED_LAUNCHES)
                };
                eprintln!("{name:?}, {pages} pages of {experts} experts: {us:5.1} us a layer");
            }
            l.free(gpu);
        }
    });
}

/// The expert matmuls of Qwen3-30B-A3B read from VRAM and from page-locked host
/// memory over PCIe, as offloaded experts are: one token's 8 picks, as a reply
/// reads them, and 512 tokens' worth, as a prompt does, and the bandwidth each
/// gets from the bytes of the experts picked. With the copy engine's speed for
/// comparison:
/// `cargo test --release bench_experts_over_pcie -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_experts_over_pcie() {
    with_gpu(|gpu| {
        let mut rng = Rng(21);
        let (e, u) = (128i64, 8i64);
        // gate or up, down in q4_K, down in q6_K.
        for (ty, k, rows, b) in [(12, 2048, 768, 1), (12, 768, 2048, u), (14, 768, 2048, u)] {
            let w = weights(&mut rng, ty, [k, rows, e, 1]);
            let expert = w.nb[2] as f64;
            for t in [1i64, 512] {
                let mut picks = Vec::new();
                for _ in 0..t {
                    let mut row: Vec<i32> = Vec::new();
                    while (row.len() as i64) < u {
                        let x = (rng.next() % e as u64) as i32;
                        if !row.contains(&x) {
                            row.push(x);
                        }
                    }
                    picks.extend(row);
                }
                let distinct = picks.iter().collect::<std::collections::HashSet<_>>().len() as f64;
                let ids = T::i32s([u, t, 1, 1], &picks);
                let x = T::f32s([k, b, t, 1], &rng.floats(k * b * t));
                let dst = T::zeros(0, [rows, u, t, 1]);
                let (kernel, count, per) = if t == 1 {
                    ("k_mul_mat_id", rows * u * t, threads::GROUP)
                } else {
                    ("k_mul_mm_id", expert_blocks(rows, e), -3)
                };
                let srcs = [Some(&w), Some(&x), Some(&ids), None];
                let vram = time_kernel(gpu, kernel, srcs, &dst, count, per, 5);
                HOST_SRC0.with(|h| h.set(true));
                let host = time_kernel(gpu, kernel, srcs, &dst, count, per, 5);
                HOST_SRC0.with(|h| h.set(false));
                let gb = distinct * expert / 1e9;
                eprintln!(
                    "{kernel:13} type {ty:2} {k:4} x {rows:4}, {t:3} tokens, {distinct:3} experts of {:4.0} KiB: \
                     VRAM {vram:8.0} us ({:5.0} GB/s), host {host:8.0} us ({:5.1} GB/s), {:4.1}x",
                    expert / 1024.0,
                    gb / (vram / 1e6),
                    gb / (host / 1e6),
                    host / vram
                );
            }
        }
        // The copy engine, host to VRAM, for the same 128 experts of gate.
        let bytes = 128 * 884_736usize;
        // SAFETY: page-locked host memory and VRAM of `bytes`, freed below.
        unsafe {
            let mut h = std::ptr::null_mut();
            assert_eq!((gpu.alloc_host)(&mut h, bytes), 0);
            let mut d = 0u64;
            assert_eq!((gpu.alloc)(&mut d, bytes), 0);
            assert_eq!((gpu.htod)(d, h, bytes), 0);
            let t0 = std::time::Instant::now();
            for _ in 0..5 {
                assert_eq!((gpu.htod)(d, h, bytes), 0);
            }
            let s = t0.elapsed().as_secs_f64() / 5.0;
            eprintln!("copy engine, host to VRAM: {:.1} GB/s", bytes as f64 / s / 1e9);
            (gpu.free)(d);
            (gpu.free_host)(h);
        }
    });
}

/// The expert matmuls of one Qwen3-30B-A3B block: 128 experts, 8 picked per
/// token, 2048 wide, 768 per expert. Each runs for one token, as a reply does,
/// and for 512, as reading a prompt does.
#[test]
#[ignore]
fn bench_mul_mat_id() {
    with_gpu(|gpu| {
        let mut rng = Rng(3);
        let (e, u) = (128i64, 8i64);
        // up or gate, then down, as files have them and repacked, then Nemotron
        // 3.5 Lightning's up and down.
        let shapes = [
            (12, 2048, 768, 1),
            (Q4_K_R, 2048, 768, 1),
            (14, 768, 2048, u),
            (Q6_K_R, 768, 2048, u),
            (2, 2688, 1856, 1),
            (2, 1856, 2688, u),
        ];
        for (ty, k, rows, b) in shapes {
            let w = weights(&mut rng, ty, [k, rows, e, 1]);
            let gb_expert = w.bytes.len() as f64 / e as f64 / 1e9;
            for t in [1i64, 512] {
                // Each token picks 8 experts at random, as a trained router
                // spreads them, about 32 tokens to an expert.
                let mut picks = Vec::new();
                for _ in 0..t {
                    let mut row: Vec<i32> = Vec::new();
                    while (row.len() as i64) < u {
                        let x = (rng.next() % e as u64) as i32;
                        if !row.contains(&x) {
                            row.push(x);
                        }
                    }
                    picks.extend(row);
                }
                let ids = T::i32s([u, t, 1, 1], &picks);
                let x = T::f32s([k, b, t, 1], &rng.floats(k * b * t));
                let dst = T::zeros(0, [rows, u, t, 1]);
                let (kernel, count, per) = if t == 1 {
                    ("k_mul_mat_id", rows * u * t, threads::GROUP)
                } else {
                    ("k_mul_mm_id", expert_blocks(rows, e), -3)
                };
                let us = time_kernel(
                    gpu,
                    kernel,
                    [Some(&w), Some(&x), Some(&ids), None],
                    &dst,
                    count,
                    per,
                    20,
                );
                // The experts the tokens picked, each read at least once.
                let picked = if t == 1 { u } else { e };
                eprintln!(
                    "{kernel:12} type {ty:2} {k:5} x {rows:5}, {t:3} tokens: {us:9.1} us, {:6.1} GB/s of picked experts",
                    gb_expert * picked as f64 / (us / 1e6)
                );
            }
        }
    });
}

/// Times a step of one token's attention at 18,432 cells, the old kernel
/// against the split one and its merge, for Qwen3 0.6B's heads and 14B's:
/// `JADE_KERNEL_TIME=1 cargo test --release time_one_token_attention --
/// --ignored --nocapture`.
#[test]
#[ignore]
fn time_one_token_attention() {
    with_gpu(|gpu| {
        let mut rng = Rng(47);
        for (heads, kv_heads) in [(16i64, 8i64), (40, 8)] {
            let (d, cells) = (128i64, 18432i64);
            let q = T::f32s([d, 1, heads, 1], &rng.floats(d * heads));
            let k = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
            let v = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
            let m = positions(1, |_| cells - 1);
            let dst = T::zeros(0, [d, heads, 1, 1]);
            let fl = [0.088, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let srcs = [Some(&q), Some(&k), Some(&v), Some(&m)];
            eprintln!("{heads} query heads, {kv_heads} KV heads, {cells} cells");
            run(gpu, "k_flash_attn", srcs, &dst, fl, [0; 6], heads, -1, cells);
            let group = heads / kv_heads;
            let subs = (group + super::kernels::SPLIT_GROUP - 1) / super::kernels::SPLIT_GROUP;
            let parts = super::kernels::ATTN_PARTS;
            split_then("k_attn_part", heads, 1, d);
            THEN.with(|t| t.borrow_mut().take());
            run(gpu, "k_attn_part", srcs, &dst, fl, [0; 6], kv_heads * subs * parts, -5, cells);
            split_then("k_attn_part", heads, 1, d);
            THEN.with(|t| t.borrow_mut().take());
            run(gpu, "k_attn_merge", srcs, &dst, fl, [0; 6], heads, -5, cells);
        }
    });
}

/// Times a prompt step's attention for the head counts that show its rounds:
/// 2 blocks fit on a multiprocessor of an RTX 3090, so 164 run at once. Lightning
/// has 32 heads over 2 key heads and Qwen3 14B 40 over 8. The rate is what the
/// card's tensor cores reach, f16 into f32, at 1,840 MHz, where this kernel
/// meets the card's 350 W:
/// `JADE_KERNEL_TIME=1 cargo test --release time_attention_rounds -- --ignored
/// --nocapture`.
#[test]
#[ignore]
fn time_attention_rounds() {
    with_gpu(|gpu| {
        let mut rng = Rng(37);
        let (d, tokens) = (128i64, 512i64);
        for (heads, kv_heads, cells) in
            [(20i64, 1i64, 8192i64), (32, 2, 2048), (32, 2, 8192), (40, 8, 8192), (32, 2, 32768)]
        {
            let q = T::f32s([d, tokens, heads, 1], &rng.floats(d * tokens * heads));
            let k = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
            let v = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
            let m = positions(tokens, |_| cells - 1);
            let dst = T::zeros(0, [d, heads, tokens, 1]);
            let fl = [0.088, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let products = (tokens * cells * heads * 2 * d) as f64;
            let rate = products / (82.0 * 256.0 * 1.84e9) * 1e3;
            eprint!("{heads} heads, {cells} cells, {rate:.3} ms at the card's rate: ");
            let srcs = [Some(&q), Some(&k), Some(&v), Some(&m)];
            let blocks = heads * tokens / super::kernels::FAT_TOKENS;
            eprintln!();
            for pieces in 1..=super::kernels::FAT_PIECES {
                join_pieces(pieces, heads, tokens, d);
                eprint!("  {pieces} pieces: ");
                let blocks = blocks * pieces;
                run(gpu, "k_flash_attn_tc_128", srcs, &dst, fl, [0; 6], blocks, -4, cells);
            }
        }
    });
}

/// Times attention and the prompt-step matmul at the sizes a long prompt
/// reaches. Run with JADE_KERNEL_TIME=1 and --ignored.
#[test]
#[ignore]
fn time_a_long_prompt_step() {
    with_gpu(|gpu| {
        let mut rng = Rng(31);
        let (d, tokens, heads, kv_heads, cells) = (128i64, 512i64, 16i64, 8i64, 8192i64);
        let q = T::f32s([d, tokens, heads, 1], &rng.floats(d * tokens * heads));
        let k = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
        let v = T::floats(1, [d, cells, kv_heads, 1], &rng.floats(d * cells * kv_heads));
        let m = positions(tokens, |_| cells - 1);
        let dst = T::zeros(0, [d, heads, tokens, 1]);
        let fl = [0.088, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        run(
            gpu,
            "k_flash_attn_tc",
            [Some(&q), Some(&k), Some(&v), Some(&m)],
            &dst,
            fl,
            [0; 6],
            heads * (tokens / super::kernels::FAT_TOKENS),
            -4,
            cells,
        );
        run(
            gpu,
            "k_flash_attn_tile",
            [Some(&q), Some(&k), Some(&v), Some(&m)],
            &dst,
            fl,
            [0; 6],
            heads * 16,
            -2,
            cells,
        );
        run(
            gpu,
            "k_flash_attn",
            [Some(&q), Some(&k), Some(&v), Some(&m)],
            &dst,
            fl,
            [0; 6],
            tokens * heads,
            -1,
            cells,
        );
        for &(ty, kk, nn) in &[(12i64, 1024i64, 3072i64), (14, 3072, 1024)] {
            let w = weights(&mut rng, ty, [kk, nn, 1, 1]);
            let x = T::f32s([kk, tokens, 1, 1], &rng.floats(kk * tokens));
            let out = T::zeros(0, [nn, tokens, 1, 1]);
            let tiles = ((nn + threads::TILE - 1) / threads::TILE)
                * ((tokens + threads::TILE - 1) / threads::TILE);
            run(
                gpu,
                "k_mul_mm",
                [Some(&w), Some(&x), None, None],
                &out,
                [0.0; 8],
                [0; 6],
                tiles,
                0,
                0,
            );
            let tc = super::kernels::TC_TILE;
            let tiles = ((nn + tc - 1) / tc) * ((tokens + tc - 1) / tc);
            run(
                gpu,
                "k_mul_mm_tc",
                [Some(&w), Some(&x), None, None],
                &out,
                [0.0; 8],
                [0; 6],
                tiles,
                -3,
                0,
            );
        }
    });
}

/// How long each `k_mul_mv_cols` kernel takes on a matrix the size of Qwen3
/// 14B's gate projection, 17,408 rows of 5,120, for each batch it takes. Run
/// with `JADE_KERNEL_TIME=1 cargo test --release time_batch_matmul --
/// --ignored --nocapture`.
#[test]
#[ignore]
fn time_batch_matmul() {
    with_gpu(|gpu| {
        let mut rng = Rng(71);
        let per_block = super::kernels::MVC_ROWS * super::kernels::MVC_WARPS;
        let (k, rows) = (5120i64, 17408i64);
        for (ty, name) in [(12i64, "q4_K"), (Q4_K_R, "q4_K_r"), (Q6_K_R, "q6_K_r")] {
            let w = weights(&mut rng, ty, [k, rows, 1, 1]);
            for (kernel, cols) in super::kernels::MVC_KERNELS {
                let n = cols;
                eprint!("{name} n={n} ");
                let x = T::f32s([k, n, 1, 1], &rng.floats(k * n));
                let dst = T::zeros(0, [rows, n, 1, 1]);
                let groups = n * ((k + 1023) / 1024);
                let q8 = T::zeros(0, [groups * super::kernels::MVC_GROUP_BYTES / 4, 1, 1, 1]);
                EXTRA.with(|e| e.borrow_mut().push((5, q8)));
                let width = 32 * super::kernels::MVC_WARPS;
                let srcs = [Some(&w), Some(&x), None, None];
                run(gpu, kernel, srcs, &dst, [0.0; 8], [0; 6], rows / per_block, -2000 - width, 0);
            }
        }
    });
}

/// Purpose: This function picks as `k_pick` should, on the CPU: the largest
/// allowed logit of `row`, ties to the lower id, 0 when nothing is allowed.
fn pick_ref(row: &[f32], allowed: impl Fn(usize) -> bool) -> i32 {
    let mut best: Option<(f32, usize)> = None;
    for (t, &x) in row.iter().enumerate() {
        if !allowed(t) {
            continue;
        }
        match best {
            Some((v, _)) if x <= v => {}
            _ => best = Some((x, t)),
        }
    }
    best.map_or(0, |(_, t)| t as i32)
}

#[test]
fn the_token_pick_matches_the_cpu() {
    with_gpu(|gpu| {
        let mut rng = Rng(41);
        // Qwen3's vocabulary, so a row is longer than any block.
        let n = 151_936i64;
        let words = (n + 31) / 32;
        let rows = 5i64;
        let mut vals: Vec<f32> = rng.floats(n * rows);
        // A tie at the row's top: the lower id must win.
        let top = vals[..n as usize].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        vals[700] = top + 1.0;
        vals[90_000] = top + 1.0;
        // Mask 0 allows every token, mask 1 a sparse few, mask 2 none, and
        // mask 3, the open row a free state uses, every token.
        let mut masks = vec![-1i32; words as usize];
        let sparse = [5usize, 31, 32, 4_097, 90_000, 151_935];
        let mut few = vec![0i32; words as usize];
        for t in sparse {
            few[t / 32] |= 1 << (t % 32);
        }
        masks.extend(&few);
        masks.extend(vec![0i32; words as usize]);
        masks.extend(vec![-1i32; words as usize]);
        // States 0 to 3 use masks 0, 1, 2, 1; rows run free, then each state.
        let mask_of = [0i32, 1, 2, 1];
        let states = [-1i64, 0, 1, 2, 3];
        let logits = T::f32s([n, rows, 1, 1], &vals);
        let dst = T::i32s([rows, 1, 1, 1], &vec![-7; rows as usize]);
        let out = run(
            gpu,
            "k_pick",
            [
                Some(&logits),
                Some(&T::i64s([rows, 1, 1, 1], &states)),
                Some(&T::i32s([words, 4, 1, 1], &masks)),
                Some(&T::i32s([4, 1, 1, 1], &mask_of)),
            ],
            &dst,
            [0.0; 8],
            [n, words, 3, 0, 0, 0],
            rows,
            -2000 - super::kernels::PICK_THREADS,
            0,
        );
        for r in 0..rows as usize {
            let row = &vals[r * n as usize..(r + 1) * n as usize];
            let want = match states[r] {
                s if s < 0 => pick_ref(row, |_| true),
                s => {
                    let m = mask_of[s as usize] as usize;
                    let mask = &masks[m * words as usize..(m + 1) * words as usize];
                    pick_ref(row, |t| (mask[t / 32] >> (t % 32)) & 1 == 1)
                }
            };
            let got = i32::from_le_bytes(out.bytes[r * 4..r * 4 + 4].try_into().unwrap());
            assert_eq!(got, want, "row {r}, state {}", states[r]);
        }
        let first = i32::from_le_bytes(out.bytes[0..4].try_into().unwrap());
        assert_eq!(first, 700, "a tie goes to the lower id");
    });
}
