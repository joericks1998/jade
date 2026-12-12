// The GPU kernels a program runs a model's forward step with, on Metal.
//
// One kernel per ggml op the step uses, and a second for `mul_mat`. The ops
// that read a whole row for each output, `mul_mat`, `rms_norm` and
// `flash_attn_ext`, give each output one SIMD group of 32 threads, which split
// the row and add up their sums; every other op runs one thread per output
// value. A `mul_mat` over more than one token, as when a prompt is read, runs
// `k_mul_mm` instead, which multiplies tiles on the GPU's matrix hardware.
// Beyond that nothing is tuned: the CUDA and Linux kernels get the tuning
// first. `src/infer/README.md` says why.
//
// Every kernel takes the same arguments: up to four source tensors and the
// destination as buffers 0 to 4, each bound at its tensor's byte offset in its
// region, and one `Args` record, buffer 5, describing every tensor's shape,
// strides and element type, plus the op's parameters. Shapes follow ggml: `ne`
// counts elements per dimension, fastest first, and `nb` gives each
// dimension's stride in bytes. A quantized tensor's `nb[0]` is its block size in
// bytes, and its rows are whole blocks.
//
// `i[7]` is how many outputs the op computes, and `i[6]` how many KV cache
// cells hold tokens, both set by the step. A kernel that gives each output a
// SIMD group runs 32 threads per output; the threadgroups are 64 wide, so the
// 32 threads of one output are always one SIMD group.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ggml's element types, by the numbers GGUF files use.
constant int T_F32 = 0;
constant int T_F16 = 1;
constant int T_Q4_0 = 2;
constant int T_Q8_0 = 8;
constant int T_Q4_K = 12;
constant int T_Q5_K = 13;
constant int T_Q6_K = 14;
constant int T_I32 = 26;
constant int T_I64 = 27;
constant int T_BF16 = 30;

struct Tensor {
    long ne[4];
    long nb[4];
    long type;
    long pad[3];
};

struct Args {
    Tensor src[4];
    Tensor dst;
    // Floats the op takes: eps, a scale, rope's frequencies.
    float f[8];
    // Ints the op takes: rope's dimensions and mode; the cache cells in use;
    // the number of outputs.
    long i[8];
};

// The threads that share one output in the kernels that read a whole row: one
// SIMD group on Apple GPUs.
constant uint GROUP = 32;

// ── reading one element ─────────────────────────────────────────────────────

// Purpose: This function reads a half from two bytes.
static inline float half_at(device const uchar * p) {
    return float(*(device const half *)p);
}

// Purpose: This function returns one element of a block-quantized row as a
// float.
//
// Inputs:
// - `row`: the row's first byte.
// - `k`: the element's index in the row.
// - `type`: the element type.
static float quant_at(device const uchar * row, long k, int type) {
    if (type == T_Q8_0) {
        device const uchar * b = row + (k / 32) * 34;
        return half_at(b) * float(((device const char *)(b + 2))[k % 32]);
    }
    if (type == T_Q4_0) {
        device const uchar * b = row + (k / 32) * 18;
        int j = k % 32;
        uchar q = b[2 + (j % 16)];
        int v = j < 16 ? (q & 0xF) : (q >> 4);
        return half_at(b) * float(v - 8);
    }
    long blk = k / 256;
    int j = int(k % 256);
    if (type == T_Q4_K || type == T_Q5_K) {
        int size = type == T_Q4_K ? 144 : 176;
        device const uchar * b = row + blk * size;
        float d = half_at(b);
        float dmin = half_at(b + 2);
        device const uchar * sc = b + 4;
        // Each 64 values share a pair of 6-bit scales and mins.
        int group = j / 64;
        int sub = (j % 64) / 32;
        int is = group * 2 + sub;
        int s, m;
        if (is < 4) {
            s = sc[is] & 63;
            m = sc[is + 4] & 63;
        } else {
            s = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
            m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
        }
        int l = j % 32;
        int q;
        if (type == T_Q4_K) {
            uchar byte = b[16 + group * 32 + l];
            q = sub == 0 ? (byte & 0xF) : (byte >> 4);
        } else {
            uchar byte = b[48 + group * 32 + l];
            int low = sub == 0 ? (byte & 0xF) : (byte >> 4);
            uchar hb = b[16 + l];
            int bit = (hb >> (group * 2 + sub)) & 1;
            q = low + (bit ? 16 : 0);
        }
        return d * float(s) * float(q) - dmin * float(m);
    }
    if (type == T_Q6_K) {
        device const uchar * b = row + blk * 210;
        device const uchar * ql = b;
        device const uchar * qh = b + 128;
        device const char * scales = (device const char *)(b + 192);
        float d = half_at(b + 208);
        int half_n = j / 128;
        int r = j % 128;
        int quarter = r / 32;
        int l = r % 32;
        ql += half_n * 64;
        qh += half_n * 32;
        int s_base = half_n * 8 + l / 16;
        int q;
        if (quarter == 0) {
            q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
        } else if (quarter == 1) {
            q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
        } else if (quarter == 2) {
            q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        } else {
            q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        }
        return d * float(scales[s_base + quarter * 2]) * float(q - 32);
    }
    return 0.0f;
}

// Purpose: This function returns one element of a tensor as a float.
//
// Inputs:
// - `base`: the tensor's first byte.
// - `t`: its shape and type.
// - `i0`..`i3`: the element's index in each dimension.
static float load(device const uchar * base, constant Tensor & t, long i0, long i1, long i2, long i3) {
    int type = int(t.type);
    device const uchar * row = base + i1 * t.nb[1] + i2 * t.nb[2] + i3 * t.nb[3];
    if (type == T_F32) {
        return *(device const float *)(row + i0 * t.nb[0]);
    }
    if (type == T_F16) {
        return half_at(row + i0 * t.nb[0]);
    }
    if (type == T_BF16) {
        uint bits = uint(*(device const ushort *)(row + i0 * t.nb[0])) << 16;
        return as_type<float>(bits);
    }
    if (type == T_I32) {
        return float(*(device const int *)(row + i0 * t.nb[0]));
    }
    return quant_at(row, i0, type);
}

// Purpose: This function writes one float into an f32, f16 or bf16 tensor.
static void store(device uchar * base, constant Tensor & t, long i0, long i1, long i2, long i3, float v) {
    device uchar * p = base + i0 * t.nb[0] + i1 * t.nb[1] + i2 * t.nb[2] + i3 * t.nb[3];
    int type = int(t.type);
    if (type == T_F16) {
        *(device half *)p = half(v);
    } else if (type == T_BF16) {
        *(device ushort *)p = ushort(as_type<uint>(v) >> 16);
    } else {
        *(device float *)p = v;
    }
}

// Purpose: This function reads an integer index, i32 or i64.
static long index_at(device const uchar * base, constant Tensor & t, long i0, long i1) {
    device const uchar * p = base + i0 * t.nb[0] + i1 * t.nb[1];
    if (int(t.type) == T_I64) {
        return *(device const long *)p;
    }
    return long(*(device const int *)p);
}

// Purpose: This function splits a flat thread index into four dimensions.
static void unflatten(long g, constant long * ne, thread long & i0, thread long & i1, thread long & i2, thread long & i3) {
    i0 = g % ne[0];
    g /= ne[0];
    i1 = g % ne[1];
    g /= ne[1];
    i2 = g % ne[2];
    i3 = g / ne[2];
}

// ── the ops ─────────────────────────────────────────────────────────────────

// get_rows(src0, rows) → dst: dst[:, r] = src0[:, rows[r]].
kernel void k_get_rows(device const uchar * s0 [[buffer(0)]], device const uchar * s1 [[buffer(1)]],
                       device uchar * d [[buffer(4)]], constant Args & a [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
    if (long(gid) >= a.i[7]) return;
    long i0, i1, i2, i3;
    unflatten(gid, a.dst.ne, i0, i1, i2, i3);
    long r = index_at(s1, a.src[1], i1, i2);
    store(d, a.dst, i0, i1, i2, i3, load(s0, a.src[0], i0, r, i2, i3));
}

// rms_norm(src0, eps) → dst, one SIMD group per row: each thread takes every
// 32nd value.
kernel void k_rms_norm(device const uchar * s0 [[buffer(0)]], device uchar * d [[buffer(4)]],
                       constant Args & a [[buffer(5)]], uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    long row = gid / GROUP;
    if (row >= a.i[7]) return;
    long rows = a.dst.ne[1];
    long i1 = row % rows;
    long rest = row / rows;
    long i2 = rest % a.dst.ne[2];
    long i3 = rest / a.dst.ne[2];
    long n = a.src[0].ne[0];
    float sum = 0.0f;
    for (long k = lane; k < n; k += GROUP) {
        float x = load(s0, a.src[0], k, i1, i2, i3);
        sum += x * x;
    }
    sum = simd_sum(sum);
    float scale = 1.0f / sqrt(sum / float(n) + a.f[0]);
    for (long k = lane; k < n; k += GROUP) {
        store(d, a.dst, k, i1, i2, i3, load(s0, a.src[0], k, i1, i2, i3) * scale);
    }
}

// Purpose: This function reads src1 broadcast over src0's shape, as ggml's
// binary ops do: each of src1's dimensions divides src0's.
static float broadcast(device const uchar * s1, constant Tensor & t, long i0, long i1, long i2, long i3) {
    return load(s1, t, i0 % t.ne[0], i1 % t.ne[1], i2 % t.ne[2], i3 % t.ne[3]);
}

// mul(src0, src1) → dst, src1 broadcast.
kernel void k_mul(device const uchar * s0 [[buffer(0)]], device const uchar * s1 [[buffer(1)]],
                  device uchar * d [[buffer(4)]], constant Args & a [[buffer(5)]],
                  uint gid [[thread_position_in_grid]]) {
    if (long(gid) >= a.i[7]) return;
    long i0, i1, i2, i3;
    unflatten(gid, a.dst.ne, i0, i1, i2, i3);
    float x = load(s0, a.src[0], i0, i1, i2, i3) * broadcast(s1, a.src[1], i0, i1, i2, i3);
    store(d, a.dst, i0, i1, i2, i3, x);
}

// add(src0, src1) → dst, src1 broadcast.
kernel void k_add(device const uchar * s0 [[buffer(0)]], device const uchar * s1 [[buffer(1)]],
                  device uchar * d [[buffer(4)]], constant Args & a [[buffer(5)]],
                  uint gid [[thread_position_in_grid]]) {
    if (long(gid) >= a.i[7]) return;
    long i0, i1, i2, i3;
    unflatten(gid, a.dst.ne, i0, i1, i2, i3);
    float x = load(s0, a.src[0], i0, i1, i2, i3) + broadcast(s1, a.src[1], i0, i1, i2, i3);
    store(d, a.dst, i0, i1, i2, i3, x);
}

// Purpose: This function reads value `k` of an f32, f16 or bf16 row.
//
// Inputs:
// - `row`: the row's first byte.
// - `nb0`: the stride between values, in bytes.
// - `type`: the element type.
// - `k`: the value's index in the row.
static inline float float_at(device const uchar * row, long nb0, int type, long k) {
    device const uchar * p = row + k * nb0;
    if (type == T_F16) {
        return half_at(p);
    }
    if (type == T_BF16) {
        return as_type<float>(uint(*(device const ushort *)p) << 16);
    }
    return *(device const float *)p;
}

// Purpose: This function reads 32 values of an f32, f16 or bf16 row into
// registers, checking the row's type and layout once for all 32.
//
// Inputs:
// - `x`: the row's first byte.
// - `xnb`: the stride between its values, in bytes.
// - `xt`: its element type.
// - `k0`: the first of the 32 values.
// - `len`: how many of the 32 the row has; the rest read as zero.
// - `out`: where the 32 floats go.
static inline void load32(device const uchar * x, long xnb, int xt, long k0, int len, thread float * out) {
    if (len == 32 && xt == T_F32 && xnb == 4) {
        device const float * f = (device const float *)x + k0;
        #pragma unroll
        for (int l = 0; l < 32; l++) {
            out[l] = f[l];
        }
        return;
    }
    #pragma unroll
    for (int l = 0; l < 32; l++) {
        out[l] = l < len ? float_at(x, xnb, xt, k0 + l) : 0.0f;
    }
}

// Purpose: This function returns the dot product of 32 values of a weight row
// with the same 32 values of a float row, decoding the weights' scales once
// for all 32.
//
// Inputs:
// - `w`: the weight row's first byte.
// - `wt`: the weights' element type.
// - `wnb`: the stride between the weights, in bytes, for f32, f16 and bf16.
// - `x`: the float row's first byte.
// - `xnb`: the stride between the float row's values, in bytes.
// - `xt`: the float row's element type: f32, f16 or bf16.
// - `k0`: the first of the 32 values, a multiple of 32.
// - `len`: how many of the 32 to take; fewer only at the end of an f32, f16
//   or bf16 weight row whose length is not a multiple of 32.
static float dot32(device const uchar * w, int wt, long wnb, device const uchar * x, long xnb, int xt,
                   long k0, int len) {
    float xv[32];
    load32(x, xnb, xt, k0, len, xv);
    float sum = 0.0f;
    if (wt == T_F32 || wt == T_F16 || wt == T_BF16) {
        #pragma unroll
        for (int l = 0; l < 32; l++) {
            sum += (l < len ? float_at(w, wnb, wt, k0 + l) : 0.0f) * xv[l];
        }
        return sum;
    }
    if (wt == T_Q8_0) {
        device const uchar * b = w + (k0 / 32) * 34;
        device const char * q = (device const char *)(b + 2);
        #pragma unroll
        for (int l = 0; l < 32; l++) {
            sum += float(q[l]) * xv[l];
        }
        return half_at(b) * sum;
    }
    if (wt == T_Q4_0) {
        device const uchar * b = w + (k0 / 32) * 18;
        #pragma unroll
        for (int l = 0; l < 16; l++) {
            uchar q = b[2 + l];
            sum += float(int(q & 0xF) - 8) * xv[l];
            sum += float(int(q >> 4) - 8) * xv[l + 16];
        }
        return half_at(b) * sum;
    }
    // The K types: 256 values a block, and 32 values share a scale.
    long blk = k0 / 256;
    int is = int((k0 % 256) / 32);
    if (wt == T_Q4_K || wt == T_Q5_K) {
        int size = wt == T_Q4_K ? 144 : 176;
        device const uchar * b = w + blk * size;
        device const uchar * sc = b + 4;
        int s, m;
        if (is < 4) {
            s = sc[is] & 63;
            m = sc[is + 4] & 63;
        } else {
            s = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
            m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
        }
        // Each value is d * s * q - dmin * m, so the 32 share both terms.
        int group = is / 2;
        int shift = (is % 2) * 4;
        float qx = 0.0f;
        float xs = 0.0f;
        if (wt == T_Q4_K) {
            device const uchar * qs = b + 16 + group * 32;
            #pragma unroll
            for (int l = 0; l < 32; l++) {
                qx += float((qs[l] >> shift) & 0xF) * xv[l];
                xs += xv[l];
            }
        } else {
            device const uchar * qs = b + 48 + group * 32;
            device const uchar * qh = b + 16;
            #pragma unroll
            for (int l = 0; l < 32; l++) {
                int q = ((qs[l] >> shift) & 0xF) | (((qh[l] >> is) & 1) << 4);
                qx += float(q) * xv[l];
                xs += xv[l];
            }
        }
        return half_at(b) * float(s) * qx - half_at(b + 2) * float(m) * xs;
    }
    if (wt == T_Q6_K) {
        device const uchar * b = w + blk * 210;
        int half_n = is / 4;
        int quarter = is % 4;
        device const uchar * ql = b + half_n * 64 + (quarter % 2) * 32;
        device const uchar * qh = b + 128 + half_n * 32;
        device const char * scales = (device const char *)(b + 192) + half_n * 8 + quarter * 2;
        int lo_shift = (quarter / 2) * 4;
        int hi_shift = quarter * 2;
        // The first 16 values have one scale and the last 16 the next.
        float first = 0.0f;
        float second = 0.0f;
        #pragma unroll
        for (int l = 0; l < 16; l++) {
            int q = ((ql[l] >> lo_shift) & 0xF) | (((qh[l] >> hi_shift) & 3) << 4);
            first += float(q - 32) * xv[l];
        }
        #pragma unroll
        for (int l = 16; l < 32; l++) {
            int q = ((ql[l] >> lo_shift) & 0xF) | (((qh[l] >> hi_shift) & 3) << 4);
            second += float(q - 32) * xv[l];
        }
        return half_at(b + 208) * (float(scales[0]) * first + float(scales[1]) * second);
    }
    return 0.0f;
}

// Purpose: This function decodes 32 values of a weight row into floats,
// reading their scale once for all 32.
//
// Inputs:
// - `w`: the weight row's first byte.
// - `wt`: the weights' element type.
// - `wnb`: the stride between the weights, in bytes, for f32, f16 and bf16.
// - `k0`: the first of the 32 values, a multiple of 32.
// - `len`: how many of the 32 the row has; fewer only at the end of an f32,
//   f16 or bf16 row whose length is not a multiple of 32.
// - `out`: where the 32 floats go, zero past `len`.
static void decode32(device const uchar * w, int wt, long wnb, long k0, int len, thread float * out) {
    if (wt == T_F32 || wt == T_F16 || wt == T_BF16) {
        #pragma unroll
        for (int l = 0; l < 32; l++) {
            out[l] = l < len ? float_at(w, wnb, wt, k0 + l) : 0.0f;
        }
        return;
    }
    if (wt == T_Q8_0) {
        device const uchar * b = w + (k0 / 32) * 34;
        device const char * q = (device const char *)(b + 2);
        float d = half_at(b);
        #pragma unroll
        for (int l = 0; l < 32; l++) {
            out[l] = d * float(q[l]);
        }
        return;
    }
    if (wt == T_Q4_0) {
        device const uchar * b = w + (k0 / 32) * 18;
        float d = half_at(b);
        #pragma unroll
        for (int l = 0; l < 16; l++) {
            uchar q = b[2 + l];
            out[l] = d * float(int(q & 0xF) - 8);
            out[l + 16] = d * float(int(q >> 4) - 8);
        }
        return;
    }
    // The K types: 256 values a block, and 32 values share a scale.
    long blk = k0 / 256;
    int is = int((k0 % 256) / 32);
    if (wt == T_Q4_K || wt == T_Q5_K) {
        int size = wt == T_Q4_K ? 144 : 176;
        device const uchar * b = w + blk * size;
        device const uchar * sc = b + 4;
        int s, m;
        if (is < 4) {
            s = sc[is] & 63;
            m = sc[is + 4] & 63;
        } else {
            s = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
            m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
        }
        // Each value is d * s * q - dmin * m.
        float scale = half_at(b) * float(s);
        float low = half_at(b + 2) * float(m);
        int group = is / 2;
        int shift = (is % 2) * 4;
        if (wt == T_Q4_K) {
            device const uchar * qs = b + 16 + group * 32;
            #pragma unroll
        for (int l = 0; l < 32; l++) {
                out[l] = scale * float((qs[l] >> shift) & 0xF) - low;
            }
        } else {
            device const uchar * qs = b + 48 + group * 32;
            device const uchar * qh = b + 16;
            #pragma unroll
        for (int l = 0; l < 32; l++) {
                int q = ((qs[l] >> shift) & 0xF) | (((qh[l] >> is) & 1) << 4);
                out[l] = scale * float(q) - low;
            }
        }
        return;
    }
    if (wt == T_Q6_K) {
        device const uchar * b = w + blk * 210;
        int half_n = is / 4;
        int quarter = is % 4;
        device const uchar * ql = b + half_n * 64 + (quarter % 2) * 32;
        device const uchar * qh = b + 128 + half_n * 32;
        device const char * scales = (device const char *)(b + 192) + half_n * 8 + quarter * 2;
        int lo_shift = (quarter / 2) * 4;
        int hi_shift = quarter * 2;
        // The first 16 values have one scale and the last 16 the next.
        float d = half_at(b + 208);
        float first = d * float(scales[0]);
        float second = d * float(scales[1]);
        #pragma unroll
        for (int l = 0; l < 32; l++) {
            int q = ((ql[l] >> lo_shift) & 0xF) | (((qh[l] >> hi_shift) & 3) << 4);
            out[l] = (l < 16 ? first : second) * float(q - 32);
        }
        return;
    }
    #pragma unroll
    for (int l = 0; l < 32; l++) {
        out[l] = 0.0f;
    }
}

// mul_mat(src0 [K, M], src1 [K, N, ...]) → dst [M, N, ...]: each output is
// the dot product of a row of src0 and a column of src1. src0's batch
// dimensions broadcast over src1's. One SIMD group per output: thread `lane`
// takes the row's 32-value chunks `lane`, `lane + 32` and so on, so the group
// reads the row front to back together.
kernel void k_mul_mat(device const uchar * s0 [[buffer(0)]], device const uchar * s1 [[buffer(1)]],
                      device uchar * d [[buffer(4)]], constant Args & a [[buffer(5)]],
                      uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    long out = gid / GROUP;
    if (out >= a.i[7]) return;
    long i0, i1, i2, i3;
    unflatten(out, a.dst.ne, i0, i1, i2, i3);
    long k_n = a.src[0].ne[0];
    long b2 = i2 / (a.dst.ne[2] / a.src[0].ne[2]);
    long b3 = i3 / (a.dst.ne[3] / a.src[0].ne[3]);
    device const uchar * w = s0 + i0 * a.src[0].nb[1] + b2 * a.src[0].nb[2] + b3 * a.src[0].nb[3];
    device const uchar * x = s1 + i1 * a.src[1].nb[1] + i2 * a.src[1].nb[2] + i3 * a.src[1].nb[3];
    int wt = int(a.src[0].type);
    int xt = int(a.src[1].type);
    long wnb = a.src[0].nb[0];
    long xnb = a.src[1].nb[0];
    float sum = 0.0f;
    for (long k0 = long(lane) * 32; k0 < k_n; k0 += GROUP * 32) {
        int len = k_n - k0 < 32 ? int(k_n - k0) : 32;
        sum += dot32(w, wt, wnb, x, xnb, xt, k0, len);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        store(d, a.dst, i0, i1, i2, i3, sum);
    }
}

// The rows of weights and the tokens one threadgroup of `k_mul_mm` computes,
// and the values of K it takes at a time.
constant int TILE = 32;

// Purpose: This function multiplies one tile: 32 rows of src0 by 32 columns
// of src1, over all `k_n` values of K, by a threadgroup of two SIMD groups.
// For every 32 values of K, SIMD group 0 decodes the tile's weights into
// threadgroup memory, a row per thread, and SIMD group 1 copies the tile's
// columns there, a column per thread; then each SIMD group multiplies them as
// 8 by 8 matrices, on the GPU's matrix hardware: group 0 the tile's first 16
// columns, group 1 its last 16.
//
// Inputs:
// - `w`, `wt`, `wnb`: SIMD group 0's thread's row of weights, its type and
//   stride.
// - `x`, `xt`, `xnb`: SIMD group 1's thread's column, its type and stride.
// - `have`: whether the tile has the thread's row or column; one it lacks
//   reads as zeros.
// - `sg`, `lane`: the thread's SIMD group and place in it.
// - `k_n`: the length of a row.
// - `sa`, `sb`: the threadgroup's two tiles, [row][k] and [column][k].
//
// Outputs: the tile's results in `sa`, as [row][column], which every thread
// of the threadgroup sees.
static void mm_tile(device const uchar * w, int wt, long wnb, device const uchar * x, int xt, long xnb,
                    bool have, uint sg, uint lane, long k_n, threadgroup float * sa, threadgroup float * sb) {
    simdgroup_float8x8 acc[8];
    for (int i = 0; i < 8; i++) {
        acc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    for (long k0 = 0; k0 < k_n; k0 += TILE) {
        int len = k_n - k0 < TILE ? int(k_n - k0) : TILE;
        float v32[32];
        if (!have) {
            #pragma unroll
            for (int l = 0; l < 32; l++) {
                v32[l] = 0.0f;
            }
        } else if (sg == 0) {
            decode32(w, wt, wnb, k0, len, v32);
        } else {
            load32(x, xnb, xt, k0, len, v32);
        }
        threadgroup float * dst_row = (sg == 0 ? sa : sb) + lane * TILE;
        #pragma unroll
        for (int l = 0; l < 32; l++) {
            dst_row[l] = v32[l];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < TILE; kk += 8) {
            simdgroup_float8x8 ma[4];
            simdgroup_float8x8 mb[2];
            for (int i = 0; i < 4; i++) {
                simdgroup_load(ma[i], sa + i * 8 * TILE + kk, TILE);
            }
            // sb holds a column's values in a row, so it is read transposed.
            for (int j = 0; j < 2; j++) {
                simdgroup_load(mb[j], sb + (sg * 16 + j * 8) * TILE + kk, TILE, ulong2(0, 0), true);
            }
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 2; j++) {
                    simdgroup_multiply_accumulate(acc[i * 2 + j], ma[i], mb[j], acc[i * 2 + j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 2; j++) {
            simdgroup_store(acc[i * 2 + j], sa + i * 8 * TILE + sg * 16 + j * 8, TILE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// mul_mat for a step of more than one token: the same product as `k_mul_mat`,
// for a whole prompt at once. One threadgroup of 64 threads computes a tile of
// 32 rows of src0 by 32 columns of src1, as `mm_tile` says. It adds a sum in a
// different order than `k_mul_mat`, so a token's values can differ in their
// last bits between a step of one token and a step of many, as they do in
// llama.cpp.
kernel void k_mul_mm(device const uchar * s0 [[buffer(0)]], device const uchar * s1 [[buffer(1)]],
                     device uchar * d [[buffer(4)]], constant Args & a [[buffer(5)]],
                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sa[TILE * TILE];
    threadgroup float sb[TILE * TILE];
    long item = tg;
    if (item >= a.i[7]) return;
    long rows = a.dst.ne[0];
    long n = a.dst.ne[1];
    long row_tiles = (rows + TILE - 1) / TILE;
    long col_tiles = (n + TILE - 1) / TILE;
    long r0 = (item % row_tiles) * TILE;
    long rest = item / row_tiles;
    long c0 = (rest % col_tiles) * TILE;
    rest /= col_tiles;
    long i2 = rest % a.dst.ne[2];
    long i3 = rest / a.dst.ne[2];
    long b2 = i2 / (a.dst.ne[2] / a.src[0].ne[2]);
    long b3 = i3 / (a.dst.ne[3] / a.src[0].ne[3]);
    // This thread's row of weights, or its column, when the tile has it.
    long mine = (sg == 0 ? r0 : c0) + lane;
    bool have = mine < (sg == 0 ? rows : n);
    device const uchar * w = s0 + mine * a.src[0].nb[1] + b2 * a.src[0].nb[2] + b3 * a.src[0].nb[3];
    device const uchar * x = s1 + mine * a.src[1].nb[1] + i2 * a.src[1].nb[2] + i3 * a.src[1].nb[3];
    mm_tile(w, int(a.src[0].type), a.src[0].nb[0], x, int(a.src[1].type), a.src[1].nb[0], have, sg, lane,
            a.src[0].ne[0], sa, sb);
    // Neighboring threads write neighboring rows, which sit side by side in dst.
    for (uint at = tid; at < uint(TILE * TILE); at += 64) {
        long r = at % TILE;
        long c = at / TILE;
        if (r0 + r < rows && c0 + c < n) {
            store(d, a.dst, r0 + r, c0 + c, i2, i3, sa[r * TILE + c]);
        }
    }
}

// mul_mat_id(as [K, M, E], b [K, B, T], ids [U, T]) → dst [M, U, T], for a
// step of one token. Output (r, u, t) is the dot product of row r of expert
// ids[u, t] and column u % B of token t of b: the experts' up and gate
// projections read the token's one column for every expert it picked, and
// their down projection reads the column its own expert wrote. One SIMD group
// per output, as `k_mul_mat`; only the experts a token picked are read.
kernel void k_mul_mat_id(device const uchar * s0 [[buffer(0)]], device const uchar * s1 [[buffer(1)]],
                         device const uchar * s2 [[buffer(2)]], device uchar * d [[buffer(4)]],
                         constant Args & a [[buffer(5)]], uint gid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    long out = gid / GROUP;
    if (out >= a.i[7]) return;
    long i0, i1, i2, i3;
    unflatten(out, a.dst.ne, i0, i1, i2, i3);
    long e = index_at(s2, a.src[2], i1, i2);
    long k_n = a.src[0].ne[0];
    device const uchar * w = s0 + i0 * a.src[0].nb[1] + e * a.src[0].nb[2];
    device const uchar * x = s1 + (i1 % a.src[1].ne[1]) * a.src[1].nb[1] + i2 * a.src[1].nb[2];
    int wt = int(a.src[0].type);
    int xt = int(a.src[1].type);
    long wnb = a.src[0].nb[0];
    long xnb = a.src[1].nb[0];
    float sum = 0.0f;
    for (long k0 = long(lane) * 32; k0 < k_n; k0 += GROUP * 32) {
        int len = k_n - k0 < 32 ? int(k_n - k0) : 32;
        sum += dot32(w, wt, wnb, x, xnb, xt, k0, len);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        store(d, a.dst, i0, i1, i2, i3, sum);
    }
}

// mul_mat_id for a step of more than one token, as `k_mul_mat_id` computes it.
// One threadgroup of 64 threads per expert and tile of 32 of its rows. The
// threadgroup finds the (expert slot, token) pairs that picked its expert, in
// order, 32 at a time: SIMD group 0 reads 32 ids at a time and keeps the
// matches, a prefix sum over the group saying where each goes. Each 32 pairs
// are a tile of columns, multiplied as `mm_tile` says, so each expert's
// weights are decoded once per 32 tokens that picked it, and an expert no
// token picked is never read.
kernel void k_mul_mm_id(device const uchar * s0 [[buffer(0)]], device const uchar * s1 [[buffer(1)]],
                        device const uchar * s2 [[buffer(2)]], device uchar * d [[buffer(4)]],
                        constant Args & a [[buffer(5)]],
                        uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sa[TILE * TILE];
    threadgroup float sb[TILE * TILE];
    // The tile's pairs, as u + U * t; then how many there are, and where the
    // search for the next tile's starts.
    threadgroup int list[TILE];
    threadgroup long state[2];
    long item = tg;
    if (item >= a.i[7]) return;
    long rows = a.dst.ne[0];
    long row_tiles = (rows + TILE - 1) / TILE;
    long r0 = (item % row_tiles) * TILE;
    long e = item / row_tiles;
    long n_used = a.src[2].ne[0];
    long total = n_used * a.src[2].ne[1];
    long cursor = 0;
    while (cursor < total) {
        if (sg == 0) {
            long cnt = 0;
            long cur = cursor;
            while (cur < total && cnt < TILE) {
                long p = cur + lane;
                bool hit = p < total && index_at(s2, a.src[2], p % n_used, p / n_used) == e;
                long rank = long(simd_prefix_exclusive_sum(hit ? 1u : 0u));
                long hits = long(simd_sum(hit ? 1u : 0u));
                long room = TILE - cnt;
                if (hit && rank < room) {
                    list[cnt + rank] = int(p);
                }
                // Every thread reaches the min, whichever way the tile fills.
                uint first = simd_min((hit && rank >= room) ? lane : 32u);
                if (hits <= room) {
                    cnt += hits;
                    cur += 32;
                } else {
                    // The tile is full: the next search starts at the first
                    // match it had no room for.
                    cnt = TILE;
                    cur += first;
                }
            }
            if (lane == 0) {
                state[0] = cnt;
                state[1] = cur < total ? cur : total;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        long cnt = state[0];
        cursor = state[1];
        if (cnt > 0) {
            // SIMD group 0's rows of the expert; group 1's columns, one per pair.
            long r = r0 + lane;
            device const uchar * w = s0 + r * a.src[0].nb[1] + e * a.src[0].nb[2];
            device const uchar * x = s1;
            bool have = sg == 0 ? r < rows : long(lane) < cnt;
            if (sg != 0 && have) {
                long p = list[lane];
                x = s1 + ((p % n_used) % a.src[1].ne[1]) * a.src[1].nb[1] + (p / n_used) * a.src[1].nb[2];
            }
            mm_tile(w, int(a.src[0].type), a.src[0].nb[0], x, int(a.src[1].type), a.src[1].nb[0], have, sg,
                    lane, a.src[0].ne[0], sa, sb);
            for (uint at = tid; at < uint(TILE * TILE); at += 64) {
                long rr = at % TILE;
                long c = at / TILE;
                if (r0 + rr < rows && c < cnt) {
                    long p = list[c];
                    store(d, a.dst, r0 + rr, p % n_used, p / n_used, 0, sa[rr * TILE + c]);
                }
            }
        }
        // Every thread is done with the list before SIMD group 0 writes the next.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// rope(src0, pos) → dst. f[0] freq_base, f[1] freq_scale, f[2] attn_factor;
// i[0] n_dims, i[1] mode: 0 normal, 2 neox. The position of token i2 is
// pos[i2]. One thread per pair of rotated values, and one per value past
// n_dims, which is copied.
kernel void k_rope(device const uchar * s0 [[buffer(0)]], device const uchar * s1 [[buffer(1)]],
                   device uchar * d [[buffer(4)]], constant Args & a [[buffer(5)]],
                   uint gid [[thread_position_in_grid]]) {
    if (long(gid) >= a.i[7]) return;
    long i0, i1, i2, i3;
    unflatten(gid, a.dst.ne, i0, i1, i2, i3);
    long n_dims = a.i[0];
    bool neox = a.i[1] == 2;
    if (i0 >= n_dims) {
        store(d, a.dst, i0, i1, i2, i3, load(s0, a.src[0], i0, i1, i2, i3));
        return;
    }
    // Each thread handles the first value of its pair.
    long half_dims = n_dims / 2;
    long pair;
    long first, second;
    if (neox) {
        if (i0 >= half_dims) return;
        pair = i0;
        first = i0;
        second = i0 + half_dims;
    } else {
        if (i0 % 2 == 1) return;
        pair = i0 / 2;
        first = i0;
        second = i0 + 1;
    }
    float pos = float(index_at(s1, a.src[1], i2, 0));
    float theta = a.f[1] * pos * pow(a.f[0], -2.0f * float(pair) / float(n_dims));
    float c = cos(theta) * a.f[2];
    float s = sin(theta) * a.f[2];
    float x0 = load(s0, a.src[0], first, i1, i2, i3);
    float x1 = load(s0, a.src[0], second, i1, i2, i3);
    store(d, a.dst, first, i1, i2, i3, x0 * c - x1 * s);
    store(d, a.dst, second, i1, i2, i3, x0 * s + x1 * c);
}

// cpy and cont: dst = src0, converting the type, both walked in element order.
kernel void k_cpy(device const uchar * s0 [[buffer(0)]], device uchar * d [[buffer(4)]],
                  constant Args & a [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
    if (long(gid) >= a.i[7]) return;
    long i0, i1, i2, i3;
    unflatten(gid, a.dst.ne, i0, i1, i2, i3);
    long s0n, s1n, s2n, s3n;
    unflatten(gid, a.src[0].ne, s0n, s1n, s2n, s3n);
    store(d, a.dst, i0, i1, i2, i3, load(s0, a.src[0], s0n, s1n, s2n, s3n));
}

// set_rows(dst, src1, rows): dst[:, rows[r]] = src1[:, r]. src0 is the
// destination itself, bound as buffer 4 too.
kernel void k_set_rows(device const uchar * s1 [[buffer(1)]], device const uchar * s2 [[buffer(2)]],
                       device uchar * d [[buffer(4)]], constant Args & a [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
    if (long(gid) >= a.i[7]) return;
    long i0, i1, i2, i3;
    unflatten(gid, a.src[1].ne, i0, i1, i2, i3);
    long r = index_at(s2, a.src[2], i1, i2);
    store(d, a.dst, i0, r, i2, i3, load(s1, a.src[1], i0, i1, i2, i3));
}

// swiglu(gate, up) → dst = silu(gate) * up.
kernel void k_swiglu(device const uchar * s0 [[buffer(0)]], device const uchar * s1 [[buffer(1)]],
                     device uchar * d [[buffer(4)]], constant Args & a [[buffer(5)]],
                     uint gid [[thread_position_in_grid]]) {
    if (long(gid) >= a.i[7]) return;
    long i0, i1, i2, i3;
    unflatten(gid, a.dst.ne, i0, i1, i2, i3);
    float g = load(s0, a.src[0], i0, i1, i2, i3);
    float u = load(s1, a.src[1], i0, i1, i2, i3);
    store(d, a.dst, i0, i1, i2, i3, g / (1.0f + exp(-g)) * u);
}

// div(src0, src1) → dst, src1 broadcast.
kernel void k_div(device const uchar * s0 [[buffer(0)]], device const uchar * s1 [[buffer(1)]],
                  device uchar * d [[buffer(4)]], constant Args & a [[buffer(5)]],
                  uint gid [[thread_position_in_grid]]) {
    if (long(gid) >= a.i[7]) return;
    long i0, i1, i2, i3;
    unflatten(gid, a.dst.ne, i0, i1, i2, i3);
    float x = load(s0, a.src[0], i0, i1, i2, i3) / broadcast(s1, a.src[1], i0, i1, i2, i3);
    store(d, a.dst, i0, i1, i2, i3, x);
}

// clamp(src0) → dst, held between f[0] and f[1], as ggml's
// MAX(MIN(x, max), min).
kernel void k_clamp(device const uchar * s0 [[buffer(0)]], device uchar * d [[buffer(4)]],
                    constant Args & a [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
    if (long(gid) >= a.i[7]) return;
    long i0, i1, i2, i3;
    unflatten(gid, a.dst.ne, i0, i1, i2, i3);
    float x = load(s0, a.src[0], i0, i1, i2, i3);
    x = x < a.f[1] ? x : a.f[1];
    x = x > a.f[0] ? x : a.f[0];
    store(d, a.dst, i0, i1, i2, i3, x);
}

// Purpose: This function splits a row number of the destination into its
// index in each of dimensions 1 to 3.
static void dst_row(long row, constant Args & a, thread long & i1, thread long & i2, thread long & i3) {
    i1 = row % a.dst.ne[1];
    long rest = row / a.dst.ne[1];
    i2 = rest % a.dst.ne[2];
    i3 = rest / a.dst.ne[2];
}

// soft_max(src0) → dst: each row, times the scale f[0], through a softmax.
// One SIMD group per row, each thread taking every 32nd value: the row's
// largest value first, then the sum of the exponentials, then each value over
// it. It writes only in the last pass, so the destination may be the source.
kernel void k_soft_max(device const uchar * s0 [[buffer(0)]], device uchar * d [[buffer(4)]],
                       constant Args & a [[buffer(5)]], uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    long row = gid / GROUP;
    if (row >= a.i[7]) return;
    long i1, i2, i3;
    dst_row(row, a, i1, i2, i3);
    long n = a.src[0].ne[0];
    float scale = a.f[0];
    float big = -INFINITY;
    for (long k = lane; k < n; k += GROUP) {
        big = max(big, load(s0, a.src[0], k, i1, i2, i3) * scale);
    }
    big = simd_max(big);
    float sum = 0.0f;
    for (long k = lane; k < n; k += GROUP) {
        sum += exp(load(s0, a.src[0], k, i1, i2, i3) * scale - big);
    }
    float inv = 1.0f / simd_sum(sum);
    for (long k = lane; k < n; k += GROUP) {
        float x = load(s0, a.src[0], k, i1, i2, i3) * scale;
        store(d, a.dst, k, i1, i2, i3, exp(x - big) * inv);
    }
}

// argsort(src0) → dst: each row's indices, ordered by their values, ascending
// for i[0] 0 and descending for 1, as i32. One SIMD group per row. Each thread
// takes every 32nd value and counts the values that come before it, an equal
// value before it when its index is lower; that count is where its index
// goes. A router's row is a few hundred experts at most, so the count is
// short.
kernel void k_argsort(device const uchar * s0 [[buffer(0)]], device uchar * d [[buffer(4)]],
                      constant Args & a [[buffer(5)]], uint gid [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    long row = gid / GROUP;
    if (row >= a.i[7]) return;
    long i1, i2, i3;
    dst_row(row, a, i1, i2, i3);
    long n = a.src[0].ne[0];
    bool desc = a.i[0] == 1;
    device uchar * base = d + i1 * a.dst.nb[1] + i2 * a.dst.nb[2] + i3 * a.dst.nb[3];
    for (long j = lane; j < n; j += GROUP) {
        float v = load(s0, a.src[0], j, i1, i2, i3);
        long rank = 0;
        for (long i = 0; i < n; i++) {
            float u = load(s0, a.src[0], i, i1, i2, i3);
            bool first = desc ? u > v : u < v;
            if (first || (u == v && i < j)) {
                rank++;
            }
        }
        *(device int *)(base + rank * a.dst.nb[0]) = int(j);
    }
}

// sum_rows(src0) → dst: dst[0, r] = the sum of row r. One SIMD group per row,
// each thread taking every 32nd value.
kernel void k_sum_rows(device const uchar * s0 [[buffer(0)]], device uchar * d [[buffer(4)]],
                       constant Args & a [[buffer(5)]], uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    long row = gid / GROUP;
    if (row >= a.i[7]) return;
    long i1, i2, i3;
    dst_row(row, a, i1, i2, i3);
    float sum = 0.0f;
    for (long k = lane; k < a.src[0].ne[0]; k += GROUP) {
        sum += load(s0, a.src[0], k, i1, i2, i3);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        store(d, a.dst, 0, i1, i2, i3, sum);
    }
}

// flash_attn_ext(q [D, T, H, 1], k [D, KV, Hkv, 1], v [Dv, KV, Hkv, 1],
// mask [KV, T]) → dst [Dv, H, T, 1], with f[0] the scale. One SIMD group per
// query head and token computes the whole softmax over the cache, in one pass.
// Thread `lane` holds values `lane`, `lane + 32` and so on of the query and of
// the output, up to eight each, since a head is at most 256 wide. Only the
// first `i[6]` cells hold tokens; the mask hides every cell past them. They
// are the step's sequence's cells: with `i[3]` set, buffer 6 is its page
// table, an int per page, and `i[4]` the log2 of a page's cells, so cell `j`
// is the cache's `table[j >> i[4]] << i[4] | j & (page - 1)`. See
// design/dovata-paged-kv.md.
kernel void k_flash_attn(device const uchar * q [[buffer(0)]], device const uchar * k [[buffer(1)]],
                         device const uchar * v [[buffer(2)]], device const uchar * mask [[buffer(3)]],
                         device uchar * d [[buffer(4)]], constant Args & a [[buffer(5)]],
                         constant int * table [[buffer(6)]],
                         uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    long item = gid / GROUP;
    if (item >= a.i[7]) return;
    long tokens = a.src[0].ne[1];
    long t = item % tokens;
    long h = item / tokens;
    long dk = a.src[0].ne[0];
    long dv = a.src[2].ne[0];
    long n_kv = a.src[1].ne[1] < a.i[6] ? a.src[1].ne[1] : a.i[6];
    long hkv = h / (a.src[0].ne[2] / a.src[1].ne[2]);
    float scale = a.f[0];
    float qv[8];
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        long e = long(lane) + m * GROUP;
        qv[m] = e < dk ? load(q, a.src[0], e, t, h, 0) : 0.0f;
        acc[m] = 0.0f;
    }
    // This head's cache and this token's mask row, found once; each cell is
    // then one stride further on.
    device const uchar * k_head = k + hkv * a.src[1].nb[2];
    device const uchar * v_head = v + hkv * a.src[2].nb[2];
    device const uchar * m_row = mask + t * a.src[3].nb[1];
    long k_nb0 = a.src[1].nb[0];
    long k_nb1 = a.src[1].nb[1];
    long v_nb0 = a.src[2].nb[0];
    long v_nb1 = a.src[2].nb[1];
    long m_nb0 = a.src[3].nb[0];
    int kt = int(a.src[1].type);
    int vt = int(a.src[2].type);
    int mt = int(a.src[3].type);
    bool paged = a.i[3] != 0;
    long shift = a.i[4];
    long low = (1L << shift) - 1;
    float running_max = -INFINITY;
    float denom = 0.0f;
    for (long j = 0; j < n_kv; j++) {
        float mk = float_at(m_row, m_nb0, mt, j);
        if (mk == -INFINITY) continue;
        long cell = paged ? ((long(table[j >> shift]) << shift) | (j & low)) : j;
        device const uchar * k_cell = k_head + cell * k_nb1;
        float s = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            long e = long(lane) + m * GROUP;
            if (e < dk) {
                s += qv[m] * float_at(k_cell, k_nb0, kt, e);
            }
        }
        s = simd_sum(s) * scale + mk;
        float next_max = max(running_max, s);
        float old_scale = exp(running_max - next_max);
        float w = exp(s - next_max);
        denom = denom * old_scale + w;
        device const uchar * v_cell = v_head + cell * v_nb1;
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            long e = long(lane) + m * GROUP;
            if (e < dv) {
                acc[m] = acc[m] * old_scale + w * float_at(v_cell, v_nb0, vt, e);
            }
        }
        running_max = next_max;
    }
    float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        long e = long(lane) + m * GROUP;
        if (e < dv) {
            store(d, a.dst, e, h, t, 0, acc[m] * inv);
        }
    }
}

// argmax over the last row of logits, the token a greedy step picks. One
// thread; the vocabulary is read once per generated token.
kernel void k_argmax(device const uchar * s0 [[buffer(0)]], device uchar * d [[buffer(4)]],
                     constant Args & a [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    long n = a.src[0].ne[0];
    long row = a.i[0];
    float best = -INFINITY;
    long at = 0;
    for (long i = 0; i < n; i++) {
        float x = load(s0, a.src[0], i, row, 0, 0);
        if (x > best) {
            best = x;
            at = i;
        }
    }
    *(device long *)d = at;
}

// pick(src0) → dst: for each row of the logits, src0 `[n_vocab, rows]` f32,
// dst[row], an i32, is the token with the largest logit among those grammar
// state i[3] allows (design/grammar-constraints.md). The state's mask is row
// mask_of[state] of masks, i[1] u32 words a row, bit `t % 32` of word `t / 32`
// allowing token `t`; a state below 0 has row i[2], which allows every token.
// i[0] is n_vocab. Ties go to the lower id, as NVIDIA's k_pick and the host's
// pick do, and a row with nothing allowed picks 0. One SIMD group per row: each
// thread takes every 32nd token and the group trades its best by shuffles.
// Apple runs no batch steps, so the step has one row.
kernel void k_pick(device const uchar * s0 [[buffer(0)]], device const uint * masks [[buffer(2)]],
                   device const uint * mask_of [[buffer(3)]], device int * d [[buffer(4)]],
                   constant Args & a [[buffer(5)]], uint gid [[thread_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    long row = gid / GROUP;
    if (row >= a.i[7]) return;
    device const float * x = (device const float *)(s0 + row * a.src[0].nb[1]);
    long n = a.i[0];
    long state = a.i[3];
    long which = state < 0 ? a.i[2] : long(mask_of[state]);
    device const uint * mask = masks + which * a.i[1];
    float best = -INFINITY;
    int at = -1;
    for (long t = lane; t < n; t += GROUP) {
        bool allowed = ((mask[t >> 5] >> (t & 31)) & 1u) != 0;
        float v = x[t];
        bool take = allowed && v > best;
        best = take ? v : best;
        at = take ? int(t) : at;
    }
    for (ushort s = 16; s > 0; s >>= 1) {
        float ov = simd_shuffle_xor(best, s);
        int oi = simd_shuffle_xor(at, s);
        bool wins = ov > best || (ov == best && oi < at);
        bool take = oi >= 0 && (at < 0 || wins);
        best = take ? ov : best;
        at = take ? oi : at;
    }
    if (lane == 0) {
        d[row] = at < 0 ? 0 : at;
    }
}
