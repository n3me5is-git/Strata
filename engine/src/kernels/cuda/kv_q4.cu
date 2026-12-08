// src/kernels/cuda/kv_q4.cu - see include/strata/kernels/kv_q4.hpp. Q4_0 KV with Walsh-Hadamard rotation
// (from PR #21 by code-martin; KV-streaming integration and the deterministic group maximum added on merge).
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_q4: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

#if !defined(__HIPCC__)
__device__ __forceinline__ float turbo3_sign(float f, int lane, bool output) {
    const uint64_t bits = output
        ? (lane < 64 ? 0x3f628fdc16acee90ull : 0xbea56562b7a5357aull)
        : (lane < 64 ? 0x42f85949e46a0359ull : 0x49f250a9a4c63bbbull);
    return (bits >> (lane & 63)) & 1 ? -f : f;
}

__global__ void turbo3_rotate_kernel(const float* src, float* dst, bool inverse) {
    __shared__ float values[kTurbo3Group];
    const int lane = threadIdx.x;
    const int64_t offset = (int64_t) blockIdx.x * kTurbo3Group + lane;
    values[lane] = turbo3_sign(src[offset], lane, inverse);
    __syncthreads();
    for (int step = 1; step < kTurbo3Group; step *= 2) {
        if (lane < kTurbo3Group / 2) {
            const int a = (lane / step) * (2 * step) + lane % step;
            const float lo = values[a], hi = values[a + step];
            values[a] = lo + hi;
            values[a + step] = lo - hi;
        }
        __syncthreads();
    }
    dst[offset] = turbo3_sign(values[lane] * 0.08838834764831845f, lane, !inverse);
}

__device__ float turbo3_sum(float* scratch, float value) {
    const int lane = threadIdx.x;
    scratch[lane] = value;
    __syncthreads();
    for (int offset = kTurbo3Group / 2; offset; offset /= 2) {
        if (lane < offset) scratch[lane] += scratch[lane + offset];
        __syncthreads();
    }
    const float total = scratch[0];
    __syncthreads();
    return total;
}

__device__ void turbo3_store_group(uint8_t* pool, int64_t row, int half,
                                   const uint8_t* low, const uint8_t* high, uint16_t scale) {
    if (!pool) return;
    const int lane = threadIdx.x;
    auto* out = reinterpret_cast<Turbo3Block*>(pool + row * kTurbo3HeadBytes) + half * 4;
    if (lane < 4) out[lane].scale = scale;
    if (lane < 32) out[lane / 8].low[lane % 8] = low[lane];
    if (lane < 16) out[lane / 4].high[lane % 4] = high[lane];
}

__global__ void turbo3_append_kernel(uint8_t* k, uint8_t* v, const int32_t* page_table,
                                    const int32_t* steps, int step_stride, int64_t pos0,
                                    const float* K, const float* V, int heads, int page_size,
                                    KvHostPools host, KvHostPools stage) {
    __shared__ float reduction[kTurbo3Group];
    __shared__ uint8_t code[kTurbo3Group], lo[32], hi[16];
    const int t = blockIdx.x / 2, half = blockIdx.x % 2, head = blockIdx.y, lane = threadIdx.x;
    const bool value = blockIdx.z != 0;
    const int64_t pos = steps ? steps[(int64_t)t * step_stride + kStepPos] : pos0 + t;
    if (pos < 0) return;
    const int page = page_table[pos / page_size];
    const int64_t local = pos % page_size;
    const int64_t physical = ((int64_t) page * heads + head) * page_size + local;
    const int64_t logical = (pos / page_size * heads + head) * page_size + local;
    const float x = (value ? V : K)[((int64_t)t * heads + head) * 256 + half * kTurbo3Group + lane];
    const float norm = sqrtf(turbo3_sum(reduction, x * x));
    const float r = norm > 1e-10f ? x / norm : 0.f;
    const int ix = (r >= -0.154259f) + (r >= -0.091775f) + (r >= -0.043589f) + (r >= 0.f) +
                   (r >= 0.043589f) + (r >= 0.091775f) + (r >= 0.154259f);
    code[lane] = static_cast<uint8_t>(ix);
    const float centroid = turbo3_code_value(ix);
    const uint16_t scale = __half_as_ushort(__float2half_rn(norm / sqrtf(turbo3_sum(reduction, centroid * centroid))));
    if (lane < 32) {
        uint8_t packed = 0;
        for (int j = 0; j < 4; ++j) packed |= (code[4 * lane + j] & 3) << (2 * j);
        lo[lane] = packed;
    }
    if (lane < 16) {
        uint8_t packed = 0;
        for (int j = 0; j < 8; ++j) packed |= (code[8 * lane + j] >> 2) << j;
        hi[lane] = packed;
    }
    __syncthreads();
    if (page >= 0) turbo3_store_group(value ? v : k, physical, half, lo, hi, scale);
    turbo3_store_group(value ? host.v_q4 : host.k_q4, logical, half, lo, hi, scale);
    turbo3_store_group(value ? stage.v_q4 : stage.k_q4, logical, half, lo, hi, scale);
}
#endif

// Fast Walsh-Hadamard Transform for N = 256: one warp per row, 8 values per lane in registers.
// Orthonormal (scale 1/sqrt(256) = 1/16), so it is its own inverse.
__global__ void fwht256_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows, float scale) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;   // 8

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;

    const float* row_src = src + r * N;
    float* row_dst = dst + r * N;

    float reg[el_w];
    const int lane = threadIdx.x;

#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] = row_src[i * warp_size + lane] * scale;

    // the low 5 index bits live across lanes
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
    // the high 3 bits across each lane's registers
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < el_w; ++i) row_dst[i * warp_size + lane] = reg[i];
}

// One 32-value group in one warp (lane = element), ggml's q4_0: d = (the value of largest |x|) / -8,
// q = clamp(trunc(x / d + 8.5), 0, 15). Returns the scale bits; `byte` is lane t's packed byte for t < 16
// (element t in the low nibble, t + 16 in the high one). Ties in |x| resolve to the larger value in EVERY lane,
// so all lanes agree on d (a plain `a > amax` could leave lanes with opposite signs and one block two scales).
__device__ __forceinline__ uint16_t q4_group(float x, int lane, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    (void) lane;
    return f16_from_f32(d);
}

__device__ __forceinline__ void q4_store(uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

// One block = one 32-value group of one KV head of K (plane 0) or V (plane 1) for token step_idx; 32 threads.
__global__ void kv_append_q4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    int step_stride, int planes,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur,
                                    int kv_heads, int head_dim, int page_size, KvHostPools host) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = (blockIdx.z % (unsigned) planes) == 1u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * QK4_0 + t];
    uint8_t byte;
    const uint16_t d = q4_group(x, t, byte);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
    if (host.k_q4 != nullptr)
        q4_store(is_v ? host.v_q4 : host.k_q4, ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size), b, t,
                 d, byte);
}

// The prompt path: grid (T, kv_heads, groups), K then V; also into the staging pool (identity layout) when given.
__global__ void kv_append_q4_batch_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                          const int32_t* __restrict__ table, int64_t pos0,
                                          const float* __restrict__ K, const float* __restrict__ V,
                                          int kv_heads, int head_dim, int page_size, int is_v_grid, KvHostPools host,
                                          KvHostPools stage) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, b = blockIdx.z, th = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float x = (is_v ? V : K)[t * (kv_heads * head_dim) + h * head_dim + b * QK4_0 + th];
    uint8_t byte;
    const uint16_t d = q4_group(x, th, byte);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, th, d, byte);
    if (host.k_q4 != nullptr) q4_store(is_v ? host.v_q4 : host.k_q4, row_id, b, th, d, byte);
    if (stage.k_q4 != nullptr) q4_store(is_v ? stage.v_q4 : stage.k_q4, row_id, b, th, d, byte);
}

// Gather step[kStepWidth] cells into FP16 scratch (the non-fused attention paths)
__global__ void kv_gather_q4_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch, bool turbo3) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK4_0;                        // 8
    const int bytes_per_head = blocks_per_head * sizeof(block_q4_0);    // 144
    const long long total_blocks = n_ids * kv_heads * blocks_per_head;

    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int t = threadIdx.x;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
    const int dim = b * QK4_0 + t;
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + dim;
    if (turbo3) {
        k_scratch[dst_offset] = f16_from_f32(turbo3_load(k_q4 + row * kTurbo3HeadBytes, dim));
        v_scratch[dst_offset] = f16_from_f32(turbo3_load(v_q4 + row * kTurbo3HeadBytes, dim));
        return;
    }

    const block_q4_0* k_blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
    const block_q4_0* v_blk = reinterpret_cast<const block_q4_0*>(v_q4 + row * bytes_per_head) + b;
    const float kd = f32_from_f16(k_blk->d);
    const float vd = f32_from_f16(v_blk->d);
    const int j = t < 16 ? t : (t - 16);
    const uint8_t k_byte = k_blk->qs[j];
    const uint8_t v_byte = v_blk->qs[j];
    const int kq = (t < 16) ? ((k_byte & 0x0F) - 8) : ((k_byte >> 4) - 8);
    const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
    k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
    v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256) {
        std::fprintf(stderr, "%s: head_dim must be 256 (the Hadamard transform's size)\n", what);
        std::exit(1);
    }
}

}  // namespace

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
#if !defined(__HIPCC__)
    if (kv_turbo3_enabled) {
        turbo3_rotate_kernel<<<(unsigned) (2 * n_rows), kTurbo3Group, 0, (cudaStream_t) stream>>>(src, dst, false);
        return check("Turbo3 rotation");
    }
#endif
    const int rows_per_block = 4;
    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    fwht256_kernel<<<dim3((unsigned) num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        src, dst, n_rows, 1.0f / 16.0f);
    check("fwht256 launch");
}

#if !defined(__HIPCC__)
void turbo3_unrotate_cuda(float* data, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    turbo3_rotate_kernel<<<(unsigned) (2 * n_rows), kTurbo3Group, 0, (cudaStream_t) stream>>>(data, data, true);
    check("Turbo3 inverse rotation");
}
#endif

void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_q4");
    const int planes = (v_q4 == nullptr || (v_q4 == k_q4 && vcur == kcur)) ? 1 : 2;
#if !defined(__HIPCC__)
    if (kv_turbo3_enabled) {
        const dim3 grid(2 * n_steps, (unsigned) s.n_head_kv, planes);
        turbo3_append_kernel<<<grid, kTurbo3Group, 0, (cudaStream_t) stream>>>(k_q4, v_q4, page_table, step,
            step_stride, 0, kcur, vcur, (int) s.n_head_kv, (int) s.page_size, host ? *host : KvHostPools{}, {});
        return check("Turbo3 append steps");
    }
#endif
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (n_steps * planes));
    kv_append_q4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_q4 launch");
}

void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    kv_append_q4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_q4");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0));
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
#if !defined(__HIPCC__)
    if (kv_turbo3_enabled) {
        const dim3 groups((unsigned) (2 * T), (unsigned) s.n_head_kv, 2);
        turbo3_append_kernel<<<groups, kTurbo3Group, 0, cs>>>(k_q4, v_q4, page_table, nullptr, 0, pos0, K, V,
            (int) s.n_head_kv, (int) s.page_size, h, st);
        return check("Turbo3 append batch");
    }
#endif
    for (int is_v = 0; is_v < 2; ++is_v)
        kv_append_q4_batch_kernel<<<grid, 32, 0, cs>>>(k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                       (int) s.head_dim, (int) s.page_size, is_v, h, st);
    check("kv_append_q4 batch launch");
}

void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    const int blocks_per_head = (int) (s.head_dim / QK4_0);
    const int64_t total_blocks = max_ids * s.n_head_kv * blocks_per_head;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
    kv_gather_q4_kernel<<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch, kv_turbo3_enabled);
    check("kv_gather_q4 launch");
}

}  // namespace strata::kernels
