#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_fp16.h>
#endif

namespace strata::kernels {

// Prism/Buun Turbo3 wire layout. See tests/test_turbo3_pascal_wire.py for the host fixture.
struct Turbo3Block {
    uint16_t scale;
    uint8_t low[8];
    uint8_t high[4];
};
static_assert(sizeof(Turbo3Block) == 14);

inline bool kv_turbo3_enabled = false;  // chosen once before allocating a CUDA model's KV pools
inline constexpr int kTurbo3Group = 128;
inline constexpr int kTurbo3HeadBytes = 8 * sizeof(Turbo3Block);

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ float turbo3_code_value(int code) {
    const int magnitude = code < 4 ? code : 7 - code;
    const float v = magnitude == 0 ? 0.190685f : magnitude == 1 ? 0.117832f :
                    magnitude == 2 ? 0.065717f : 0.021460f;
    return code < 4 ? -v : v;
}

__device__ __forceinline__ float turbo3_load(const uint8_t* row, int dim) {
    const auto& b = reinterpret_cast<const Turbo3Block*>(row)[dim / 32];
    const int i = dim % 32;
    const int code = ((b.low[i / 4] >> (2 * (i % 4))) & 3) | (((b.high[i / 8] >> (i % 8)) & 1) << 2);
    return turbo3_code_value(code) * __half2float(__ushort_as_half(b.scale));
}
#endif

}  // namespace strata::kernels
