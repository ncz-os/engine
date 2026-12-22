// Fused zero-sync ROCm/HIP QSA sparse prefill & DFlash verify attention kernel.
//
// Computes exact QSA sparse attention (and causal dense prefix when `top_groups == nullptr`)
// directly from GPU-resident `top_groups` `[sparse_n, blocks]` (u32) + Eager or Paged KV cache
// without any GPU->CPU sync, CPU union(), CPU mask upload, or materialized K/V gather copy.
//
// Grid:  (sparse_n, kv_heads, 1)
// Block: (32, fold, 1)  where fold = heads / kv_heads (1..=16; Zen 7: fold=8 -> 256 threads)
// LDS:   ~16.5 KiB (`k_sh[16][264]` + `v_sh[16][264]`) -> high occupancy on RDNA3/3.5 & CDNA.
// Wave:  Portable 32-lane butterfly reduction (`__shfl_xor(..., 32)`) works identically on
//        both Wave32 (RDNA3/3.5 gfx1151) and Wave64 (CDNA gfx9xx).

#include "hip/hip_runtime.h"
#include "hip/hip_bf16.h"
#include "hip/hip_fp16.h"
#include <math.h>
#include <stdint.h>

namespace {

constexpr uint32_t HD = 256u;
// +8 halfs (16 bytes) keeps 128-bit uint4 alignment while eliminating 16-way LDS bank conflicts
// on strided column writes for Paged Layout::Value.
constexpr uint32_t HD_PAD = 264u;
constexpr uint32_t TILE_TOKS = 16u;
constexpr uint32_t VEC8_PER_ROW = HD / 8u; // 32 uint4 (128-bit) loads per 256-half row
constexpr float LOG2_E = 1.4426950408889634f;

template <typename T>
struct TypeTraits;

template <>
struct TypeTraits<__hip_bfloat16> {
    __device__ __forceinline__ static float to_f32(__hip_bfloat16 v) {
        return __bfloat162float(v);
    }
    __device__ __forceinline__ static __hip_bfloat16 from_f32(float v) {
        return __float2bfloat16(v);
    }
};

template <>
struct TypeTraits<__half> {
    __device__ __forceinline__ static float to_f32(__half v) {
        return __half2float(v);
    }
    __device__ __forceinline__ static __half from_f32(float v) {
        return __float2half(v);
    }
};

struct Half8 {
    uint4 raw;
};

template <typename T>
__device__ __forceinline__ void unpack_half8(const uint4 raw, float4 &lo, float4 &hi) {
    const T *vals = reinterpret_cast<const T *>(&raw);
    lo.x = TypeTraits<T>::to_f32(vals[0]);
    lo.y = TypeTraits<T>::to_f32(vals[1]);
    lo.z = TypeTraits<T>::to_f32(vals[2]);
    lo.w = TypeTraits<T>::to_f32(vals[3]);
    hi.x = TypeTraits<T>::to_f32(vals[4]);
    hi.y = TypeTraits<T>::to_f32(vals[5]);
    hi.z = TypeTraits<T>::to_f32(vals[6]);
    hi.w = TypeTraits<T>::to_f32(vals[7]);
}

template <typename T>
__device__ __forceinline__ uint4 pack_half8(const float4 lo, const float4 hi) {
    uint4 out;
    T *vals = reinterpret_cast<T *>(&out);
    vals[0] = TypeTraits<T>::from_f32(lo.x);
    vals[1] = TypeTraits<T>::from_f32(lo.y);
    vals[2] = TypeTraits<T>::from_f32(lo.z);
    vals[3] = TypeTraits<T>::from_f32(lo.w);
    vals[4] = TypeTraits<T>::from_f32(hi.x);
    vals[5] = TypeTraits<T>::from_f32(hi.y);
    vals[6] = TypeTraits<T>::from_f32(hi.z);
    vals[7] = TypeTraits<T>::from_f32(hi.w);
    return out;
}

__device__ __forceinline__ float dot4(const float4 a, const float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float4 fma4(float s, const float4 v, const float4 acc) {
    return make_float4(
        fmaf(s, v.x, acc.x),
        fmaf(s, v.y, acc.y),
        fmaf(s, v.z, acc.z),
        fmaf(s, v.w, acc.w));
}

__device__ __forceinline__ float4 scale4(const float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

// 32-lane butterfly reduction; width=32 isolates each 32-lane sub-group on both Wave32 & Wave64.
__device__ __forceinline__ float subwarp32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Software OCP FP8 E4M3FN decoder (bias=7, no Inf, NaN=0x7F/0xFF).
__device__ __forceinline__ float qsa_fp8_e4m3_to_f32(uint8_t v) {
    const uint32_t s = (v >> 7) & 1u;
    const uint32_t exp = (v >> 3) & 0xFu;
    const uint32_t man = v & 0x7u;
    if (exp == 0u) {
        if (man == 0u) {
            return s ? -0.0f : 0.0f;
        }
        const float val = static_cast<float>(man) * (1.0f / 512.0f);
        return s ? -val : val;
    }
    if (exp == 0xFu && man == 0x7u) {
        return NAN;
    }
    const float val = ldexpf(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
    return s ? -val : val;
}

// Fill the next tile of up to TILE_TOKS logical token IDs for query position `pos`.
// - Dense mode (`top_groups == nullptr`): streams `0..=pos` directly.
// - Sparse mode (`top_groups != nullptr`): streams `top_groups[q_idx] * ratio + (0..ratio)`
//   followed by the causal open tail `tail_start..=pos`.
__device__ __forceinline__ uint32_t next_token_tile(
    const uint32_t *__restrict__ g_row,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos,
    uint32_t &b_cursor,
    uint32_t &tail_done,
    uint32_t *__restrict__ tok_ids) {
    uint32_t cnt = 0u;
    if (g_row == nullptr) {
        const uint32_t total = pos + 1u;
        while (tail_done < total && cnt < TILE_TOKS) {
            tok_ids[cnt++] = tail_done++;
        }
        return cnt;
    }
    const uint32_t tail_start = ((pos + 1u) / ratio) * ratio;
    const uint32_t tail_len = (pos + 1u) - tail_start;
    while (b_cursor < blocks && (cnt + ratio) <= TILE_TOKS) {
        uint32_t g = g_row[b_cursor];
        if (g == 0xFFFFFFFFu) {
            b_cursor = blocks;
            break;
        }
        uint32_t t0 = g * ratio;
        for (uint32_t r = 0u; r < ratio; ++r) {
            tok_ids[cnt + r] = t0 + r;
        }
        cnt += ratio;
        b_cursor += 1u;
    }
    if (b_cursor >= blocks && tail_done < tail_len) {
        while (tail_done < tail_len && cnt < TILE_TOKS) {
            tok_ids[cnt++] = tail_start + tail_done++;
        }
    }
    return cnt;
}

// KV cache modes:
//   0 = Eager `[1, kv_heads, kv_stride, 256]`
//   1 = Paged Standard: K `[num_blocks, kv_heads, chunks, block_size, x]` (chunks*x == 256)
//                       V `[num_blocks, kv_heads, 256, block_size]`
//   2 = Paged HND:      K & V `[num_blocks, kv_heads, block_size, 256]`
//   3 = Paged Standard FP8 (F8E4M3 bytes with optional scalar/per-head F32 scales)
template <typename T, int KV_MODE>
__global__ void qsa_sparse_prefill_hd256_kernel(
    const T *__restrict__ q,
    const void *__restrict__ k_void,
    const void *__restrict__ v_void,
    const float *__restrict__ k_scale,
    const float *__restrict__ v_scale,
    uint32_t k_scale_per_head,
    uint32_t v_scale_per_head,
    const uint32_t *__restrict__ top_groups,
    const uint32_t *__restrict__ block_table,
    T *__restrict__ out,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t kv_stride,   // Eager: kv_stride; Paged: block_size
    uint32_t k_x,         // Paged Standard: x (8 for bf16/f16, 16 for fp8); unused otherwise
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    float scale) {
    const T *__restrict__ k = reinterpret_cast<const T *>(k_void);
    const T *__restrict__ v = reinterpret_cast<const T *>(v_void);
    const uint8_t *__restrict__ k_u8 = reinterpret_cast<const uint8_t *>(k_void);
    const uint8_t *__restrict__ v_u8 = reinterpret_cast<const uint8_t *>(v_void);
    alignas(16) __shared__ T k_sh[TILE_TOKS][HD_PAD];
    alignas(16) __shared__ T v_sh[TILE_TOKS][HD_PAD];
    __shared__ uint32_t tok_ids[TILE_TOKS];
    __shared__ uint32_t sh_phys_blk[TILE_TOKS];
    __shared__ uint32_t sh_blk_off[TILE_TOKS];
    __shared__ uint32_t tile_count_sh;
    __shared__ uint32_t tile_grp4_aligned_sh;

    const uint32_t q_idx = blockIdx.x;
    const uint32_t kv_head = blockIdx.y;
    const uint32_t lane = threadIdx.x; // 0..31
    const uint32_t sg = threadIdx.y;   // 0..fold-1
    if (q_idx >= sparse_n || sg >= fold) {
        return;
    }

    const uint32_t n_threads = 32u * fold;
    const uint32_t tid = sg * 32u + lane;
    const uint32_t head = kv_head * fold + sg;

    // Load Q[head, q_idx, lane*8 .. lane*8 + 8] via 128-bit load, pre-scaled by scale * log2(e).
    const T *q_row = q + ((uint64_t)head * sparse_n + q_idx) * HD;
    const uint4 q_raw = reinterpret_cast<const uint4 *>(q_row)[lane];
    float4 q0, q1;
    unpack_half8<T>(q_raw, q0, q1);
    const float q_scale = scale * LOG2_E;
    q0 = scale4(q0, q_scale);
    q1 = scale4(q1, q_scale);

    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_i = -INFINITY;
    float l_i = 0.0f;

    const uint32_t *g_row =
        (top_groups != nullptr) ? (top_groups + (uint64_t)q_idx * blocks) : nullptr;
    const uint32_t pos = pos_start + q_idx;

    const T *k_base_eager = (KV_MODE == 0) ? (k + (uint64_t)kv_head * kv_stride * HD) : nullptr;
    const T *v_base_eager = (KV_MODE == 0) ? (v + (uint64_t)kv_head * kv_stride * HD) : nullptr;

    uint32_t b_cursor = 0u;
    uint32_t tail_done = 0u;

    while (true) {
        if (tid == 0u) {
            uint32_t cnt = next_token_tile(g_row, blocks, ratio, pos, b_cursor, tail_done, tok_ids);
            if constexpr (KV_MODE != 0) {
                for (uint32_t t = 0u; t < cnt; ++t) {
                    uint32_t tok = tok_ids[t];
                    sh_phys_blk[t] = block_table[tok / kv_stride];
                    sh_blk_off[t] = tok % kv_stride;
                }
                if constexpr (KV_MODE == 1) {
                    uint32_t ok = (cnt == TILE_TOKS) ? 1u : 0u;
                    if (ok) {
                        for (uint32_t g = 0u; g < (TILE_TOKS / 4u); ++g) {
                            uint32_t t0 = g * 4u;
                            uint32_t pb = sh_phys_blk[t0];
                            uint32_t bo = sh_blk_off[t0];
                            if ((bo & 3u) != 0u ||
                                sh_phys_blk[t0 + 1u] != pb || sh_blk_off[t0 + 1u] != bo + 1u ||
                                sh_phys_blk[t0 + 2u] != pb || sh_blk_off[t0 + 2u] != bo + 2u ||
                                sh_phys_blk[t0 + 3u] != pb || sh_blk_off[t0 + 3u] != bo + 3u) {
                                ok = 0u;
                                break;
                            }
                        }
                    }
                    tile_grp4_aligned_sh = ok;
                }
            }
            tile_count_sh = cnt;
        }
        __syncthreads();

        const uint32_t count = tile_count_sh;
        if (count == 0u) {
            break;
        }

        // Cooperatively load K and V tiles into LDS.
        if constexpr (KV_MODE == 0) {
            // Eager `[1, kv_heads, kv_stride, 256]`: 128-bit coalesced vector loads (8 halfs each).
            const uint32_t total_vec = count * VEC8_PER_ROW;
            for (uint32_t idx = tid; idx < total_vec; idx += n_threads) {
                const uint32_t t = idx >> 5;
                const uint32_t v_off = idx & 31u;
                const uint64_t row_off = (uint64_t)tok_ids[t] * HD;
                reinterpret_cast<uint4 *>(&k_sh[t][0])[v_off] =
                    reinterpret_cast<const uint4 *>(k_base_eager + row_off)[v_off];
                reinterpret_cast<uint4 *>(&v_sh[t][0])[v_off] =
                    reinterpret_cast<const uint4 *>(v_base_eager + row_off)[v_off];
            }
        } else if constexpr (KV_MODE == 2) {
            // Paged HND `[num_blocks, kv_heads, block_size, 256]`: 128-bit vector loads.
            const uint32_t total_vec = count * VEC8_PER_ROW;
            for (uint32_t idx = tid; idx < total_vec; idx += n_threads) {
                const uint32_t t = idx >> 5;
                const uint32_t v_off = idx & 31u;
                const uint64_t row_off =
                    (((uint64_t)sh_phys_blk[t] * kv_heads + kv_head) * kv_stride +
                     sh_blk_off[t]) *
                    HD;
                reinterpret_cast<uint4 *>(&k_sh[t][0])[v_off] =
                    reinterpret_cast<const uint4 *>(k + row_off)[v_off];
                reinterpret_cast<uint4 *>(&v_sh[t][0])[v_off] =
                    reinterpret_cast<const uint4 *>(v + row_off)[v_off];
            }
        } else if constexpr (KV_MODE == 3) {
            // Paged Standard FP8 (F8E4M3): dequantize into LDS `k_sh`/`v_sh` as `T` so the
            // online-softmax FMA loop stays 100% shared with zero extra LDS footprint.
            const float ks = (k_scale != nullptr)
                                 ? k_scale[k_scale_per_head ? kv_head : 0u]
                                 : 1.0f;
            const float vs = (v_scale != nullptr)
                                 ? v_scale[v_scale_per_head ? kv_head : 0u]
                                 : 1.0f;
            const uint32_t chunks = HD / k_x;
            const uint32_t total_elems = count * HD;
            for (uint32_t idx = tid; idx < total_elems; idx += n_threads) {
                const uint32_t t = idx >> 8;
                const uint32_t d = idx & 255u;
                const uint32_t c = d / k_x;
                const uint32_t xi = d % k_x;
                const uint64_t k_off =
                    ((((uint64_t)sh_phys_blk[t] * kv_heads + kv_head) * chunks + c) * kv_stride +
                     sh_blk_off[t]) *
                        k_x +
                    xi;
                const uint64_t v_off =
                    (((uint64_t)sh_phys_blk[t] * kv_heads + kv_head) * HD + d) * kv_stride +
                    sh_blk_off[t];
                k_sh[t][d] = TypeTraits<T>::from_f32(qsa_fp8_e4m3_to_f32(k_u8[k_off]) * ks);
                v_sh[t][d] = TypeTraits<T>::from_f32(qsa_fp8_e4m3_to_f32(v_u8[v_off]) * vs);
            }
        } else {
            // Paged Standard:
            // K `[num_blocks, kv_heads, chunks, block_size, x]` (chunks = 256 / x)
            // V `[num_blocks, kv_heads, 256, block_size]`
            if (k_x == 8u) {
                // Fast path: x == 8 halfs == 16 bytes -> 1 uint4 load per chunk!
                // Map `t` innermost so 4 consecutive tokens in a ratio=4 group (64B) or
                // 16 consecutive dense tokens (256B) coalesce into single L2 cache lines!
                const uint32_t total_vec = count * VEC8_PER_ROW;
                if (count == TILE_TOKS) {
                    for (uint32_t idx = tid; idx < total_vec; idx += n_threads) {
                        const uint32_t t = idx & (TILE_TOKS - 1u);
                        const uint32_t c = idx >> 4;
                        const uint64_t k_off =
                            ((((uint64_t)sh_phys_blk[t] * kv_heads + kv_head) * 32ull + c) *
                                 kv_stride +
                             sh_blk_off[t]) *
                            8ull;
                        reinterpret_cast<uint4 *>(&k_sh[t][0])[c] =
                            *reinterpret_cast<const uint4 *>(k + k_off);
                    }
                } else {
                    for (uint32_t idx = tid; idx < total_vec; idx += n_threads) {
                        const uint32_t t = idx >> 5;
                        const uint32_t c = idx & 31u;
                        const uint64_t k_off =
                            ((((uint64_t)sh_phys_blk[t] * kv_heads + kv_head) * 32ull + c) *
                                 kv_stride +
                             sh_blk_off[t]) *
                            8ull;
                        reinterpret_cast<uint4 *>(&k_sh[t][0])[c] =
                            *reinterpret_cast<const uint4 *>(k + k_off);
                    }
                }
            } else {
                const uint32_t chunks = HD / k_x;
                const uint32_t total_elems = count * HD;
                for (uint32_t idx = tid; idx < total_elems; idx += n_threads) {
                    const uint32_t t = idx >> 8;
                    const uint32_t d = idx & 255u;
                    const uint32_t c = d / k_x;
                    const uint32_t xi = d % k_x;
                    const uint64_t k_off =
                        ((((uint64_t)sh_phys_blk[t] * kv_heads + kv_head) * chunks + c) *
                             kv_stride +
                         sh_blk_off[t]) *
                            k_x +
                        xi;
                    k_sh[t][d] = k[k_off];
                }
            }
            // V `[num_blocks, kv_heads, 256, block_size]`:
            // When all 4 token groups in the tile are 4-aligned contiguous inside their blocks
            // (100% of dense tiles and ratio=4 sparse tiles), issue 1 64-bit uint2 load per
            // 4-token group (4x fewer load instructions & zero integer div/mod!).
            if (tile_grp4_aligned_sh) {
                const uint32_t total_v4 = (TILE_TOKS / 4u) * HD; // 1024 uint2 loads
                for (uint32_t idx = tid; idx < total_v4; idx += n_threads) {
                    const uint32_t g = idx & 3u;
                    const uint32_t d = idx >> 2;
                    const uint32_t t0 = g * 4u;
                    const uint64_t v_off =
                        (((uint64_t)sh_phys_blk[t0] * kv_heads + kv_head) * HD + d) * kv_stride +
                        sh_blk_off[t0];
                    const uint2 packed = *reinterpret_cast<const uint2 *>(v + v_off);
                    T vals[4];
                    static_assert(sizeof(vals) == sizeof(uint2), "T must be 2 bytes");
                    __builtin_memcpy(vals, &packed, sizeof(uint2));
                    v_sh[t0 + 0u][d] = vals[0];
                    v_sh[t0 + 1u][d] = vals[1];
                    v_sh[t0 + 2u][d] = vals[2];
                    v_sh[t0 + 3u][d] = vals[3];
                }
            } else {
                const uint32_t total_v = count * HD;
                for (uint32_t idx = tid; idx < total_v; idx += n_threads) {
                    const uint32_t t = idx % count;
                    const uint32_t d = idx / count;
                    const uint64_t v_off =
                        (((uint64_t)sh_phys_blk[t] * kv_heads + kv_head) * HD + d) * kv_stride +
                        sh_blk_off[t];
                    v_sh[t][d] = v[v_off];
                }
            }
        }
        __syncthreads();

        // Score all `count` keys across all `fold` query heads in parallel.
        float scores[TILE_TOKS];
        float m_tile = -INFINITY;
        for (uint32_t t = 0u; t < count; ++t) {
            const uint4 k_raw = reinterpret_cast<const uint4 *>(&k_sh[t][0])[lane];
            float4 k0, k1;
            unpack_half8<T>(k_raw, k0, k1);
            float d = dot4(q0, k0) + dot4(q1, k1);
            float s = subwarp32_sum(d);
            scores[t] = s;
            m_tile = fmaxf(m_tile, s);
        }

        // Online FlashAttention softmax update (1 rescale per tile, hardware exp2f).
        float m_new = fmaxf(m_i, m_tile);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
        l_i *= alpha;
        o0 = scale4(o0, alpha);
        o1 = scale4(o1, alpha);
        for (uint32_t t = 0u; t < count; ++t) {
            float prob = exp2f(scores[t] - m_new);
            l_i += prob;
            const uint4 v_raw = reinterpret_cast<const uint4 *>(&v_sh[t][0])[lane];
            float4 v0, v1;
            unpack_half8<T>(v_raw, v0, v1);
            o0 = fma4(prob, v0, o0);
            o1 = fma4(prob, v1, o1);
        }
        m_i = m_new;
        __syncthreads();
    }

    // Normalize and store output[head, q_idx, lane*8 .. lane*8 + 8] via 128-bit store.
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    T *out_row = out + ((uint64_t)head * sparse_n + q_idx) * HD;
    reinterpret_cast<uint4 *>(out_row)[lane] = pack_half8<T>(scale4(o0, inv_l), scale4(o1, inv_l));
}

template <typename T, int KV_MODE>
inline int launch_qsa_sparse_prefill_hd256(
    const void *q,
    const void *k,
    const void *v,
    const float *k_scale,
    const float *v_scale,
    uint32_t k_scale_per_head,
    uint32_t v_scale_per_head,
    const uint32_t *top_groups,
    const uint32_t *block_table,
    void *out,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t kv_stride,
    uint32_t k_x,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    float scale,
    int64_t stream) {
    if (sparse_n == 0u || kv_heads == 0u || fold == 0u || fold > 16u) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const dim3 grid(sparse_n, kv_heads, 1u);
    const dim3 block(32u, fold, 1u);
    const hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        (qsa_sparse_prefill_hd256_kernel<T, KV_MODE>),
        grid,
        block,
        0,
        hip_stream,
        reinterpret_cast<const T *>(q),
        k,
        v,
        k_scale,
        v_scale,
        k_scale_per_head,
        v_scale_per_head,
        top_groups,
        block_table,
        reinterpret_cast<T *>(out),
        sparse_n,
        kv_heads,
        kv_stride,
        k_x,
        blocks,
        ratio,
        pos_start,
        fold,
        scale);
    return static_cast<int>(hipGetLastError());
}

// Single-launch batched gather of prior raw index keys `[B, num_prior, dim]` from a 1-head paged
// index V cache (Standard Value `[blocks, 1, dim, block_size]` or HND `[blocks, 1, block_size, dim]`,
// supporting F16/BF16/F32/F8E4M3). Rows with `close_mask[b] == 0.0f` write exact zeros without
// touching the cache, keeping batched dense QSA group-closing 100% hipGraph-capturable.
__device__ __forceinline__ float qsa_idx_load_f32(
    const void *cache, size_t idx, int cache_dtype, float fp8_scale) {
    if (cache_dtype == 0) {
        return __half2float(static_cast<const __half *>(cache)[idx]);
    } else if (cache_dtype == 1) {
        return __bfloat162float(static_cast<const __hip_bfloat16 *>(cache)[idx]);
    } else if (cache_dtype == 2) {
        return static_cast<const float *>(cache)[idx];
    } else {
        return qsa_fp8_e4m3_to_f32(static_cast<const uint8_t *>(cache)[idx]) * fp8_scale;
    }
}

__device__ __forceinline__ void qsa_idx_store_f32(
    void *out, size_t idx, int out_dtype, float val) {
    if (out_dtype == 0) {
        static_cast<__half *>(out)[idx] = __float2half(val);
    } else if (out_dtype == 1) {
        static_cast<__hip_bfloat16 *>(out)[idx] = __float2bfloat16(val);
    } else {
        static_cast<float *>(out)[idx] = val;
    }
}

__global__ void qsa_gather_batched_index_values_rocm_kernel(
    const void *__restrict__ v_cache,
    const float *__restrict__ v_scale,
    const uint32_t *__restrict__ block_tables,
    const uint32_t *__restrict__ prior_tokens,
    const float *__restrict__ close_mask,
    void *__restrict__ out,
    uint32_t batch_size,
    uint32_t num_prior,
    uint32_t dim,
    uint32_t block_size,
    uint32_t table_stride,
    int cache_layout,
    int cache_dtype,
    int out_dtype) {
    const uint32_t b = blockIdx.x;
    const uint32_t p = blockIdx.y;
    if (b >= batch_size || p >= num_prior) {
        return;
    }
    const bool active = close_mask[b] != 0.0f;
    uint32_t blk = 0u;
    uint32_t off = 0u;
    bool in_bounds = false;
    if (active) {
        const uint32_t tok = prior_tokens[(size_t)b * num_prior + p];
        const uint32_t log_blk = tok / block_size;
        off = tok % block_size;
        if (log_blk < table_stride) {
            blk = block_tables[(size_t)b * table_stride + log_blk];
            in_bounds = true;
        }
    }
    const float fp8_scale = (cache_dtype == 3 && v_scale != nullptr) ? v_scale[0] : 1.0f;
    for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        float val = 0.0f;
        if (in_bounds) {
            const size_t src_idx =
                (cache_layout == 0)
                    ? (((size_t)blk * (size_t)dim + (size_t)d) * (size_t)block_size + (size_t)off)
                    : (((size_t)blk * (size_t)block_size + (size_t)off) * (size_t)dim + (size_t)d);
            val = qsa_idx_load_f32(v_cache, src_idx, cache_dtype, fp8_scale);
        }
        const size_t dst_idx = ((size_t)b * num_prior + p) * dim + d;
        qsa_idx_store_f32(out, dst_idx, out_dtype, val);
    }
}

} // namespace

extern "C" int qsa_sparse_prefill_eager_bf16_hd256(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    void *out,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t kv_stride,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    float scale,
    int64_t stream) {
    return launch_qsa_sparse_prefill_hd256<__hip_bfloat16, 0>(
        q, k, v, nullptr, nullptr, 0u, 0u, top_groups, nullptr, out, sparse_n, kv_heads, kv_stride,
        0u, blocks, ratio, pos_start, fold, scale, stream);
}

extern "C" int qsa_sparse_prefill_eager_f16_hd256(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    void *out,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t kv_stride,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    float scale,
    int64_t stream) {
    return launch_qsa_sparse_prefill_hd256<__half, 0>(
        q, k, v, nullptr, nullptr, 0u, 0u, top_groups, nullptr, out, sparse_n, kv_heads, kv_stride,
        0u, blocks, ratio, pos_start, fold, scale, stream);
}

extern "C" int qsa_sparse_prefill_paged_bf16_hd256(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    const uint32_t *block_table,
    void *out,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t block_size,
    uint32_t is_hnd,
    uint32_t k_x,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    float scale,
    int64_t stream) {
    if (is_hnd != 0u) {
        return launch_qsa_sparse_prefill_hd256<__hip_bfloat16, 2>(
            q, k, v, nullptr, nullptr, 0u, 0u, top_groups, block_table, out, sparse_n, kv_heads,
            block_size, k_x, blocks, ratio, pos_start, fold, scale, stream);
    }
    return launch_qsa_sparse_prefill_hd256<__hip_bfloat16, 1>(
        q, k, v, nullptr, nullptr, 0u, 0u, top_groups, block_table, out, sparse_n, kv_heads,
        block_size, k_x, blocks, ratio, pos_start, fold, scale, stream);
}

extern "C" int qsa_sparse_prefill_paged_f16_hd256(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    const uint32_t *block_table,
    void *out,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t block_size,
    uint32_t is_hnd,
    uint32_t k_x,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    float scale,
    int64_t stream) {
    if (is_hnd != 0u) {
        return launch_qsa_sparse_prefill_hd256<__half, 2>(
            q, k, v, nullptr, nullptr, 0u, 0u, top_groups, block_table, out, sparse_n, kv_heads,
            block_size, k_x, blocks, ratio, pos_start, fold, scale, stream);
    }
    return launch_qsa_sparse_prefill_hd256<__half, 1>(
        q, k, v, nullptr, nullptr, 0u, 0u, top_groups, block_table, out, sparse_n, kv_heads,
        block_size, k_x, blocks, ratio, pos_start, fold, scale, stream);
}

extern "C" int qsa_sparse_prefill_paged_fp8_bf16_hd256(
    const void *q,
    const void *k,
    const void *v,
    const float *k_scale,
    const float *v_scale,
    uint32_t k_scale_per_head,
    uint32_t v_scale_per_head,
    const uint32_t *top_groups,
    const uint32_t *block_table,
    void *out,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t block_size,
    uint32_t k_x,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    float scale,
    int64_t stream) {
    return launch_qsa_sparse_prefill_hd256<__hip_bfloat16, 3>(
        q, k, v, k_scale, v_scale, k_scale_per_head, v_scale_per_head, top_groups, block_table,
        out, sparse_n, kv_heads, block_size, k_x, blocks, ratio, pos_start, fold, scale, stream);
}

extern "C" int qsa_sparse_prefill_paged_fp8_f16_hd256(
    const void *q,
    const void *k,
    const void *v,
    const float *k_scale,
    const float *v_scale,
    uint32_t k_scale_per_head,
    uint32_t v_scale_per_head,
    const uint32_t *top_groups,
    const uint32_t *block_table,
    void *out,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t block_size,
    uint32_t k_x,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    float scale,
    int64_t stream) {
    return launch_qsa_sparse_prefill_hd256<__half, 3>(
        q, k, v, k_scale, v_scale, k_scale_per_head, v_scale_per_head, top_groups, block_table,
        out, sparse_n, kv_heads, block_size, k_x, blocks, ratio, pos_start, fold, scale, stream);
}

extern "C" int qsa_gather_batched_index_values_rocm_hip(
    const void *v_cache,
    const float *v_scale,
    const uint32_t *block_tables,
    const uint32_t *prior_tokens,
    const float *close_mask,
    void *out,
    uint32_t batch_size,
    uint32_t num_prior,
    uint32_t dim,
    uint32_t block_size,
    uint32_t table_stride,
    int cache_layout,
    int cache_dtype,
    int out_dtype,
    int64_t stream) {
    if (batch_size == 0u || num_prior == 0u || dim == 0u) {
        return static_cast<int>(hipSuccess);
    }
    uint32_t threads = dim < 256u ? ((dim + 31u) & ~31u) : 256u;
    if (threads < 32u) {
        threads = 32u;
    }
    dim3 grid(batch_size, num_prior, 1u);
    dim3 block(threads, 1u, 1u);
    hipLaunchKernelGGL(
        qsa_gather_batched_index_values_rocm_kernel,
        grid,
        block,
        0,
        reinterpret_cast<hipStream_t>(stream),
        v_cache,
        v_scale,
        block_tables,
        prior_tokens,
        close_mask,
        out,
        batch_size,
        num_prior,
        dim,
        block_size,
        table_stride,
        cache_layout,
        cache_dtype,
        out_dtype);
    return static_cast<int>(hipGetLastError());
}
