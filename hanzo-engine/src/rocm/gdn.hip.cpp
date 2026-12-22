// 2-stage Chunked WY GDN prefill kernels for ROCm/HIP (`chunk=16`, `K=128`, `V=128`).
//
// Accelerates Gated Delta Net (Zen 7 / Qwen3.5) prefill across all AMD GPU generations
// (RDNA3.5 gfx1151, RDNA3 gfx1100, RDNA4 gfx1201, CDNA3 gfx942) with Wave32/Wave64-portable
// 32-lane subwarp reductions (`__shfl_xor(..., 32)`) and full IEEE FP32 precision.
//
// Modes:
//   0 = Head-major (`q,k,v,out`: `[BH, S, 128]`, `q` pre-scaled by `1/sqrt(128)`)
//   1 = Layout-native (`q,k,v,out`: `[B, S, H, 128]`, `q` unscaled -> scaled in-kernel)
//   2 = Fused QGatedDeltaNet mixer prefill (`qkv`: `[B, S, (2*hk+hv)*128]` with tiled K-heads
//       `kh = h % hk`, raw `a, b` -> fused L2-norm + gating + WY recurrence + gated RMSNorm).
//
// Stage 1 (`gdn_wy_prepare_16_128_kernel<MODE>`):
//   Grid `(num_chunks, bh)`, Block `256`. Computes per-chunk cumulative decay G, lower-triangular
//   `A = beta * exp(G_t - G_s) * (K K^T)`, `D = exp(G_t - G_s) * (Q K^T)`, solves
//   `(I + A) Tb = diag(beta)` in parallel across 16 columns, and emits a compact 2320-byte
//   per-chunk record (`Tb`, `D`, `gates`, and `inv_q/inv_k` for MODE=2).
//
// Stage 2 (`gdn_wy_scan_16_128_kernel<MODE>`):
//   Grid `(4, bh)`, Block `128` (`4` logical 32-lane subwarps owning `V_BLK = 32` V-columns ->
//   `128` workgroups for 32-head Zen 7, saturating all 40 CUs on `gfx1151`).
//   Holds state `S[128, 32]` in `float4 s[8]` (32 VGPRs/lane, zero spills) and computes
//   `X = K @ S`, `Y = Q @ S`, `Z = V - gamma * X`, `U = Tb @ Z`, `O = gamma * Y + D @ U`,
//   `S <- factor * S + K^T @ (tail * U)` with bank-conflict-free 128-bit `float4` LDS reads.
//
// Stage 3 (`gdn_gated_rms_norm_128_inplace_kernel`, MODE=2 only):
//   Grid `(ceil(S/4), bh)`, Block `128` (4 subwarps x 32 lanes). Applies gated RMSNorm
//   `rms_norm(y, norm_w, eps) * act(z)` in-place on `out` with zero extra allocations.

#include "hip/hip_runtime.h"
#include "hip/hip_bf16.h"
#include "hip/hip_fp16.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <type_traits>

namespace gdn_wy {

constexpr int CHUNK = 16;
constexpr int DIM = 128;
constexpr int QK_STRIDE = 132;      // 128 + 4 pad (16B aligned, bank-conflict free)
constexpr int V_BLK = 32;           // 32 V-cols per workgroup (4 WGs/head)
constexpr int V_STRIDE = 36;        // 32 + 4 pad (16B aligned)
constexpr int REC_TB_OFF = 0;       // 256 floats (16x16)
constexpr int REC_D_OFF = 256;      // 256 floats (16x16)
constexpr int REC_GATES_OFF = 512;  // 36 floats: gamma[16], tail[16], factor, 3 pad
constexpr int REC_INVQ_OFF = 548;   // 16 floats: inv_norm_q * qscale (MODE == 2)
constexpr int REC_INVK_OFF = 564;   // 16 floats: inv_norm_k (MODE == 2)
constexpr int REC_FLOATS = 580;     // 2320 bytes per (bh, chunk) record (16B aligned)
constexpr float L2_NORM_EPS = 1e-6f;

__device__ __forceinline__ float dot4(const float4 a, const float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float4 scale4(const float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

__device__ __forceinline__ float subwarp32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float subwarp16_sum(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

template <int MODE>
__global__ __launch_bounds__(256) void gdn_wy_prepare_16_128_kernel(
    const float *__restrict__ q_or_qkv,
    const float *__restrict__ k,
    const float *__restrict__ g_or_a,
    const float *__restrict__ beta_or_b,
    const float *__restrict__ a_coef,
    const float *__restrict__ dt_bias,
    float *__restrict__ scratch,
    int seq_len,
    int num_chunks,
    int hk,
    int hv,
    float qscale) {
    const int ch = static_cast<int>(blockIdx.x);
    const int bh = static_cast<int>(blockIdx.y);
    if (ch >= num_chunks) {
        return;
    }

    const int chunk_start = ch * CHUNK;
    const int rem = seq_len - chunk_start;
    const int len = rem < CHUNK ? rem : CHUNK;
    if (len <= 0) {
        return;
    }

    const int b_idx = (MODE == 0) ? bh : (bh / hv);
    const int h = (MODE == 0) ? 0 : (bh % hv);
    const int kh = (MODE == 2) ? (h % hk) : h;

    const size_t tok_q = (MODE == 0)
                             ? static_cast<size_t>(DIM)
                             : ((MODE == 1) ? static_cast<size_t>(hv) * DIM
                                            : static_cast<size_t>(2 * hk + hv) * DIM);
    const size_t tok_gb = (MODE == 0) ? static_cast<size_t>(1) : static_cast<size_t>(hv);
    const size_t row_base = static_cast<size_t>(b_idx) * static_cast<size_t>(seq_len) +
                            static_cast<size_t>(chunk_start);

    const float *q_ch =
        q_or_qkv + row_base * tok_q + static_cast<size_t>(kh) * DIM;
    const float *k_ch =
        (MODE == 2)
            ? (q_or_qkv + row_base * tok_q + static_cast<size_t>(hk + kh) * DIM)
            : (k + row_base * tok_q + static_cast<size_t>(h) * DIM);
    const float *g_ch = g_or_a + row_base * tok_gb + h;
    const float *b_ch = beta_or_b + row_base * tok_gb + h;

    float *rec = scratch + (static_cast<size_t>(bh) * num_chunks + ch) * REC_FLOATS;

    alignas(16) __shared__ float sm_q[CHUNK][QK_STRIDE];
    alignas(16) __shared__ float sm_k[CHUNK][QK_STRIDE];
    __shared__ float sm_G[CHUNK];
    __shared__ float sm_beta[CHUNK];
    __shared__ float sm_A[CHUNK][CHUNK + 1];
    __shared__ float sm_invq[CHUNK];
    __shared__ float sm_invk[CHUNK];

    const int tid = static_cast<int>(threadIdx.x);

    // Cooperative float4 load of Q and K (512 float4s across 256 threads = 2 loads/thread).
    for (int idx = tid; idx < CHUNK * (DIM / 4); idx += 256) {
        const int t = idx >> 5;
        const int c4 = (idx & 31) * 4;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < len) {
            qv = *reinterpret_cast<const float4 *>(q_ch + static_cast<size_t>(t) * tok_q + c4);
            kv = *reinterpret_cast<const float4 *>(k_ch + static_cast<size_t>(t) * tok_q + c4);
            if constexpr (MODE == 1) {
                qv = scale4(qv, qscale);
            }
        }
        *reinterpret_cast<float4 *>(&sm_q[t][c4]) = qv;
        *reinterpret_cast<float4 *>(&sm_k[t][c4]) = kv;
    }

    if (tid < CHUNK) {
        float gv = 0.0f;
        float bv = 0.0f;
        if (tid < len) {
            const float raw_g = g_ch[static_cast<size_t>(tid) * tok_gb];
            const float raw_b = b_ch[static_cast<size_t>(tid) * tok_gb];
            if constexpr (MODE == 2) {
                bv = 1.0f / (1.0f + expf(-raw_b));
                const float sp_in = raw_g + dt_bias[h];
                const float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
                gv = a_coef[h] * sp;
            } else {
                gv = raw_g;
                bv = raw_b;
            }
        }
        sm_G[tid] = gv;
        sm_beta[tid] = bv;
    }
    __syncthreads();

    // Fused mixer mode: L2-normalize Q (with qscale) and K in LDS across 16 threads/row.
    if constexpr (MODE == 2) {
        const int row = tid >> 4;     // 0..15
        const int lane16 = tid & 15;  // 0..15
        const int c0 = lane16 * 8;
        const int c1 = c0 + 4;
        float4 q0 = *reinterpret_cast<const float4 *>(&sm_q[row][c0]);
        float4 q1 = *reinterpret_cast<const float4 *>(&sm_q[row][c1]);
        float4 k0 = *reinterpret_cast<const float4 *>(&sm_k[row][c0]);
        float4 k1 = *reinterpret_cast<const float4 *>(&sm_k[row][c1]);
        const float ssq = subwarp16_sum(dot4(q0, q0) + dot4(q1, q1));
        const float ssk = subwarp16_sum(dot4(k0, k0) + dot4(k1, k1));
        const float iq = (row < len) ? (rsqrtf(ssq + L2_NORM_EPS) * qscale) : 0.0f;
        const float ik = (row < len) ? rsqrtf(ssk + L2_NORM_EPS) : 0.0f;
        *reinterpret_cast<float4 *>(&sm_q[row][c0]) = scale4(q0, iq);
        *reinterpret_cast<float4 *>(&sm_q[row][c1]) = scale4(q1, iq);
        *reinterpret_cast<float4 *>(&sm_k[row][c0]) = scale4(k0, ik);
        *reinterpret_cast<float4 *>(&sm_k[row][c1]) = scale4(k1, ik);
        if (lane16 == 0) {
            sm_invq[row] = iq;
            sm_invk[row] = ik;
        }
    }

    if (tid == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
            acc += sm_G[i];
            sm_G[i] = acc;
        }
    }
    __syncthreads();

    // 1 thread per (t, s) entry of 16x16 lower-triangular K K^T and Q K^T.
    const int t = tid >> 4;
    const int s = tid & 15;
    float kk = 0.0f;
    float qk = 0.0f;
    if (s <= t && t < len) {
        const float4 *kt4 = reinterpret_cast<const float4 *>(&sm_k[t][0]);
        const float4 *ks4 = reinterpret_cast<const float4 *>(&sm_k[s][0]);
        const float4 *qt4 = reinterpret_cast<const float4 *>(&sm_q[t][0]);
#pragma unroll 8
        for (int c = 0; c < DIM / 4; ++c) {
            const float4 kt = kt4[c];
            const float4 ks = ks4[c];
            const float4 qt = qt4[c];
            kk = fmaf(kt.x, ks.x, fmaf(kt.y, ks.y, fmaf(kt.z, ks.z, fmaf(kt.w, ks.w, kk))));
            qk = fmaf(qt.x, ks.x, fmaf(qt.y, ks.y, fmaf(qt.z, ks.z, fmaf(qt.w, ks.w, qk))));
        }
    }
    const float decay = (s <= t && t < len) ? ((s < t) ? expf(sm_G[t] - sm_G[s]) : 1.0f) : 0.0f;
    sm_A[t][s] = (s < t && t < len) ? (sm_beta[t] * decay * kk) : 0.0f;
    rec[REC_D_OFF + t * CHUNK + s] = (s <= t && t < len) ? (decay * qk) : 0.0f;
    __syncthreads();

    // Solve unit lower-triangular (I + A) * Tb = diag(beta) in parallel across 16 columns.
    if (tid < CHUNK) {
        const int col = tid;
        const float b_col = (col < len) ? sm_beta[col] : 0.0f;
        float x[CHUNK];
#pragma unroll
        for (int r = 0; r < CHUNK; ++r) {
            if (r < col) {
                x[r] = 0.0f;
                rec[REC_TB_OFF + r * CHUNK + col] = 0.0f;
            } else if (r == col) {
                x[r] = b_col;
                rec[REC_TB_OFF + r * CHUNK + col] = b_col;
            } else {
                float acc = 0.0f;
                for (int m = col; m < r; ++m) {
                    acc = fmaf(sm_A[r][m], x[m], acc);
                }
                const float val = (r < len) ? -acc : 0.0f;
                x[r] = val;
                rec[REC_TB_OFF + r * CHUNK + col] = val;
            }
        }
        const float g_last = sm_G[len - 1];
        rec[REC_GATES_OFF + col] = (col < len) ? expf(sm_G[col]) : 0.0f;
        rec[REC_GATES_OFF + CHUNK + col] = (col < len) ? expf(g_last - sm_G[col]) : 0.0f;
        if (col == 0) {
            rec[REC_GATES_OFF + 2 * CHUNK] = expf(g_last);
        }
        if constexpr (MODE == 2) {
            rec[REC_INVQ_OFF + col] = sm_invq[col];
            rec[REC_INVK_OFF + col] = sm_invk[col];
        }
    }
}

template <int MODE>
__global__ __launch_bounds__(128) void gdn_wy_scan_16_128_kernel(
    const float *__restrict__ q_or_qkv,
    const float *__restrict__ k,
    const float *__restrict__ v,
    const float *__restrict__ scratch,
    float *__restrict__ state,
    float *__restrict__ output,
    int seq_len,
    int num_chunks,
    int hk,
    int hv,
    float qscale) {
    const int v_block = static_cast<int>(blockIdx.x) * V_BLK;
    const int bh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int sg = tid >> 5;       // 0..3 (4 logical 32-lane subwarps)
    const int lane = tid & 31;     // 0..31
    const int v_lane = lane & 7;   // 0..7
    const int k_lane = lane >> 3;  // 0..3
    const int v_local = sg * 8 + v_lane;
    const int v_col = v_block + v_local;

    const int b_idx = (MODE == 0) ? bh : (bh / hv);
    const int h = (MODE == 0) ? 0 : (bh % hv);
    const int kh = (MODE == 2) ? (h % hk) : h;

    const size_t tok_q = (MODE == 0)
                             ? static_cast<size_t>(DIM)
                             : ((MODE == 1) ? static_cast<size_t>(hv) * DIM
                                            : static_cast<size_t>(2 * hk + hv) * DIM);
    const size_t tok_v = (MODE == 0)
                             ? static_cast<size_t>(DIM)
                             : ((MODE == 1) ? static_cast<size_t>(hv) * DIM
                                            : static_cast<size_t>(2 * hk + hv) * DIM);
    const size_t tok_out = (MODE == 0) ? static_cast<size_t>(DIM) : static_cast<size_t>(hv) * DIM;
    const size_t b_seq = static_cast<size_t>(b_idx) * static_cast<size_t>(seq_len);

    const float *q_bh = q_or_qkv + b_seq * tok_q + static_cast<size_t>(kh) * DIM;
    const float *k_bh =
        (MODE == 2)
            ? (q_or_qkv + b_seq * tok_q + static_cast<size_t>(hk + kh) * DIM)
            : (k + b_seq * tok_q + static_cast<size_t>(h) * DIM);
    const float *v_bh =
        (MODE == 2)
            ? (q_or_qkv + b_seq * tok_v + static_cast<size_t>(2 * hk + h) * DIM)
            : (v + b_seq * tok_v + static_cast<size_t>(h) * DIM);
    float *out_bh = output + b_seq * tok_out + static_cast<size_t>(h) * DIM;
    float *state_bh = state + static_cast<size_t>(bh) * DIM * DIM;
    const float *rec_bh = scratch + static_cast<size_t>(bh) * num_chunks * REC_FLOATS;

    // Load resident state S[128, v_col] into 8 float4 registers (32 VGPRs/lane).
    // Interleaved layout: s[r] holds K-rows [r*16 + k_lane*4 .. +3] for bank-conflict-free float4 LDS loads.
    float4 s[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int k0 = r * 16 + k_lane * 4;
        s[r].x = state_bh[static_cast<size_t>(k0 + 0) * DIM + v_col];
        s[r].y = state_bh[static_cast<size_t>(k0 + 1) * DIM + v_col];
        s[r].z = state_bh[static_cast<size_t>(k0 + 2) * DIM + v_col];
        s[r].w = state_bh[static_cast<size_t>(k0 + 3) * DIM + v_col];
    }

    alignas(16) __shared__ float sm_q[CHUNK][QK_STRIDE];
    alignas(16) __shared__ float sm_k[CHUNK][QK_STRIDE];
    alignas(16) __shared__ float sm_v[CHUNK][V_STRIDE];
    alignas(16) __shared__ float sm_u[CHUNK][V_STRIDE];
    __shared__ float sm_tb[CHUNK][CHUNK + 1];
    __shared__ float sm_d[CHUNK][CHUNK + 1];
    __shared__ float sm_gates[36];

    for (int ch = 0; ch < num_chunks; ++ch) {
        const int chunk_start = ch * CHUNK;
        const int rem = seq_len - chunk_start;
        const int len = rem < CHUNK ? rem : CHUNK;
        const float *q_ch = q_bh + static_cast<size_t>(chunk_start) * tok_q;
        const float *k_ch = k_bh + static_cast<size_t>(chunk_start) * tok_q;
        const float *v_ch = v_bh + static_cast<size_t>(chunk_start) * tok_v;
        float *out_ch = out_bh + static_cast<size_t>(chunk_start) * tok_out;
        const float *rec = rec_bh + static_cast<size_t>(ch) * REC_FLOATS;

        // Stage Q and K (512 float4s across 128 threads = 4 loads/thread).
        for (int idx = tid; idx < CHUNK * (DIM / 4); idx += 128) {
            const int t = idx >> 5;
            const int c4 = (idx & 31) * 4;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < len) {
                qv = *reinterpret_cast<const float4 *>(q_ch + static_cast<size_t>(t) * tok_q + c4);
                kv = *reinterpret_cast<const float4 *>(k_ch + static_cast<size_t>(t) * tok_q + c4);
                if constexpr (MODE == 1) {
                    qv = scale4(qv, qscale);
                } else if constexpr (MODE == 2) {
                    const float iq = rec[REC_INVQ_OFF + t];
                    const float ik = rec[REC_INVK_OFF + t];
                    qv = scale4(qv, iq);
                    kv = scale4(kv, ik);
                }
            }
            *reinterpret_cast<float4 *>(&sm_q[t][c4]) = qv;
            *reinterpret_cast<float4 *>(&sm_k[t][c4]) = kv;
        }
        // Stage V[16, 32] (128 float4s across 128 threads = 1 load/thread).
        {
            const int tv = tid >> 3;
            const int vc4 = (tid & 7) * 4;
            const float4 vv =
                (tv < len)
                    ? *reinterpret_cast<const float4 *>(
                          v_ch + static_cast<size_t>(tv) * tok_v + v_block + vc4)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4 *>(&sm_v[tv][vc4]) = vv;
        }
        // Stage Tb[16,16], D[16,16], and gates[33].
        for (int idx = tid; idx < CHUNK * CHUNK; idx += 128) {
            const int r = idx >> 4;
            const int c = idx & 15;
            sm_tb[r][c] = rec[REC_TB_OFF + idx];
            sm_d[r][c] = rec[REC_D_OFF + idx];
        }
        if (tid < 33) {
            sm_gates[tid] = rec[REC_GATES_OFF + tid];
        }
        __syncthreads();

        // 1) X = K @ S and Z = V - gamma * X stored in-place into sm_v.
        // Only float4 s[8] lives in registers (~52 VGPRs total, guaranteed 0 stack spills on
        // RDNA3/3.5, RDNA4, CDNA, and Blackwell).
#pragma unroll 1
        for (int t = 0; t < len; ++t) {
            float xt = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 kv =
                    *reinterpret_cast<const float4 *>(&sm_k[t][r * 16 + k_lane * 4]);
                xt = fmaf(
                    kv.x, s[r].x, fmaf(kv.y, s[r].y, fmaf(kv.z, s[r].z, fmaf(kv.w, s[r].w, xt))));
            }
            xt += __shfl_xor(xt, 8, 32);
            xt += __shfl_xor(xt, 16, 32);
            if (k_lane == 0) {
                sm_v[t][v_local] = sm_v[t][v_local] - xt * sm_gates[t];
            }
        }
        __syncthreads();

        // 2) U = Tb @ Z (lower-triangular): split 16 rows across 4 k_lanes (4 rows/lane).
        for (int t = k_lane; t < len; t += 4) {
            float ut = 0.0f;
            for (int m = 0; m <= t; ++m) {
                ut = fmaf(sm_tb[t][m], sm_v[m][v_local], ut);
            }
            sm_u[t][v_local] = ut;
        }
        __syncthreads();

        // 3) Y = Q @ S and O = gamma * Y + D @ U, streamed per token with zero Y/U register arrays.
#pragma unroll 1
        for (int t = 0; t < len; ++t) {
            float yt = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 qv =
                    *reinterpret_cast<const float4 *>(&sm_q[t][r * 16 + k_lane * 4]);
                yt = fmaf(
                    qv.x, s[r].x, fmaf(qv.y, s[r].y, fmaf(qv.z, s[r].z, fmaf(qv.w, s[r].w, yt))));
            }
            yt += __shfl_xor(yt, 8, 32);
            yt += __shfl_xor(yt, 16, 32);
            if (k_lane == 0) {
                float ot = yt * sm_gates[t];
                for (int m = 0; m <= t; ++m) {
                    ot = fmaf(sm_d[t][m], sm_u[m][v_local], ot);
                }
                out_ch[static_cast<size_t>(t) * tok_out + v_col] = ot;
            }
        }

        // 4) S <- factor * S + K^T @ (tail * U).
        const float factor = sm_gates[2 * CHUNK];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r] = scale4(s[r], factor);
        }
#pragma unroll 1
        for (int t = 0; t < len; ++t) {
            const float ut = sm_u[t][v_local] * sm_gates[CHUNK + t];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 kv =
                    *reinterpret_cast<const float4 *>(&sm_k[t][r * 16 + k_lane * 4]);
                s[r].x = fmaf(kv.x, ut, s[r].x);
                s[r].y = fmaf(kv.y, ut, s[r].y);
                s[r].z = fmaf(kv.z, ut, s[r].z);
                s[r].w = fmaf(kv.w, ut, s[r].w);
            }
        }

        if (ch + 1 < num_chunks) {
            __syncthreads();
        }
    }

    // Write final state back to global memory.
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int k0 = r * 16 + k_lane * 4;
        state_bh[static_cast<size_t>(k0 + 0) * DIM + v_col] = s[r].x;
        state_bh[static_cast<size_t>(k0 + 1) * DIM + v_col] = s[r].y;
        state_bh[static_cast<size_t>(k0 + 2) * DIM + v_col] = s[r].z;
        state_bh[static_cast<size_t>(k0 + 3) * DIM + v_col] = s[r].w;
    }
}

__device__ __forceinline__ float gate_act(float zv, int sigmoid_gate) {
    const float sig = 1.0f / (1.0f + expf(-zv));
    return sigmoid_gate ? sig : (zv * sig);
}

// Stage 3 (fused mixer only): in-place gated RMSNorm over D=128 (4 tokens per 128-thread WG).
__global__ __launch_bounds__(128) void gdn_gated_rms_norm_128_inplace_kernel(
    float *__restrict__ out,
    const float *__restrict__ z,
    const float *__restrict__ norm_w,
    int seq_len,
    int hv,
    float eps,
    int sigmoid_gate) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int t = static_cast<int>(blockIdx.x) * 4 + sg;
    const int bh = static_cast<int>(blockIdx.y);
    if (t >= seq_len) {
        return;
    }

    const int b_idx = bh / hv;
    const int h = bh % hv;
    const size_t row = static_cast<size_t>(b_idx) * static_cast<size_t>(seq_len) + t;
    const size_t off = (row * static_cast<size_t>(hv) + h) * DIM + lane * 4;

    const float4 y4 = *reinterpret_cast<const float4 *>(out + off);
    const float4 z4 = *reinterpret_cast<const float4 *>(z + off);
    const float4 w4 = *reinterpret_cast<const float4 *>(norm_w + lane * 4);

    const float ss = subwarp32_sum(dot4(y4, y4));
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(DIM)) + eps);

    const float4 res = make_float4(
        y4.x * inv_rms * w4.x * gate_act(z4.x, sigmoid_gate),
        y4.y * inv_rms * w4.y * gate_act(z4.y, sigmoid_gate),
        y4.z * inv_rms * w4.z * gate_act(z4.z, sigmoid_gate),
        y4.w * inv_rms * w4.w * gate_act(z4.w, sigmoid_gate));
    *reinterpret_cast<float4 *>(out + off) = res;
}

} // namespace gdn_wy

extern "C" int chunked_wy_gdn_recurrence_rocm(
    const float *q,
    const float *k,
    const float *v,
    const float *g,
    const float *beta,
    float *scratch,
    float *state,
    float *output,
    int bh,
    int seq_len,
    int64_t stream) {
    if (bh <= 0 || seq_len <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
    const int num_chunks = (seq_len + gdn_wy::CHUNK - 1) / gdn_wy::CHUNK;
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_prepare_16_128_kernel<0>),
        dim3(num_chunks, bh, 1),
        dim3(256, 1, 1),
        0,
        hip_stream,
        q, k, g, beta, nullptr, nullptr, scratch, seq_len, num_chunks, 1, 1, 1.0f);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int>(err);
    }
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_scan_16_128_kernel<0>),
        dim3(4, bh, 1),
        dim3(128, 1, 1),
        0,
        hip_stream,
        q, k, v, scratch, state, output, seq_len, num_chunks, 1, 1, 1.0f);
    return static_cast<int>(hipGetLastError());
}

extern "C" int chunked_wy_gdn_recurrence_native_rocm(
    const float *q,
    const float *k,
    const float *v,
    const float *g,
    const float *beta,
    float *scratch,
    float *state,
    float *output,
    int batch,
    int num_heads,
    int seq_len,
    float qscale,
    int64_t stream) {
    if (batch <= 0 || num_heads <= 0 || seq_len <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
    const int bh = batch * num_heads;
    const int num_chunks = (seq_len + gdn_wy::CHUNK - 1) / gdn_wy::CHUNK;
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_prepare_16_128_kernel<1>),
        dim3(num_chunks, bh, 1),
        dim3(256, 1, 1),
        0,
        hip_stream,
        q, k, g, beta, nullptr, nullptr, scratch, seq_len, num_chunks, num_heads, num_heads,
        qscale);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int>(err);
    }
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_scan_16_128_kernel<1>),
        dim3(4, bh, 1),
        dim3(128, 1, 1),
        0,
        hip_stream,
        q, k, v, scratch, state, output, seq_len, num_chunks, num_heads, num_heads, qscale);
    return static_cast<int>(hipGetLastError());
}

extern "C" int chunked_wy_gdn_mixer_prefill_rocm(
    const float *qkv,
    const float *a,
    const float *bgate,
    const float *z,
    const float *a_coef,
    const float *dt_bias,
    const float *norm_w,
    float *scratch,
    float *state,
    float *output,
    int batch,
    int seq_len,
    int hk,
    int hv,
    float eps,
    int sigmoid_gate,
    int64_t stream) {
    if (batch <= 0 || seq_len <= 0 || hk <= 0 || hv <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
    const int bh = batch * hv;
    const int num_chunks = (seq_len + gdn_wy::CHUNK - 1) / gdn_wy::CHUNK;
    const float qscale = 0.08838834764831845f; // 1 / sqrt(128)
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_prepare_16_128_kernel<2>),
        dim3(num_chunks, bh, 1),
        dim3(256, 1, 1),
        0,
        hip_stream,
        qkv, nullptr, a, bgate, a_coef, dt_bias, scratch, seq_len, num_chunks, hk, hv, qscale);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int>(err);
    }
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_scan_16_128_kernel<2>),
        dim3(4, bh, 1),
        dim3(128, 1, 1),
        0,
        hip_stream,
        qkv, nullptr, nullptr, scratch, state, output, seq_len, num_chunks, hk, hv, qscale);
    err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int>(err);
    }
    hipLaunchKernelGGL(
        gdn_wy::gdn_gated_rms_norm_128_inplace_kernel,
        dim3((seq_len + 3) / 4, bh, 1),
        dim3(128, 1, 1),
        0,
        hip_stream,
        output, z, norm_w, seq_len, hv, eps, sigmoid_gate);
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// In-place pool-indexed GDN decode kernels for ROCm (B >= 1, zero gather/scatter)
// Mirrors cuda/gdn.cu Kernels 4, 5, 6 with Wave32/Wave64-portable subwarp32.
// ============================================================================

namespace gdn_indexed {

template <typename T> __device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f32<__hip_bfloat16>(__hip_bfloat16 v) {
    return __bfloat162float(v);
}
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }

template <typename T> __device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half(v); }
template <> __device__ __forceinline__ __hip_bfloat16 from_f32<__hip_bfloat16>(float v) {
    return __float2bfloat16(v);
}
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }

__device__ __forceinline__ float subwarp32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

template <typename T>
__global__ void causal_conv1d_update_indexed_rocm_kernel(
    const T *__restrict__ x,
    const T *__restrict__ weight,
    T *__restrict__ conv_state_pool,
    const uint32_t *__restrict__ slot_ids,
    T *__restrict__ output,
    int batch_size,
    int pool_cap,
    int conv_dim,
    int kernel_size) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (ch >= conv_dim || b >= batch_size) {
        return;
    }
    const uint32_t slot = slot_ids[b];
    if (slot >= static_cast<uint32_t>(pool_cap)) {
        return;
    }
    T *cs = conv_state_pool + (static_cast<size_t>(slot) * conv_dim + ch) * kernel_size;
    const T *w = weight + static_cast<size_t>(ch) * kernel_size;
    for (int i = 0; i < kernel_size - 1; ++i) {
        cs[i] = cs[i + 1];
    }
    cs[kernel_size - 1] = x[static_cast<size_t>(b) * conv_dim + ch];

    float acc = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        acc += to_f32(cs[i]) * to_f32(w[i]);
    }
    const float sig = 1.0f / (1.0f + expf(-acc));
    output[static_cast<size_t>(b) * conv_dim + ch] = from_f32<T>(acc * sig);
}

template <typename OutT>
__global__ void gdn_decode_mixer_128_indexed_rocm_kernel(
    const float *__restrict__ mixed_qkv,
    const float *__restrict__ a_in,
    const float *__restrict__ b_in,
    const float *__restrict__ z_in,
    const float *__restrict__ neg_exp_a,
    const float *__restrict__ dt_bias,
    const float *__restrict__ norm_w,
    float *__restrict__ state_pool,
    const uint32_t *__restrict__ slot_ids,
    OutT *__restrict__ out,
    int pool_cap,
    int num_k_heads,
    int num_v_heads,
    float eps,
    int use_sigmoid) {
    const int gvh = blockIdx.x;
    const int b_idx = gvh / num_v_heads;
    const int vh = gvh % num_v_heads;
    const int tid = threadIdx.x; // 0..127
    const int subwarp = tid >> 5;
    const int lane = tid & 31;

    const uint32_t slot = slot_ids[b_idx];
    if (slot >= static_cast<uint32_t>(pool_cap)) {
        return;
    }
    const int kh = vh % num_k_heads;
    const int key_dim = num_k_heads * 128;
    const int val_dim = num_v_heads * 128;
    const size_t qkv_base = static_cast<size_t>(b_idx) * static_cast<size_t>(2 * key_dim + val_dim);

    const float q_raw = mixed_qkv[qkv_base + static_cast<size_t>(kh) * 128 + tid];
    const float k_raw = mixed_qkv[qkv_base + static_cast<size_t>(key_dim) + static_cast<size_t>(kh) * 128 + tid];
    const float v_val = mixed_qkv[qkv_base + static_cast<size_t>(2 * key_dim) + static_cast<size_t>(vh) * 128 + tid];
    const float zv = z_in[static_cast<size_t>(gvh) * 128 + tid];

    __shared__ float q_buf[128];
    __shared__ float k_buf[128];
    __shared__ float sg_q[4];
    __shared__ float sg_k[4];

    const float q_w = subwarp32_sum(q_raw * q_raw);
    const float k_w = subwarp32_sum(k_raw * k_raw);
    if (lane == 0) {
        sg_q[subwarp] = q_w;
        sg_k[subwarp] = k_w;
    }
    __syncthreads();

    const float q_tot = sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3];
    const float k_tot = sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3];
    const float q_scale = rsqrtf(q_tot + 1e-6f) * 0.08838834764831845f;
    const float k_scale = rsqrtf(k_tot + 1e-6f);
    q_buf[tid] = q_raw * q_scale;
    k_buf[tid] = k_raw * k_scale;
    __syncthreads();

    const float a_val = a_in[gvh] + dt_bias[vh];
    const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
    const float decay = expf(neg_exp_a[vh] * sp);
    const float beta = 1.0f / (1.0f + expf(-b_in[gvh]));

    const size_t state_head = static_cast<size_t>(slot) * static_cast<size_t>(num_v_heads) + static_cast<size_t>(vh);
    float *st_ptr = state_pool + state_head * 16384ull + tid;

    float s[128];
    float kv_mem = 0.0f;
#pragma unroll 8
    for (int j = 0; j < 128; ++j) {
        const float sj = st_ptr[static_cast<size_t>(j) * 128] * decay;
        s[j] = sj;
        kv_mem = fmaf(sj, k_buf[j], kv_mem);
    }
    const float delta = (v_val - kv_mem) * beta;

    float y_val = 0.0f;
#pragma unroll 8
    for (int j = 0; j < 128; ++j) {
        const float sj = fmaf(k_buf[j], delta, s[j]);
        st_ptr[static_cast<size_t>(j) * 128] = sj;
        y_val = fmaf(sj, q_buf[j], y_val);
    }

    const float y_w = subwarp32_sum(y_val * y_val);
    if (lane == 0) {
        sg_q[subwarp] = y_w;
    }
    __syncthreads();

    const float y_tot = sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3];
    const float inv_rms = rsqrtf(y_tot * (1.0f / 128.0f) + eps);
    const float z_sig = 1.0f / (1.0f + expf(-zv));
    const float gate = use_sigmoid ? z_sig : (zv * z_sig);
    const float out_f32 = y_val * inv_rms * norm_w[tid] * gate;
    out[static_cast<size_t>(gvh) * 128 + tid] = from_f32<OutT>(out_f32);
}

template <typename T>
__global__ void scatter_rows_indexed_rocm_kernel(
    const T *__restrict__ src,
    T *__restrict__ dst_pool,
    const uint32_t *__restrict__ slot_ids,
    int batch_size,
    int pool_cap,
    size_t row_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (idx >= row_elems || b >= batch_size) {
        return;
    }
    const uint32_t slot = slot_ids[b];
    if (slot >= static_cast<uint32_t>(pool_cap)) {
        return;
    }
    dst_pool[static_cast<size_t>(slot) * row_elems + idx] =
        src[static_cast<size_t>(b) * row_elems + idx];
}

} // namespace gdn_indexed

extern "C" int causal_conv1d_update_indexed_rocm(
    const void *x,
    const void *weight,
    void *conv_state_pool,
    const uint32_t *slot_ids,
    void *output,
    int batch_size,
    int pool_cap,
    int conv_dim,
    int kernel_size,
    int dtype,
    int64_t stream) {
    if (batch_size <= 0 || conv_dim <= 0 || kernel_size <= 0) {
        return static_cast<int>(hipSuccess);
    }
    const hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const dim3 block(256u, 1u, 1u);
    const dim3 grid(static_cast<unsigned>((conv_dim + 255) / 256), static_cast<unsigned>(batch_size), 1u);
    if (dtype == 0) {
        hipLaunchKernelGGL(
            gdn_indexed::causal_conv1d_update_indexed_rocm_kernel<__half>,
            grid, block, 0, st,
            static_cast<const __half *>(x), static_cast<const __half *>(weight),
            static_cast<__half *>(conv_state_pool), slot_ids, static_cast<__half *>(output),
            batch_size, pool_cap, conv_dim, kernel_size);
    } else if (dtype == 1) {
        hipLaunchKernelGGL(
            gdn_indexed::causal_conv1d_update_indexed_rocm_kernel<__hip_bfloat16>,
            grid, block, 0, st,
            static_cast<const __hip_bfloat16 *>(x), static_cast<const __hip_bfloat16 *>(weight),
            static_cast<__hip_bfloat16 *>(conv_state_pool), slot_ids,
            static_cast<__hip_bfloat16 *>(output), batch_size, pool_cap, conv_dim, kernel_size);
    } else {
        hipLaunchKernelGGL(
            gdn_indexed::causal_conv1d_update_indexed_rocm_kernel<float>,
            grid, block, 0, st,
            static_cast<const float *>(x), static_cast<const float *>(weight),
            static_cast<float *>(conv_state_pool), slot_ids, static_cast<float *>(output),
            batch_size, pool_cap, conv_dim, kernel_size);
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int gdn_decode_mixer_128_indexed_rocm(
    const float *mixed_qkv,
    const float *a_in,
    const float *b_in,
    const float *z_in,
    const float *neg_exp_a,
    const float *dt_bias,
    const float *norm_w,
    float *state_pool,
    const uint32_t *slot_ids,
    void *out,
    int batch_size,
    int pool_cap,
    int num_k_heads,
    int num_v_heads,
    float eps,
    int use_sigmoid,
    int out_dtype,
    int64_t stream) {
    if (batch_size <= 0 || num_k_heads <= 0 || num_v_heads <= 0) {
        return static_cast<int>(hipSuccess);
    }
    const hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(batch_size * num_v_heads), 1u, 1u);
    const dim3 block(128u, 1u, 1u);
    if (out_dtype == 0) {
        hipLaunchKernelGGL(
            gdn_indexed::gdn_decode_mixer_128_indexed_rocm_kernel<__half>,
            grid, block, 0, st,
            mixed_qkv, a_in, b_in, z_in, neg_exp_a, dt_bias, norm_w, state_pool, slot_ids,
            static_cast<__half *>(out), pool_cap, num_k_heads, num_v_heads, eps, use_sigmoid);
    } else if (out_dtype == 1) {
        hipLaunchKernelGGL(
            gdn_indexed::gdn_decode_mixer_128_indexed_rocm_kernel<__hip_bfloat16>,
            grid, block, 0, st,
            mixed_qkv, a_in, b_in, z_in, neg_exp_a, dt_bias, norm_w, state_pool, slot_ids,
            static_cast<__hip_bfloat16 *>(out), pool_cap, num_k_heads, num_v_heads, eps,
            use_sigmoid);
    } else {
        hipLaunchKernelGGL(
            gdn_indexed::gdn_decode_mixer_128_indexed_rocm_kernel<float>,
            grid, block, 0, st,
            mixed_qkv, a_in, b_in, z_in, neg_exp_a, dt_bias, norm_w, state_pool, slot_ids,
            static_cast<float *>(out), pool_cap, num_k_heads, num_v_heads, eps, use_sigmoid);
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int scatter_rows_indexed_rocm(
    const void *src,
    void *dst_pool,
    const uint32_t *slot_ids,
    int batch_size,
    int pool_cap,
    size_t row_elems,
    int elem_bytes,
    int64_t stream) {
    if (batch_size <= 0 || row_elems == 0) {
        return static_cast<int>(hipSuccess);
    }
    const hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const dim3 block(256u, 1u, 1u);
    if (elem_bytes == 2) {
        const dim3 grid(static_cast<unsigned>((row_elems + 255) / 256), static_cast<unsigned>(batch_size), 1u);
        hipLaunchKernelGGL(
            gdn_indexed::scatter_rows_indexed_rocm_kernel<uint16_t>,
            grid, block, 0, st,
            static_cast<const uint16_t *>(src), static_cast<uint16_t *>(dst_pool),
            slot_ids, batch_size, pool_cap, row_elems);
    } else if (elem_bytes == 4) {
        const dim3 grid(static_cast<unsigned>((row_elems + 255) / 256), static_cast<unsigned>(batch_size), 1u);
        hipLaunchKernelGGL(
            gdn_indexed::scatter_rows_indexed_rocm_kernel<uint32_t>,
            grid, block, 0, st,
            static_cast<const uint32_t *>(src), static_cast<uint32_t *>(dst_pool),
            slot_ids, batch_size, pool_cap, row_elems);
    } else {
        const size_t total_bytes = row_elems * static_cast<size_t>(elem_bytes);
        const dim3 grid(static_cast<unsigned>((total_bytes + 255) / 256), static_cast<unsigned>(batch_size), 1u);
        hipLaunchKernelGGL(
            gdn_indexed::scatter_rows_indexed_rocm_kernel<uint8_t>,
            grid, block, 0, st,
            static_cast<const uint8_t *>(src), static_cast<uint8_t *>(dst_pool),
            slot_ids, batch_size, pool_cap, total_bytes);
    }
    return static_cast<int>(hipGetLastError());
}
