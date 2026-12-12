#include "markov-round.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int MARKOV_MAX_CAND = 2048;
constexpr int MARKOV_HIST_BINS = 256;

struct MarkovCandHeader {
    int   count;
    float vals[MARKOV_MAX_CAND];
    int   ids[MARKOV_MAX_CAND];
};

struct MarkovGpuState {
    int               device        = 0;
    int               count         = 0;
    int               rank          = 0;
    int               max_pos       = 0;
    int               ctrl_idx      = 0;
    cudaStream_t      stream        = nullptr;
    half *            d_w1          = nullptr;
    MarkovDraw *      d_draws       = nullptr;
    half *            d_w2          = nullptr;
    float *           d_logits_all  = nullptr; // [max_pos, count]
    float *           d_out         = nullptr; // [count]
    float *           d_change      = nullptr; // [rank]
    int *             d_max_bits[2] = { nullptr, nullptr }; // double-buffered global max
    int *             d_hist[2]     = { nullptr, nullptr }; // double-buffered [MARKOV_HIST_BINS]
    MarkovCandHeader *d_cand[2]     = { nullptr, nullptr }; // double-buffered candidate output
    float *           h_logits_all  = nullptr; // pinned write-combined [max_pos, count]
    float *           h_out         = nullptr; // pinned [count]
    float *           h_change      = nullptr; // pinned write-combined [rank]
    MarkovCandHeader *h_cand        = nullptr; // pinned candidate output
};

static MarkovGpuState g_mg;

__device__ __forceinline__ int float_to_ordered_int(float f) {
    int i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_int_to_float(int i) {
    return __int_as_float((i >= 0) ? i : (i ^ 0x7fffffff));
}

template <int rows_per_block>
__global__ void markov_correct_f16_max_kernel(
        const half *  __restrict__ w2,
        const float * __restrict__ logits_in,
        const float * __restrict__ change,
        float *       __restrict__ logits_out,
        int *         __restrict__ d_max_bits,
        int *         __restrict__ d_next_max_bits,
        int *         __restrict__ d_next_hist,
        int *         __restrict__ d_next_cand_count,
        const int count,
        const int rank8) {
    if (blockIdx.x == 0 && d_next_max_bits) {
        const int tid = threadIdx.y * 32 + threadIdx.x;
        if (tid == 0) {
            *d_next_max_bits   = float_to_ordered_int(-FLT_MAX);
            *d_next_cand_count = 0;
        }
        for (int i = tid; i < MARKOV_HIST_BINS; i += rows_per_block * 32) {
            d_next_hist[i] = 0;
        }
    }
    const int  row   = blockIdx.x * rows_per_block + threadIdx.y;
    const int  lane  = threadIdx.x;
    const bool valid = (row < count);

    float sum = 0.0f;
    if (valid && change) {
        const uint4 *  __restrict__ w2_row8 = reinterpret_cast<const uint4 *>(w2 + (size_t) row * (rank8 << 3));
        const float4 * __restrict__ ch4     = reinterpret_cast<const float4 *>(change);

        for (int col8 = lane; col8 < rank8; col8 += 32) {
            const uint4  vw = w2_row8[col8];
            const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&vw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&vw.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&vw.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const half2 *>(&vw.w));
            const float4 c0 = ch4[2 * col8];
            const float4 c1 = ch4[2 * col8 + 1];
            sum = fmaf(f0.x, c0.x, sum);
            sum = fmaf(f0.y, c0.y, sum);
            sum = fmaf(f1.x, c0.z, sum);
            sum = fmaf(f1.y, c0.w, sum);
            sum = fmaf(f2.x, c1.x, sum);
            sum = fmaf(f2.y, c1.y, sum);
            sum = fmaf(f3.x, c1.z, sum);
            sum = fmaf(f3.y, c1.w, sum);
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffff, sum, offset);
        }
    }

    __shared__ float s_bmax[rows_per_block];
    if (valid && lane == 0) {
        const float v = logits_in[row] + sum;
        logits_out[row] = v;
        s_bmax[threadIdx.y] = v;
    }
    if (d_max_bits) {
        __syncthreads();
        if (threadIdx.y == 0 && lane == 0) {
            float bmax = s_bmax[0];
            #pragma unroll
            for (int r = 1; r < rows_per_block; ++r) {
                if (blockIdx.x * rows_per_block + r < count) {
                    bmax = fmaxf(bmax, s_bmax[r]);
                }
            }
            const int bits = float_to_ordered_int(bmax);
            atomicMax(d_max_bits, bits);
        }
    }
}

__global__ void markov_hist_kernel(
        const float * __restrict__ logits_out,
        const int *   __restrict__ d_max_bits,
        int *         __restrict__ d_hist,
        const int count) {
    __shared__ int s_hist[MARKOV_HIST_BINS];
    for (int i = threadIdx.x; i < MARKOV_HIST_BINS; i += blockDim.x) {
        s_hist[i] = 0;
    }
    __syncthreads();

    const float gmax = ordered_int_to_float(*d_max_bits);
    const int idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = idx0; i < count; i += stride) {
        const float diff = gmax - logits_out[i];
        int bin;
        if (diff < 16.0f) {
            bin = (int) (diff * 10.0f);
            if (bin < 0) bin = 0;
            if (bin > 159) bin = 159;
        } else if (diff < 64.0f) {
            bin = 160 + (int) ((diff - 16.0f) * 2.0f);
        } else {
            // Masked logits may be -infinity. Never convert an infinite gap to int.
            bin = MARKOV_HIST_BINS - 1;
        }
        atomicAdd(&s_hist[bin], 1);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < MARKOV_HIST_BINS; i += blockDim.x) {
        if (s_hist[i] > 0) {
            atomicAdd(&d_hist[i], s_hist[i]);
        }
    }
}

__global__ void markov_collect_kernel(
        const float *     __restrict__ logits_out,
        const int *       __restrict__ d_max_bits,
        const int *       __restrict__ d_hist,
        MarkovCandHeader *__restrict__ d_cand,
        const int count,
        const int k_fetch) {
    __shared__ float s_thresh;
    __shared__ int   s_abort;
    if (threadIdx.x == 0) {
        const float gmax = ordered_int_to_float(*d_max_bits);
        int acc = 0;
        int b_star = MARKOV_HIST_BINS - 1;
        for (int b = 0; b < MARKOV_HIST_BINS; ++b) {
            acc += d_hist[b];
            if (acc >= k_fetch) {
                b_star = b;
                break;
            }
        }
        if (acc > MARKOV_MAX_CAND || b_star == MARKOV_HIST_BINS - 1) {
            s_abort = 1;
            if (blockIdx.x == 0) {
                d_cand->count = (acc > MARKOV_MAX_CAND) ? acc : (MARKOV_MAX_CAND + 1);
            }
        } else {
            s_abort = 0;
            const float upper = (b_star < 160)
                ? (float) (b_star + 1) * 0.1f
                : 16.0f + (float) (b_star - 159) * 0.5f;
            s_thresh = gmax - upper - 1e-5f;
        }
    }
    __syncthreads();
    if (s_abort) {
        return;
    }

    const float thresh = s_thresh;
    const int idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = idx0; i < count; i += stride) {
        const float v = logits_out[i];
        if (v >= thresh) {
            const int slot = atomicAdd(&d_cand->count, 1);
            if (slot < MARKOV_MAX_CAND) {
                d_cand->vals[slot] = v;
                d_cand->ids[slot]  = i;
            }
        }
    }
}

__global__ void markov_reset_ctrl_kernel(int * d_max_bits, int * d_hist, int * d_cand_count) {
    if (threadIdx.x == 0) {
        *d_max_bits   = float_to_ordered_int(-FLT_MAX);
        *d_cand_count = 0;
    }
    for (int i = threadIdx.x; i < MARKOV_HIST_BINS; i += blockDim.x) {
        d_hist[i] = 0;
    }
}

static void markov_gpu_free() {
    if (g_mg.d_w1)         cudaFree(g_mg.d_w1);
    if (g_mg.d_draws)      cudaFree(g_mg.d_draws);
    if (g_mg.d_w2)         cudaFree(g_mg.d_w2);
    if (g_mg.d_logits_all) cudaFree(g_mg.d_logits_all);
    if (g_mg.d_out)        cudaFree(g_mg.d_out);
    if (g_mg.d_change)     cudaFree(g_mg.d_change);
    for (int i = 0; i < 2; ++i) {
        if (g_mg.d_max_bits[i]) cudaFree(g_mg.d_max_bits[i]);
        if (g_mg.d_hist[i])     cudaFree(g_mg.d_hist[i]);
        if (g_mg.d_cand[i])     cudaFree(g_mg.d_cand[i]);
    }
    if (g_mg.h_logits_all) cudaFreeHost(g_mg.h_logits_all);
    if (g_mg.h_out)        cudaFreeHost(g_mg.h_out);
    if (g_mg.h_change)     cudaFreeHost(g_mg.h_change);
    if (g_mg.h_cand)       cudaFreeHost(g_mg.h_cand);
    if (g_mg.stream)       cudaStreamDestroy(g_mg.stream);
    g_mg = {};
}

static bool check_cuda(cudaError_t err, const char * what) {
    if (err == cudaSuccess) {
        return true;
    }
    fprintf(stderr, "[LM] markov GPU error (%s): %s\n", what, cudaGetErrorString(err));
    return false;
}

} // namespace

extern "C" int markov_gpu_init(int device_id, const uint16_t * h_w2_fp16, int count, int rank, int max_pos,
                               int * out_device) {
    if (!h_w2_fp16 || rank <= 0 || (rank & 7) != 0 || count <= 0 || max_pos <= 0) {
        return 0;
    }
    if (device_id < 0) {
        if (cudaGetDevice(&device_id) != cudaSuccess) {
            device_id = 0;
        }
    }
    if (!check_cuda(cudaSetDevice(device_id), "init cudaSetDevice")) {
        return 0;
    }
    markov_gpu_free();
    g_mg.device  = device_id;
    g_mg.count   = count;
    g_mg.rank    = rank;
    g_mg.max_pos = max_pos;

    if (!check_cuda(cudaStreamCreateWithFlags(&g_mg.stream, cudaStreamNonBlocking), "init cudaStreamCreateWithFlags")) {
        markov_gpu_free();
        return 0;
    }
    const size_t w2_bytes  = (size_t) count * rank * sizeof(half);
    const size_t row_bytes = (size_t) count * sizeof(float);
    const size_t all_bytes = (size_t) max_pos * row_bytes;
    const size_t ch_bytes  = (size_t) rank * sizeof(float);

    if (!check_cuda(cudaMalloc(&g_mg.d_w2, w2_bytes), "init cudaMalloc d_w2") ||
        !check_cuda(cudaMalloc(&g_mg.d_logits_all, all_bytes), "init cudaMalloc d_logits_all") ||
        !check_cuda(cudaMalloc(&g_mg.d_out, row_bytes), "init cudaMalloc d_out") ||
        !check_cuda(cudaMalloc(&g_mg.d_change, ch_bytes), "init cudaMalloc d_change") ||
        !check_cuda(cudaMalloc(&g_mg.d_max_bits[0], sizeof(int)), "init cudaMalloc d_max_bits[0]") ||
        !check_cuda(cudaMalloc(&g_mg.d_max_bits[1], sizeof(int)), "init cudaMalloc d_max_bits[1]") ||
        !check_cuda(cudaMalloc(&g_mg.d_hist[0], MARKOV_HIST_BINS * sizeof(int)), "init cudaMalloc d_hist[0]") ||
        !check_cuda(cudaMalloc(&g_mg.d_hist[1], MARKOV_HIST_BINS * sizeof(int)), "init cudaMalloc d_hist[1]") ||
        !check_cuda(cudaMalloc(&g_mg.d_cand[0], sizeof(MarkovCandHeader)), "init cudaMalloc d_cand[0]") ||
        !check_cuda(cudaMalloc(&g_mg.d_cand[1], sizeof(MarkovCandHeader)), "init cudaMalloc d_cand[1]") ||
        !check_cuda(cudaHostAlloc(&g_mg.h_logits_all, all_bytes, cudaHostAllocWriteCombined), "init cudaHostAlloc h_logits_all") ||
        !check_cuda(cudaHostAlloc(&g_mg.h_out, row_bytes, cudaHostAllocDefault), "init cudaHostAlloc h_out") ||
        !check_cuda(cudaHostAlloc(&g_mg.h_change, ch_bytes, cudaHostAllocWriteCombined), "init cudaHostAlloc h_change") ||
        !check_cuda(cudaHostAlloc(&g_mg.h_cand, sizeof(MarkovCandHeader), cudaHostAllocDefault), "init cudaHostAlloc h_cand")) {
        markov_gpu_free();
        return 0;
    }
    g_mg.ctrl_idx = 0;
    markov_reset_ctrl_kernel<<<1, MARKOV_HIST_BINS, 0, g_mg.stream>>>(g_mg.d_max_bits[0], g_mg.d_hist[0], &g_mg.d_cand[0]->count);
    markov_reset_ctrl_kernel<<<1, MARKOV_HIST_BINS, 0, g_mg.stream>>>(g_mg.d_max_bits[1], g_mg.d_hist[1], &g_mg.d_cand[1]->count);
    if (!check_cuda(cudaGetLastError(), "init reset_ctrl launch") ||
        !check_cuda(cudaMemcpyAsync(g_mg.d_w2, h_w2_fp16, w2_bytes, cudaMemcpyHostToDevice, g_mg.stream), "init cudaMemcpyAsync d_w2") ||
        !check_cuda(cudaStreamSynchronize(g_mg.stream), "init cudaStreamSynchronize")) {
        markov_gpu_free();
        return 0;
    }
    if (out_device) {
        *out_device = g_mg.device;
    }
    return 1;
}

extern "C" int markov_gpu_upload_round(int start_pos, const float * const * logits_slices, int n_pos) {
    if (!g_mg.d_w2 || !logits_slices || start_pos < 0 || n_pos <= 0 || start_pos >= g_mg.max_pos) {
        return 0;
    }
    if (start_pos + n_pos > g_mg.max_pos) {
        n_pos = g_mg.max_pos - start_pos;
    }
    for (int p = 0; p < n_pos; ++p) {
        if (!logits_slices[p]) {
            return 0;
        }
    }
    const size_t row_bytes = (size_t) g_mg.count * sizeof(float);
    for (int p = 0; p < n_pos; ++p) {
        std::memcpy(g_mg.h_logits_all + (size_t) (start_pos + p) * g_mg.count, logits_slices[p], row_bytes);
    }
    if (!check_cuda(cudaSetDevice(g_mg.device), "upload cudaSetDevice") ||
        !check_cuda(cudaMemcpyAsync(g_mg.d_logits_all + (size_t) start_pos * g_mg.count,
                                    g_mg.h_logits_all + (size_t) start_pos * g_mg.count,
                                    (size_t) n_pos * row_bytes, cudaMemcpyHostToDevice, g_mg.stream),
                    "upload cudaMemcpyAsync")) {
        markov_gpu_free();
        return -2;
    }
    return 1;
}

extern "C" const float * markov_gpu_correct_pos(int pos, const float * change) {
    if (!g_mg.d_w2 || pos < 0 || pos >= g_mg.max_pos || !change) return nullptr;
    if (!check_cuda(cudaSetDevice(g_mg.device), "correct_pos cudaSetDevice")) {
        markov_gpu_free();
        return nullptr;
    }
    std::memcpy(g_mg.h_change, change, (size_t) g_mg.rank * sizeof(float));
    if (!check_cuda(cudaMemcpyAsync(g_mg.d_change, g_mg.h_change, (size_t) g_mg.rank * sizeof(float),
                                    cudaMemcpyHostToDevice, g_mg.stream),
                    "correct_pos cudaMemcpyAsync H2D")) {
        markov_gpu_free();
        return nullptr;
    }
    constexpr int rows_per_block = 4;
    const dim3 grid((unsigned) ((g_mg.count + rows_per_block - 1) / rows_per_block), 1, 1);
    const dim3 block(32, rows_per_block, 1);
    markov_correct_f16_max_kernel<rows_per_block><<<grid, block, 0, g_mg.stream>>>(
        g_mg.d_w2, g_mg.d_logits_all + (size_t) pos * g_mg.count, g_mg.d_change, g_mg.d_out,
        nullptr, nullptr, nullptr, nullptr, g_mg.count, g_mg.rank >> 3);
    if (!check_cuda(cudaGetLastError(), "correct_pos kernel launch") ||
        !check_cuda(cudaMemcpyAsync(g_mg.h_out, g_mg.d_out, (size_t) g_mg.count * sizeof(float),
                                    cudaMemcpyDeviceToHost, g_mg.stream),
                    "correct_pos cudaMemcpyAsync D2H") ||
        !check_cuda(cudaStreamSynchronize(g_mg.stream), "correct_pos cudaStreamSynchronize")) {
        markov_gpu_free();
        return nullptr;
    }
    return g_mg.h_out;
}

// A correction also clears the next position's histogram and counters. Both the
// host-driven fallback and the device loop must advance the same pair of buffers.
static MarkovCandHeader * collect_candidates(const float * row, const float * change, int k_fetch) {
    auto & m = g_mg;
    const int cur = m.ctrl_idx;
    const int nxt = cur ^ 1;
    m.ctrl_idx = nxt;
    markov_correct_f16_max_kernel<4><<<(m.count + 3) / 4, dim3(32, 4), 0, m.stream>>>(
        m.d_w2, row, change, m.d_out, m.d_max_bits[cur], m.d_max_bits[nxt],
        m.d_hist[nxt], &m.d_cand[nxt]->count, m.count, m.rank / 8);
    markov_hist_kernel<<<64, 256, 0, m.stream>>>(m.d_out, m.d_max_bits[cur], m.d_hist[cur], m.count);
    markov_collect_kernel<<<64, 256, 0, m.stream>>>(m.d_out, m.d_max_bits[cur], m.d_hist[cur],
                                                   m.d_cand[cur], m.count, k_fetch);
    return m.d_cand[cur];
}

// Returns number of sparse candidates in (*out_vals, *out_ids) if <= MARKOV_MAX_CAND (guaranteed >= k_fetch),
// -1 if fallback to full d_out (already copied into *out_full) is needed,
// 0 on non-fatal invalid arguments (CPU fallback), or -2 on fatal CUDA error (GPU state freed).
extern "C" int markov_gpu_correct_topk_pos(
        int pos, const float * device_logits, const float * change, int k_fetch,
        const float ** out_vals, const int ** out_ids, const float ** out_full) {
    if (out_vals) *out_vals = nullptr;
    if (out_ids)  *out_ids  = nullptr;
    if (out_full) *out_full = nullptr;
    if (!g_mg.d_w2 || pos < 0 || pos >= g_mg.max_pos || !change || k_fetch <= 0 ||
        !out_vals || !out_ids || !out_full) {
        return 0;
    }
    if (!check_cuda(cudaSetDevice(g_mg.device), "correct_topk cudaSetDevice")) {
        markov_gpu_free();
        return -2;
    }
    std::memcpy(g_mg.h_change, change, (size_t) g_mg.rank * sizeof(float));
    if (!check_cuda(cudaMemcpyAsync(g_mg.d_change, g_mg.h_change, (size_t) g_mg.rank * sizeof(float),
                                    cudaMemcpyHostToDevice, g_mg.stream),
                    "correct_topk cudaMemcpyAsync H2D")) {
        markov_gpu_free();
        return -2;
    }
    const float * row = device_logits ? device_logits : g_mg.d_logits_all + (size_t) pos * g_mg.count;
    const auto * candidates = collect_candidates(row, g_mg.d_change, k_fetch);
    if (!check_cuda(cudaGetLastError(), "correct_topk kernels") ||
        !check_cuda(cudaMemcpyAsync(g_mg.h_cand, candidates, sizeof(MarkovCandHeader),
                                    cudaMemcpyDeviceToHost, g_mg.stream),
                    "correct_topk cudaMemcpyAsync cand") ||
        !check_cuda(cudaStreamSynchronize(g_mg.stream), "correct_topk cudaStreamSynchronize cand")) {
        markov_gpu_free();
        return -2;
    }

    const int n_cand = g_mg.h_cand->count;
    if (n_cand >= k_fetch && n_cand <= MARKOV_MAX_CAND) {
        *out_vals = g_mg.h_cand->vals;
        *out_ids  = g_mg.h_cand->ids;
        return n_cand;
    }
    // Fallback: copy full d_out
    if (!check_cuda(cudaMemcpyAsync(g_mg.h_out, g_mg.d_out, (size_t) g_mg.count * sizeof(float),
                                    cudaMemcpyDeviceToHost, g_mg.stream),
                    "correct_topk cudaMemcpyAsync full") ||
        !check_cuda(cudaStreamSynchronize(g_mg.stream), "correct_topk cudaStreamSynchronize full")) {
        markov_gpu_free();
        return -2;
    }
    *out_full = g_mg.h_out;
    return -1;
}

// Each position consumes the preceding draw on the same stream. A zero-sized
// result signals a host retry of the entire round with the original random points.
__global__ void markov_delta(const MarkovRound params, int pos, const MarkovDraw * draws,
                             const half * w1, int count, float * delta) {
    const int a = pos ? draws[pos - 1].token - params.first : -1;
    const int b = pos ? params.greedy[pos - 1] - params.first : -1;
    const int i = threadIdx.x;
    delta[i] = a >= 0 && a < count && b >= 0 && b < count
        ? __half2float(w1[a * 256 + i]) - __half2float(w1[b * 256 + i]) : 0.0f;
}

__global__ void markov_draw_kernel(const MarkovRound params, int pos, const float * raw, int count,
                                   const MarkovCandHeader * candidates, MarkovDraw * draws) {
    constexpr int capacity = 512;
    const int t = threadIdx.x;
    const int n = candidates->count;
    MarkovDraw & result = draws[pos];
    if (n < params.top_k + params.window || n + params.stop_count > capacity ||
        (pos && (!draws[pos - 1].size || draws[pos - 1].token < params.first ||
                 draws[pos - 1].token >= params.first + count))) {
        if (!t) result.size = result.token = 0;
        return;
    }

    __shared__ float values[capacity];
    __shared__ int ids[capacity];
    __shared__ double weights[markov_top_k];
    __shared__ float sorted[markov_top_k + 1];
    __shared__ int sorted_ids[markov_top_k];
    const int total = n + params.stop_count;
    if (t < total) {
        const int id = t < n ? params.first + candidates->ids[t] : params.stops[t - n];
        float value = t < n ? candidates->vals[t] : raw[id];
        int freq = 0;
        const int end = params.history_size + pos;
        for (int i = max(0, end - params.window); i < end; ++i) {
            const int recent = i < params.history_size ? params.history[i] : draws[i - params.history_size].token;
            freq += recent == id;
        }
        if (freq) {
            const double factor = pow(params.penalty, (double) freq);
            value = (float) (value < 0 ? value * factor : value / factor);
        }
        values[t] = value;
        ids[t] = id;
    }
    // A NaN would give multiple candidates the same rank and leave holes in sorted[].
    if (__syncthreads_or(t < total && isnan(values[t]))) {
        if (!t) result.size = result.token = 0;
        return;
    }
    if (t < total) {
        // Sparse correction orders ties by increasing ID. Uncorrected rows use
        // the dense sampler's descending order. Retry a tied cutoff on host.
        const bool sparse = pos && draws[pos - 1].token != params.greedy[pos - 1];
        const float value = values[t];
        const int id = ids[t];
        int rank = 0;
        for (int i = 0; i < total; ++i) {
            const bool wins_tie = sparse ? ids[i] < id : ids[i] > id;
            rank += values[i] > value || (values[i] == value && wins_tie);
        }
        if (rank <= params.top_k) sorted[rank] = value;
        if (rank < params.top_k) sorted_ids[rank] = id;
    }
    __syncthreads();
    if (t < params.top_k) weights[t] = exp(((double) sorted[t] - sorted[0]) / params.temperature);
    __syncthreads();
    if (t != 0) return;
    result.size = result.token = 0;
    if ((total > params.top_k && sorted[params.top_k - 1] == sorted[params.top_k]) ||
        !isfinite(sorted[0])) return;
    double sum = 0.0;
    for (int i = 0; i < params.top_k; ++i) sum += weights[i];
    double kept = 0.0;
    int size = 0;
    while (size < params.top_k && kept < params.top_p * sum) kept += weights[size++];
    if (!size || !isfinite(kept)) return;
    double point = params.points[pos];
    int token = sorted_ids[size - 1];
    for (int i = 0; i < size; ++i) {
        result.ids[i] = sorted_ids[i];
        result.probabilities[i] = weights[i] / kept;
        if (point >= 0 && (point -= result.probabilities[i]) < 0) token = sorted_ids[i];
    }
    result.size = size;
    result.token = token;
}

extern "C" int markov_gpu_draw(const MarkovRound & round, int positions, const float * logits,
                               int stride, const uint16_t * w1, MarkovDraw * draws) {
    auto & m = g_mg;
    if (!m.d_w2 || m.rank != 256 || !logits || !w1 || !draws ||
        positions <= 0 || positions > markov_positions ||
        round.top_k <= 0 || round.top_k > markov_top_k ||
        round.window < 0 || round.window > markov_window ||
        round.history_size < 0 || round.history_size > round.window ||
        round.first < 0 || round.first > stride - m.count ||
        round.stop_count < 0 || round.stop_count > markov_stops) return 0;
    auto fail = []() {
        markov_gpu_free();
        return -1;
    };
    if (!check_cuda(cudaSetDevice(m.device), "draw cudaSetDevice")) return fail();
    if (!m.d_w1) {
        const size_t bytes = (size_t) m.count * m.rank * sizeof(half);
        if (!check_cuda(cudaMalloc(&m.d_w1, bytes), "draw w1") ||
            !check_cuda(cudaMalloc(&m.d_draws, markov_positions * sizeof(MarkovDraw)), "draw outputs") ||
            !check_cuda(cudaMemcpyAsync(m.d_w1, w1, bytes, cudaMemcpyHostToDevice, m.stream), "draw upload w1")) {
            return fail();
        }
    }
    for (int pos = 0; pos < positions; ++pos) {
        const float * row = logits + (size_t) pos * stride;
        // The first row already has the right conditioning token.
        if (pos) markov_delta<<<1, 256, 0, m.stream>>>(round, pos, m.d_draws, m.d_w1, m.count, m.d_change);
        const auto * candidates = collect_candidates(row + round.first, pos ? m.d_change : nullptr,
                                                      round.top_k + round.window);
        markov_draw_kernel<<<1, 512, 0, m.stream>>>(round, pos, row, m.count, candidates, m.d_draws);
    }
    if (!check_cuda(cudaGetLastError(), "draw kernels") ||
        !check_cuda(cudaMemcpyAsync(draws, m.d_draws, positions * sizeof(MarkovDraw),
                                    cudaMemcpyDeviceToHost, m.stream), "draw results") ||
        !check_cuda(cudaStreamSynchronize(m.stream), "draw sync")) {
        return fail();
    }
    return draws[positions - 1].size > 0;
}
