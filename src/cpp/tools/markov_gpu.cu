#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int MARKOV_MAX_CAND = 1024;
constexpr int MARKOV_HIST_BINS = 64;

struct MarkovCandHeader {
    int   count;
    float vals[MARKOV_MAX_CAND];
    int   ids[MARKOV_MAX_CAND];
};

struct MarkovGpuState {
    int               device       = 0;
    int               count        = 0;
    int               rank         = 0;
    int               max_pos      = 0;
    cudaStream_t      stream       = nullptr;
    half *            d_w2         = nullptr;
    float *           d_logits_all = nullptr; // [max_pos, count]
    float *           d_out        = nullptr; // [count]
    float *           d_change     = nullptr; // [rank]
    int *             d_max_bits   = nullptr; // [1] ordered float bits for global max
    int *             d_hist       = nullptr; // [MARKOV_HIST_BINS]
    MarkovCandHeader *d_cand       = nullptr;
    float *           h_logits_all = nullptr; // pinned [max_pos, count]
    float *           h_out        = nullptr; // pinned [count]
    float *           h_change     = nullptr; // pinned [rank]
    MarkovCandHeader *h_cand       = nullptr; // pinned candidate output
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
        const int count,
        const int rank8) {
    const int row = blockIdx.x * rows_per_block + threadIdx.y;
    if (row >= count) {
        return;
    }
    const int lane = threadIdx.x;
    const uint4 *  __restrict__ w2_row8 = reinterpret_cast<const uint4 *>(w2 + (size_t) row * (rank8 << 3));
    const float4 * __restrict__ ch4     = reinterpret_cast<const float4 *>(change);

    float sum = 0.0f;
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

    __shared__ float s_bmax[rows_per_block];
    if (lane == 0) {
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
            if (bits > *d_max_bits) {
                atomicMax(d_max_bits, bits);
            }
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
        int bin = (int) (diff * 4.0f);
        if (bin < 0) bin = 0;
        if (bin >= MARKOV_HIST_BINS) bin = MARKOV_HIST_BINS - 1;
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
        s_thresh = (b_star == MARKOV_HIST_BINS - 1) ? -FLT_MAX : (gmax - (float) (b_star + 1) * 0.25f - 1e-5f);
    }
    __syncthreads();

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
    const int i = threadIdx.x;
    if (i == 0) {
        *d_max_bits   = float_to_ordered_int(-FLT_MAX);
        *d_cand_count = 0;
    }
    if (i < MARKOV_HIST_BINS) {
        d_hist[i] = 0;
    }
}

static void markov_gpu_free() {
    if (g_mg.d_w2)         cudaFree(g_mg.d_w2);
    if (g_mg.d_logits_all) cudaFree(g_mg.d_logits_all);
    if (g_mg.d_out)        cudaFree(g_mg.d_out);
    if (g_mg.d_change)     cudaFree(g_mg.d_change);
    if (g_mg.d_max_bits)   cudaFree(g_mg.d_max_bits);
    if (g_mg.d_hist)       cudaFree(g_mg.d_hist);
    if (g_mg.d_cand)       cudaFree(g_mg.d_cand);
    if (g_mg.h_logits_all) cudaFreeHost(g_mg.h_logits_all);
    if (g_mg.h_out)        cudaFreeHost(g_mg.h_out);
    if (g_mg.h_change)     cudaFreeHost(g_mg.h_change);
    if (g_mg.h_cand)       cudaFreeHost(g_mg.h_cand);
    if (g_mg.stream)       cudaStreamDestroy(g_mg.stream);
    g_mg = {};
}

} // namespace

extern "C" int markov_gpu_init(int device_id, const uint16_t * h_w2_fp16, int count, int rank, int max_pos) {
    if ((rank & 7) != 0 || count <= 0 || max_pos <= 0) {
        return 0;
    }
    if (device_id < 0) {
        if (cudaGetDevice(&device_id) != cudaSuccess) {
            device_id = 0;
        }
    }
    if (cudaSetDevice(device_id) != cudaSuccess) {
        return 0;
    }
    markov_gpu_free();
    g_mg.device  = device_id;
    g_mg.count   = count;
    g_mg.rank    = rank;
    g_mg.max_pos = max_pos;

    if (cudaStreamCreateWithFlags(&g_mg.stream, cudaStreamNonBlocking) != cudaSuccess) {
        markov_gpu_free();
        return 0;
    }
    const size_t w2_bytes  = (size_t) count * rank * sizeof(half);
    const size_t row_bytes = (size_t) count * sizeof(float);
    const size_t all_bytes = (size_t) max_pos * row_bytes;
    const size_t ch_bytes  = (size_t) rank * sizeof(float);

    if (cudaMalloc(&g_mg.d_w2, w2_bytes) != cudaSuccess ||
        cudaMalloc(&g_mg.d_logits_all, all_bytes) != cudaSuccess ||
        cudaMalloc(&g_mg.d_out, row_bytes) != cudaSuccess ||
        cudaMalloc(&g_mg.d_change, ch_bytes) != cudaSuccess ||
        cudaMalloc(&g_mg.d_max_bits, sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_mg.d_hist, MARKOV_HIST_BINS * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_mg.d_cand, sizeof(MarkovCandHeader)) != cudaSuccess ||
        cudaHostAlloc(&g_mg.h_logits_all, all_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&g_mg.h_out, row_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&g_mg.h_change, ch_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&g_mg.h_cand, sizeof(MarkovCandHeader), cudaHostAllocDefault) != cudaSuccess) {
        markov_gpu_free();
        return 0;
    }
    if (cudaMemcpyAsync(g_mg.d_w2, h_w2_fp16, w2_bytes, cudaMemcpyHostToDevice, g_mg.stream) != cudaSuccess ||
        cudaStreamSynchronize(g_mg.stream) != cudaSuccess) {
        markov_gpu_free();
        return 0;
    }
    return 1;
}

extern "C" void markov_gpu_upload_round(const float * const * logits_slices, int n_pos) {
    if (!g_mg.d_w2 || n_pos <= 0) return;
    if (n_pos > g_mg.max_pos) n_pos = g_mg.max_pos;
    const size_t row_bytes = (size_t) g_mg.count * sizeof(float);
    for (int p = 0; p < n_pos; ++p) {
        std::memcpy(g_mg.h_logits_all + (size_t) p * g_mg.count, logits_slices[p], row_bytes);
    }
    cudaSetDevice(g_mg.device);
    cudaMemcpyAsync(g_mg.d_logits_all, g_mg.h_logits_all, (size_t) n_pos * row_bytes,
                    cudaMemcpyHostToDevice, g_mg.stream);
}

extern "C" const float * markov_gpu_correct_pos(int pos, const float * change) {
    if (!g_mg.d_w2 || pos < 0 || pos >= g_mg.max_pos) return nullptr;
    cudaSetDevice(g_mg.device);
    std::memcpy(g_mg.h_change, change, (size_t) g_mg.rank * sizeof(float));
    cudaMemcpyAsync(g_mg.d_change, g_mg.h_change, (size_t) g_mg.rank * sizeof(float),
                    cudaMemcpyHostToDevice, g_mg.stream);
    constexpr int rows_per_block = 4;
    const dim3 grid((unsigned) ((g_mg.count + rows_per_block - 1) / rows_per_block), 1, 1);
    const dim3 block(32, rows_per_block, 1);
    markov_correct_f16_max_kernel<rows_per_block><<<grid, block, 0, g_mg.stream>>>(
        g_mg.d_w2, g_mg.d_logits_all + (size_t) pos * g_mg.count, g_mg.d_change, g_mg.d_out,
        nullptr, g_mg.count, g_mg.rank >> 3);
    cudaMemcpyAsync(g_mg.h_out, g_mg.d_out, (size_t) g_mg.count * sizeof(float),
                    cudaMemcpyDeviceToHost, g_mg.stream);
    cudaStreamSynchronize(g_mg.stream);
    return g_mg.h_out;
}

// Returns number of sparse candidates in (*out_vals, *out_ids) if <= MARKOV_MAX_CAND (guaranteed >= k_fetch),
// or -1 if fallback to full d_out (already copied into *out_full) is needed.
extern "C" int markov_gpu_correct_topk_pos(
        int pos, const float * change, int k_fetch,
        const float ** out_vals, const int ** out_ids, const float ** out_full) {
    if (!g_mg.d_w2 || pos < 0 || pos >= g_mg.max_pos) return 0;
    cudaSetDevice(g_mg.device);
    std::memcpy(g_mg.h_change, change, (size_t) g_mg.rank * sizeof(float));
    cudaMemcpyAsync(g_mg.d_change, g_mg.h_change, (size_t) g_mg.rank * sizeof(float),
                    cudaMemcpyHostToDevice, g_mg.stream);
    markov_reset_ctrl_kernel<<<1, 64, 0, g_mg.stream>>>(g_mg.d_max_bits, g_mg.d_hist, &g_mg.d_cand->count);

    constexpr int rows_per_block = 4;
    const dim3 grid((unsigned) ((g_mg.count + rows_per_block - 1) / rows_per_block), 1, 1);
    const dim3 block(32, rows_per_block, 1);
    markov_correct_f16_max_kernel<rows_per_block><<<grid, block, 0, g_mg.stream>>>(
        g_mg.d_w2, g_mg.d_logits_all + (size_t) pos * g_mg.count, g_mg.d_change, g_mg.d_out,
        g_mg.d_max_bits, g_mg.count, g_mg.rank >> 3);

    markov_hist_kernel<<<64, 256, 0, g_mg.stream>>>(g_mg.d_out, g_mg.d_max_bits, g_mg.d_hist, g_mg.count);
    markov_collect_kernel<<<64, 256, 0, g_mg.stream>>>(
        g_mg.d_out, g_mg.d_max_bits, g_mg.d_hist, g_mg.d_cand, g_mg.count, k_fetch);

    cudaMemcpyAsync(g_mg.h_cand, g_mg.d_cand, sizeof(MarkovCandHeader), cudaMemcpyDeviceToHost, g_mg.stream);
    cudaStreamSynchronize(g_mg.stream);

    const int n_cand = g_mg.h_cand->count;
    if (n_cand >= k_fetch && n_cand <= MARKOV_MAX_CAND) {
        *out_vals = g_mg.h_cand->vals;
        *out_ids  = g_mg.h_cand->ids;
        return n_cand;
    }
    // Fallback: copy full d_out
    cudaMemcpyAsync(g_mg.h_out, g_mg.d_out, (size_t) g_mg.count * sizeof(float),
                    cudaMemcpyDeviceToHost, g_mg.stream);
    cudaStreamSynchronize(g_mg.stream);
    *out_full = g_mg.h_out;
    return -1;
}
