#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

struct MarkovGpuState {
    int          device       = 0;
    int          count        = 0;
    int          rank         = 0;
    int          max_pos      = 0;
    cudaStream_t stream       = nullptr;
    half *       d_w2         = nullptr;
    float *      d_logits_all = nullptr; // [max_pos, count]
    float *      d_out        = nullptr; // [count]
    float *      d_change     = nullptr; // [rank]
    float *      h_logits_all = nullptr; // pinned [max_pos, count]
    float *      h_out        = nullptr; // pinned [count]
    float *      h_change     = nullptr; // pinned [rank]
};

static MarkovGpuState g_mg;

template <int rows_per_block>
__global__ void markov_correct_f16_kernel(
        const half *  __restrict__ w2,
        const float * __restrict__ logits_in,
        const float * __restrict__ change,
        float *       __restrict__ logits_out,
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

    if (lane == 0) {
        logits_out[row] = logits_in[row] + sum;
    }
}

static void markov_gpu_free() {
    if (g_mg.d_w2)         cudaFree(g_mg.d_w2);
    if (g_mg.d_logits_all) cudaFree(g_mg.d_logits_all);
    if (g_mg.d_out)        cudaFree(g_mg.d_out);
    if (g_mg.d_change)     cudaFree(g_mg.d_change);
    if (g_mg.h_logits_all) cudaFreeHost(g_mg.h_logits_all);
    if (g_mg.h_out)        cudaFreeHost(g_mg.h_out);
    if (g_mg.h_change)     cudaFreeHost(g_mg.h_change);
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
        cudaHostAlloc(&g_mg.h_logits_all, all_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&g_mg.h_out, row_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&g_mg.h_change, ch_bytes, cudaHostAllocDefault) != cudaSuccess) {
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
    markov_correct_f16_kernel<rows_per_block><<<grid, block, 0, g_mg.stream>>>(
        g_mg.d_w2, g_mg.d_logits_all + (size_t) pos * g_mg.count, g_mg.d_change, g_mg.d_out,
        g_mg.count, g_mg.rank >> 3);
    cudaMemcpyAsync(g_mg.h_out, g_mg.d_out, (size_t) g_mg.count * sizeof(float),
                    cudaMemcpyDeviceToHost, g_mg.stream);
    cudaStreamSynchronize(g_mg.stream);
    return g_mg.h_out;
}
