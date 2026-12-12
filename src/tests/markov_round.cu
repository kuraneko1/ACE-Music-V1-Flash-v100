// Standalone CUDA regression, no model weights needed. See V100.md for the build command.
#include "../cpp/tools/markov-round.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

extern "C" int markov_gpu_init(int, const uint16_t *, int, int, int, int *);

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

int main() {
    // An odd vocabulary exercises the final partial block. Only column zero
    // contributes, so the host reference has no reduction-order uncertainty.
    constexpr int count = 2051, rank = 256, first = 2, stride = first + count, positions = 7;
    std::vector<uint16_t> w1(count * rank), w2(count * rank);
    std::vector<float> raw(positions * stride, -INFINITY);
    MarkovRound r{};
    r.first = first;
    r.top_k = 100;
    r.window = 50;
    r.history_size = 2;
    r.history[0] = r.history[1] = first;
    r.stop_count = 1;
    r.stops[0] = 0;
    r.temperature = 0.8;
    r.penalty = 1.2;
    r.top_p = 0.95;
    for (int i = 0; i < count; ++i) {
        w1[i * rank] = __half_as_ushort(__float2half((i % 7) / 8.f));
        w2[i * rank] = __half_as_ushort(__float2half((i % 3) / 4.f));
    }
    for (int j = 0; j < positions; ++j) {
        r.greedy[j] = first;
        r.points[j] = (j + 1) / 8.;
        for (int i = 0; i < 400; ++i) raw[j * stride + first + i] = 2.f - i * 0.047f;
        if (j == positions - 1) raw[j * stride] = 5.f;
    }
    float * device = nullptr;
    CHECK(cudaMalloc(&device, raw.size() * sizeof(float)) == cudaSuccess);
    int gpu = -1;
    CHECK(markov_gpu_init(0, w2.data(), count, rank, positions, &gpu) && gpu == 0);
    MarkovDraw draws[positions];
    auto run = [&] {
        CHECK(cudaMemcpy(device, raw.data(), raw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        return markov_gpu_draw(r, positions, device, stride, w1.data(), draws);
    };
    for (int repeat = 0; repeat < 3; ++repeat) {
        CHECK(run() == 1);
        std::vector<int> seen{first, first};
        for (int j = 0; j < positions; ++j) {
            std::vector<std::pair<float, int>> candidates;
            for (int i = 0; i < count; ++i) {
                float v = raw[j * stride + first + i];
                if (j) v += ((seen.back() - first) % 7) * (i % 3) / 32.f;
                const double f = std::pow(r.penalty, std::count(seen.begin(), seen.end(), first + i));
                candidates.emplace_back(float(v < 0 ? v * f : v / f), first + i);
            }
            candidates.emplace_back(raw[j * stride], 0);
            std::sort(candidates.begin(), candidates.end(), std::greater<>());
            double mass = 0, kept = 0, weights[markov_top_k];
            for (int i = 0; i < r.top_k; ++i) {
                weights[i] = std::exp((double(candidates[i].first) - candidates[0].first) / r.temperature);
                mass += weights[i];
            }
            int size = 0;
            while (size < r.top_k && kept < r.top_p * mass) kept += weights[size++];
            CHECK(draws[j].size == size);
            double point = r.points[j];
            int token = -1;
            for (int i = 0; i < size; ++i) {
                CHECK(draws[j].ids[i] == candidates[i].second);
                CHECK(std::abs(draws[j].probabilities[i] - weights[i] / kept) < 1e-12);
                point -= weights[i] / kept;
                if (point < 0 && token < 0) token = candidates[i].second;
            }
            CHECK(draws[j].token == token);
            seen.push_back(token);
        }
    }
    raw[0] = NAN;
    CHECK(run() == 0);
    raw[0] = -INFINITY;
    raw[first + r.top_k] = raw[first + r.top_k - 1];
    CHECK(run() == 0);
    std::fill(raw.begin(), raw.end(), 1.f);
    CHECK(run() == 0);
    CHECK(cudaFree(device) == cudaSuccess);
    puts("GPU draws, distributions and host fallback passed");
}
