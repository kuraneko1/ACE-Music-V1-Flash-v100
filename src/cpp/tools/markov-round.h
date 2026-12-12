#pragma once

#include <cstdint>

// The fast path handles one DSpark block and the usual music sampling recipe.
// The host sampler handles wider settings and ambiguous top-k boundaries.
constexpr int markov_positions = 8;
constexpr int markov_top_k = 128;
constexpr int markov_window = 64;
constexpr int markov_stops = 4;

struct MarkovRound {
    int first, top_k, window, history_size, stop_count;
    int history[markov_window], stops[markov_stops], greedy[markov_positions];
    double points[markov_positions], penalty, temperature, top_p;
};

struct MarkovDraw {
    int token, size;
    int ids[markov_top_k];
    double probabilities[markov_top_k];
};

extern "C" int markov_gpu_draw(const MarkovRound & round, int positions, const float * logits,
                               int stride, const uint16_t * w1, MarkovDraw * draws);
