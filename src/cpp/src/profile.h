#pragma once
// profile.h: time an allocated graph operator by operator
//
// Runs the graph through ggml_backend_sched_graph_compute with an eval callback so every
// split copies its real device inputs and every node runs in exact graph order, waiting for
// the device after each node. Fusions between neighbouring nodes do not happen in this mode,
// so the sum is an upper bound of the unprofiled run. The graph must have been allocated
// and have valid inputs set.

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

static bool profile_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph, int top) {
    using clock = std::chrono::steady_clock;

    struct Row {
        double seconds = 0;
        int    count   = 0;
    };

    struct ProfileState {
        ggml_backend_sched_t       sched   = nullptr;
        std::map<std::string, Row> rows;
        double                     total   = 0;
        int                        nodes   = 0;
        clock::time_point          started = {};
    };

    ProfileState state;
    state.sched = sched;

    auto eval_cb = [](struct ggml_tensor * t, bool ask, void * user_data) -> bool {
        auto * st      = static_cast<ProfileState *>(user_data);
        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(st->sched, t);
        if (ask) {
            if (b) {
                ggml_backend_synchronize(b);
            }
            st->started = clock::now();
            return true;
        }
        const double seconds = std::chrono::duration<double>(clock::now() - st->started).count();
        char         key[160];
        snprintf(key, sizeof(key), "%-8s %-16s [%5lld %5lld %4lld]", b ? ggml_backend_name(b) : "unknown",
                 ggml_op_desc(t), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
        st->rows[key].seconds += seconds;
        st->rows[key].count++;
        st->total += seconds;
        st->nodes++;
        return true;
    };

    ggml_backend_sched_set_eval_callback(sched, eval_cb, &state);
    const enum ggml_status status = ggml_backend_sched_graph_compute(sched, graph);
    ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);

    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "[profile] graph compute failed with status %d\n", (int) status);
        return false;
    }

    std::vector<std::pair<std::string, Row>> sorted(state.rows.begin(), state.rows.end());
    std::sort(sorted.begin(), sorted.end(), [](auto & a, auto & b) { return a.second.seconds > b.second.seconds; });
    fprintf(stderr, "[profile] %d nodes, node-by-node total %.3f s\n", state.nodes, state.total);
    for (size_t i = 0; i < sorted.size() && i < (size_t) top; i++) {
        fprintf(stderr, "[profile] %7.1f ms  x%-3d %s\n", sorted[i].second.seconds * 1e3, sorted[i].second.count,
                sorted[i].first.c_str());
    }
    return state.nodes > 0;
}
