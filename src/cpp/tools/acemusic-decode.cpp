// acemusic-decode: latent frames (.npy, [frames, 128] float32) to stereo PCM (.npy, [samples, 2])
//
//   acemusic-decode --model audio-decoder.gguf --latent latent.npy --out pcm.npy [--device MTL0]
//
// Decodes with the chunking the streaming player uses, so the output can be compared sample
// by sample with the PyTorch and MLX decoders.

#include "audio-decoder.h"
#include "npy.h"
#include "profile.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>

// Time one chunk operator by operator.
static bool profile_chunk(AudioDecoder * m, const float * latent, int frames) {
    std::vector<float> pcm((size_t) frames * m->samples_per_latent * 2);
    audio_decoder_chunk(m, latent, frames, pcm.data());  // builds the graph and warms the kernels
    // Scratch buffers can alias inputs after the warmup graph finishes.
    ggml_backend_tensor_set(m->input, latent, 0, ggml_nbytes(m->input));
    return profile_graph(m->sched, m->graph, 40);
}

int main(int argc, char ** argv) {
    const char *model = NULL, *latent_path = NULL, *out = NULL;
    int64_t     start_sample = 0;
    int         repeat       = 1;
    bool        profile      = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--profile")) {
            profile = true;  // time one chunk operator by operator instead of decoding
        }
    }
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--profile")) {
            i--;
            continue;
        }
        if (!strcmp(argv[i], "--model")) {
            model = argv[i + 1];
        } else if (!strcmp(argv[i], "--latent")) {
            latent_path = argv[i + 1];
        } else if (!strcmp(argv[i], "--out")) {
            out = argv[i + 1];
        } else if (!strcmp(argv[i], "--start-sample")) {
            start_sample = atoll(argv[i + 1]);
        } else if (!strcmp(argv[i], "--repeat")) {
            repeat = atoi(argv[i + 1]);  // decode again to time a warm run
        } else if (!strcmp(argv[i], "--device")) {
            if (!backend_set_device(argv[i + 1])) {
                return 1;
            }
        }
    }
    if (!model || !latent_path || !out) {
        fprintf(stderr,
                "usage: %s --model GGUF --latent NPY --out NPY [--start-sample N] [--repeat N] [--device NAME]\n",
                argv[0]);
        return 1;
    }

    AudioDecoder decoder = {};
    audio_decoder_load(&decoder, model);
    NpyArray           latent = npy_read(latent_path);
    const int          frames = (int) latent.shape[0];
    std::vector<float> pcm;
    if (profile) {
        const bool ok = profile_chunk(&decoder, latent.data.data(), frames < decoder.chunk ? frames : decoder.chunk);
        audio_decoder_free(&decoder);
        return ok ? 0 : 1;
    }
    for (int run = 0; run < repeat; run++) {
        decoder.seconds_graph = decoder.seconds_istft = 0.0;
        auto started                                  = std::chrono::steady_clock::now();
        pcm          = audio_decoder_decode(&decoder, latent.data.data(), frames, start_sample, false);
        double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        fprintf(stderr, "[AudioDecoder] run %d: %d frames -> %zu samples in %.3f s (graph %.3f s, istft %.3f s)\n", run,
                frames, pcm.size() / 2, total, decoder.seconds_graph, decoder.seconds_istft);
    }
    npy_write(out, pcm.data(), { (int64_t) (pcm.size() / 2), 2 });
    audio_decoder_free(&decoder);
    return 0;
}
