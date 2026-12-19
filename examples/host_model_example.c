/* Host-Provided Models Example (pure C11):
 * Demonstrates how any C/C++ host application supplies its OWN embedding/reranker models,
 * CUDA context, and GPU scheduler to libmemkernel (memkernel.dll / libmemkernel.so) via:
 *   - Option A: Host callbacks (`mk_model_provider_t.{tokenize,detokenize,embed,rerank}`), OR
 *   - Option B: Borrowed `llama_model *` pointers (`borrowed_embed_llama_model`,
 *               `borrowed_rerank_llama_model`) when the host already loaded GGUF models in llama.cpp.
 *
 * Build & run (Linux / WSL2):
 *   gcc -std=c11 -Wall -Wextra -Werror \
 *       -Iinclude examples/host_model_example.c \
 *       -Lbuild/linux -Wl,-rpath,'$ORIGIN/../build/linux:../llama.cpp/build-memkernel/bin' \
 *       -lmemkernel -lm -o build/linux/host_model_example
 *   ./build/linux/host_model_example
 *
 * Build & run (Windows MSVC x64 Native Tools):
 *   cl /std:c11 /W4 /WX /Iinclude examples/host_model_example.c build/win/memkernel.lib /Fe:build/win/host_model_example.exe
 *   set PATH=%CD%\build\win;%CD%\..\llama.cpp\build-memkernel-win\bin;%CUDA_PATH%\bin;%PATH%
 *   build\win\host_model_example.exe
 */
#include "memkernel.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Simulated host GPU runtime state (owns its own model weights, CUDA stream & scheduler). */
typedef struct host_gpu_engine {
    const char * engine_name;
    int embed_calls;
    int rerank_calls;
} host_gpu_engine_t;

static int host_tokenize(void * ud, const char * text, int32_t * out_ids, size_t max_ids, size_t * out_n_ids) {
    (void)ud;
    size_t n = strlen(text);
    *out_n_ids = n;
    if (out_ids && max_ids >= n) {
        for (size_t i = 0; i < n; ++i) out_ids[i] = (unsigned char)text[i];
    }
    return 0;
}

static int host_detokenize(void * ud, const int32_t * ids, size_t n_ids, char * out_buf, size_t buf_cap, size_t * out_len) {
    (void)ud;
    *out_len = n_ids;
    if (out_buf && buf_cap > n_ids) {
        for (size_t i = 0; i < n_ids; ++i) out_buf[i] = (char)(ids[i] & 0x7F);
        out_buf[n_ids] = '\0';
    }
    return 0;
}

/* Host embed callback: runs on the host's own CUDA stream / TensorRT / ONNX / llama.cpp scheduler. */
static int host_embed(
    void * ud,
    const char * const * texts,
    size_t n_texts,
    bool is_query,
    int32_t dim,
    float * out_vecs
) {
    host_gpu_engine_t * eng = (host_gpu_engine_t *)ud;
    eng->embed_calls += 1;
    (void)is_query;

    for (size_t t = 0; t < n_texts; ++t) {
        float * v = out_vecs + t * (size_t)dim;
        memset(v, 0, sizeof(float) * (size_t)dim);
        const unsigned char * s = (const unsigned char *)texts[t];
        for (size_t i = 0; s[i] != '\0'; ++i) {
            /* Simple hashed bigram projection; replace with host GPU forward pass. */
            unsigned h = (unsigned)s[i] * 131u + (unsigned)(s[i + 1] ? s[i + 1] : 1u) * 17u;
            v[h % (size_t)dim] += 1.0f;
        }
        float n2 = 0.0f;
        for (int32_t d = 0; d < dim; ++d) n2 += v[d] * v[d];
        float inv = (n2 > 0.0f) ? (1.0f / sqrtf(n2)) : 1.0f;
        for (int32_t d = 0; d < dim; ++d) v[d] *= inv;
    }
    return 0;
}

/* Host rerank callback: scores P(yes) in [0, 1] using host's own reranker & GPU queue. */
static int host_rerank(
    void * ud,
    const char * query,
    const char * const * docs,
    size_t n_docs,
    const char * instruction,
    float * out_scores
) {
    host_gpu_engine_t * eng = (host_gpu_engine_t *)ud;
    eng->rerank_calls += 1;
    (void)instruction;

    for (size_t i = 0; i < n_docs; ++i) {
        if (strstr(docs[i], "CUDA") && strstr(query, "GPU")) {
            out_scores[i] = 0.97f;
        } else if (strstr(docs[i], "audio") && strstr(query, "voice")) {
            out_scores[i] = 0.91f;
        } else {
            out_scores[i] = 0.04f;
        }
    }
    return 0;
}

int main(void) {
    host_gpu_engine_t engine = { "HostSharedCudaScheduler", 0, 0 };

    mk_store_config_t cfg = mk_store_config_default(64 * 1024);
    cfg.m_dense = 16;
    cfg.k_cand = 16;
    cfg.k_one_hop_reserve = 4;

    /* Option A: Inject host callbacks (libmemkernel allocates zero GPU models of its own). */
    mk_model_provider_t prov = mk_model_provider_default();
    prov.user_data  = &engine;
    prov.tokenize   = host_tokenize;
    prov.detokenize = host_detokenize;
    prov.embed      = host_embed;
    prov.rerank     = host_rerank;

    /*
     * Option B (when host already loaded llama.cpp GGUF models in the same process):
     *   mk_model_provider_t prov = mk_model_provider_default();
     *   prov.borrowed_embed_llama_model  = host_embed_llama_model_ptr;   // llama_model *
     *   prov.borrowed_rerank_llama_model = host_rerank_llama_model_ptr;  // llama_model *
     *   prov.n_gpu_layers = 999;
     *   prov.rerank_chunk_size = 8;
     * libmemkernel shares host model weights & CUDA context without duplicating VRAM and
     * never frees borrowed models on mk_store_destroy() / mk_session_destroy().
     */

    mk_store_t * store = NULL;
    if (mk_store_create(&cfg, &prov, &store) != MK_OK) {
        fprintf(stderr, "mk_store_create failed: %s\n", mk_last_error());
        return 1;
    }

    const char * e1[] = { "gpu-scheduler", "CUDA" };
    const char * e2[] = { "voice-pipeline" };
    mk_write_options_t wo = mk_write_options_default();
    wo.src = MK_SRC_U;
    wo.owner = MK_OWNER_USER;
    wo.tier = MK_TIER_DURABLE;

    uint16_t id1 = MK_NONE16, id2 = MK_NONE16;
    wo.entities = e1; wo.n_entities = 2;
    mk_store_write_item(store, "Host TTS and MemKernel share one CUDA context on RTX 3080 8 GB.", &wo, &id1);
    wo.entities = e2; wo.n_entities = 1;
    mk_store_write_item(store, "Voice audio stream runs at 16 kHz mono PCM.", &wo, &id2);

    mk_read_options_t ro = mk_read_options_default();
    mk_read_result_t res;
    if (mk_store_read(store, "How do we share the GPU?", &ro, 12, 6, &res) != MK_OK) {
        fprintf(stderr, "mk_store_read failed: %s\n", mk_last_error());
        mk_store_destroy(store);
        return 1;
    }

    printf("[%s] embed_calls=%d rerank_calls=%d n_hits=%zu\n%s\n",
           engine.engine_name, engine.embed_calls, engine.rerank_calls,
           res.n_hits, res.recalled_block ? res.recalled_block : "");

    mk_read_result_free(&res);
    mk_store_destroy(store);
    printf("host_model_example: OK\n");
    return 0;
}
