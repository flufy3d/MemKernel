/* Minimal pure-C11 example: embedding libmemkernel (memkernel.dll / libmemkernel.so).
 *
 * Build & run (Linux / WSL2):
 *   gcc -std=c11 -Wall -Wextra -Werror \
 *       -Iinclude examples/c_embed_example.c \
 *       -Lbuild/linux -Wl,-rpath,'$ORIGIN/../build/linux:../llama.cpp/build-memkernel/bin' \
 *       -lmemkernel -lm -o build/linux/c_embed_example
 *   ./build/linux/c_embed_example
 *
 * Build & run (Windows MSVC x64 Native Tools):
 *   cl /std:c11 /W4 /WX /Iinclude examples/c_embed_example.c build/win/memkernel.lib /Fe:build/win/c_embed_example.exe
 *   set PATH=%CD%\build\win;%CD%\..\llama.cpp\build-memkernel-win\bin;%CUDA_PATH%\bin;%PATH%
 *   build\win\c_embed_example.exe
 *
 * Pass optional GGUF paths to use built-in llama.cpp GPU/CPU inference:
 *   c_embed_example data/models/qwen3-embedding-0.6b-q8_0.gguf data/models/qwen3-reranker-0.6b-q8_0.gguf
 */
#include "memkernel.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#endif

/* Fallback deterministic callbacks used when no GGUF paths are passed on argv. */
static int demo_tokenize(void * ud, const char * text, int32_t * out_ids, size_t max_ids, size_t * out_n_ids) {
    (void)ud;
    size_t n = strlen(text);
    *out_n_ids = n;
    if (out_ids && max_ids >= n) {
        for (size_t i = 0; i < n; ++i) out_ids[i] = (unsigned char)text[i];
    }
    return 0;
}

static int demo_detokenize(void * ud, const int32_t * ids, size_t n_ids, char * out_buf, size_t buf_cap, size_t * out_len) {
    (void)ud;
    *out_len = n_ids;
    if (out_buf && buf_cap > n_ids) {
        for (size_t i = 0; i < n_ids; ++i) out_buf[i] = (char)(ids[i] & 0x7F);
        out_buf[n_ids] = '\0';
    }
    return 0;
}

static int demo_embed(void * ud, const char * const * texts, size_t n_texts, bool is_query, int32_t dim, float * out_vecs) {
    (void)ud;
    (void)is_query;
    for (size_t t = 0; t < n_texts; ++t) {
        float * v = out_vecs + t * (size_t)dim;
        memset(v, 0, sizeof(float) * (size_t)dim);
        const unsigned char * s = (const unsigned char *)texts[t];
        for (size_t i = 0; s[i] != '\0'; ++i) v[(s[i] * 31u + i * 7u) % (size_t)dim] += 1.0f;
        float n2 = 0.0f;
        for (int32_t d = 0; d < dim; ++d) n2 += v[d] * v[d];
        float inv = (n2 > 0.0f) ? (1.0f / sqrtf(n2)) : 1.0f;
        for (int32_t d = 0; d < dim; ++d) v[d] *= inv;
    }
    return 0;
}

static int demo_rerank(void * ud, const char * query, const char * const * docs, size_t n_docs, const char * ins, float * out_scores) {
    (void)ud;
    (void)ins;
    for (size_t i = 0; i < n_docs; ++i) {
        out_scores[i] = strstr(docs[i], "54321") ? 0.96f : (strstr(docs[i], query) ? 0.80f : 0.12f);
    }
    return 0;
}

int main(int argc, char ** argv) {
    /* 1. Configure a 128 KB fixed-byte store (voice k_cand=32 / k_one_hop_reserve=8 tier). */
    mk_store_config_t scfg = mk_store_config_default(128 * 1024);
    scfg.m_dense = 32;
    scfg.k_cand = 32;
    scfg.k_one_hop_reserve = 8;

    mk_model_provider_t prov = mk_model_provider_default();
    if (argc >= 3) {
        /* Option C: Let libmemkernel load and own llama.cpp GGUF models directly. */
        prov.embed_gguf_path = argv[1];
        prov.rerank_gguf_path = argv[2];
        prov.n_gpu_layers = 999;      /* 999 = full GPU offload, 0 = pure CPU AVX2 */
        prov.rerank_chunk_size = 8;   /* pause check every 8 candidates */
    } else {
        prov.tokenize = demo_tokenize;
        prov.detokenize = demo_detokenize;
        prov.embed = demo_embed;
        prov.rerank = demo_rerank;
    }

    /* 2. Direct Store CRUD + U > T > A source trust lock + .npz persistence. */
    mk_store_t * store = NULL;
    if (mk_store_create(&scfg, &prov, &store) != MK_OK) {
        fprintf(stderr, "mk_store_create failed: %s\n", mk_last_error());
        return 1;
    }

    const char * ents[] = { "svc-auth", "port 54321" };
    mk_write_options_t wo = mk_write_options_default();
    wo.src = MK_SRC_U;
    wo.owner = MK_OWNER_USER;
    wo.tier = MK_TIER_CORE;
    wo.entities = ents;
    wo.n_entities = 2;

    uint16_t item_id = MK_NONE16;
    if (mk_store_write_item(store, "svc-auth listens on port 54321 in production.", &wo, &item_id) != MK_OK) {
        fprintf(stderr, "mk_store_write_item failed: %s\n", mk_last_error());
        mk_store_destroy(store);
        return 1;
    }
    printf("[store] wrote item_id=%u (pressure=%.4f)\n", (unsigned)item_id, mk_store_pressure(store));

    char snap_path[512];
#ifdef _WIN32
    {
        char tdir[MAX_PATH];
        DWORD n = GetTempPathA((DWORD)sizeof(tdir), tdir);
        if (n == 0 || n >= (DWORD)sizeof(tdir)) {
            fprintf(stderr, "GetTempPathA failed\n");
            mk_store_destroy(store);
            return 1;
        }
        snprintf(snap_path, sizeof(snap_path), "%smemkernel_c_embed_example.npz", tdir);
    }
#else
    snprintf(snap_path, sizeof(snap_path), "/tmp/memkernel_c_embed_example.npz");
#endif
    if (mk_store_save(store, snap_path) != MK_OK) {
        fprintf(stderr, "mk_store_save failed: %s\n", mk_last_error());
        mk_store_destroy(store);
        return 1;
    }
    mk_store_destroy(store);

    /* 3. Create an async real-time Session, load the .npz snapshot, and run voice prefetch -> recall. */
    mk_llm_config_t lcfg = mk_llm_config_default();
    lcfg.base_url = "http://127.0.0.1:1/unused";
    lcfg.api_key = "demo-key";
    lcfg.use_cache = false;
    lcfg.enforce_go_billing = false;

    mk_ops_config_t ocfg = mk_ops_config_default();
    mk_session_config_t sess_cfg = mk_session_config_default();
    sess_cfg.max_recalled_items = 14;
    sess_cfg.auto_sleep_enabled = false;

    mk_session_t * sess = NULL;
    if (mk_session_create(&scfg, &prov, &lcfg, &ocfg, &sess_cfg, &sess) != MK_OK) {
        fprintf(stderr, "mk_session_create failed: %s\n", mk_last_error());
        return 1;
    }
    if (mk_session_load(sess, snap_path) != MK_OK) {
        fprintf(stderr, "mk_session_load failed: %s\n", mk_last_error());
        mk_session_destroy(sess);
        return 1;
    }

    /* Configure low GPU stream priority so host TTS/ASR/LLM streams always take precedence. */
    mk_session_set_gpu_priority(sess, MK_GPU_PRIO_LOW);

    /* Speculative prefetch while user is still speaking (non-blocking). */
    mk_session_prefetch(sess, "What port does svc-auth use?", 14, 640);
    mk_session_wait_prefetch(sess);

    /* Final ASR text matches prefetch -> served from cache immediately. */
    mk_read_result_t res;
    if (mk_session_recall(sess, "What port does svc-auth use?", true, 14, 640, &res) != MK_OK) {
        fprintf(stderr, "mk_session_recall failed: %s\n", mk_last_error());
        mk_session_destroy(sess);
        return 1;
    }
    printf("[session] recall cache_hit=%s n_hits=%zu\n%s\n%s\n",
           res.cache_hit ? "true" : "false",
           res.n_hits,
           res.profile_block ? res.profile_block : "",
           res.recalled_block ? res.recalled_block : "");
    mk_read_result_free(&res);

    /* Host reclaims GPU for TTS, then resumes MemKernel. */
    mk_session_pause(sess);
    mk_session_resume(sess);

    /* Non-blocking background turn enqueue (returns immediately; never stalls audio loop). */
    mk_session_ingest_turn(sess, "What port does svc-auth use?", "svc-auth listens on port 54321.", NULL, 1, false);
    mk_session_drain(sess);

    mk_session_destroy(sess);
    remove(snap_path);
    printf("c_embed_example: OK\n");
    return 0;
}
