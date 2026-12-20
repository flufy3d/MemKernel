/* Strict C11 pure-C test for include/memkernel.h (proves zero C++ types in ABI,
 * host-provided model callbacks, .npz round-trip, U>T>A lock, and concurrent reads/writes). */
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
#else
#  include <pthread.h>
#endif

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "CHECK FAILED at %s:%d: %s (last_err=%s)\n", __FILE__, __LINE__, #cond, mk_last_error()); \
        exit(1); \
    } \
} while (0)

/* Simple deterministic char tokenizer + bag-of-bytes embedder + lexical reranker callbacks */
static int cb_tokenize(void * ud, const char * text, int32_t * out_ids, size_t max_ids, size_t * out_n_ids) {
    (void)ud;
    size_t n = strlen(text);
    *out_n_ids = n;
    if (out_ids && max_ids >= n) {
        for (size_t i = 0; i < n; ++i) {
            out_ids[i] = (unsigned char)text[i];
        }
    }
    return 0;
}

static int cb_detokenize(void * ud, const int32_t * ids, size_t n_ids, char * out_buf, size_t buf_cap, size_t * out_len) {
    (void)ud;
    *out_len = n_ids;
    if (out_buf && buf_cap > n_ids) {
        for (size_t i = 0; i < n_ids; ++i) {
            out_buf[i] = (char)(ids[i] & 0x7F);
        }
        out_buf[n_ids] = '\0';
    }
    return 0;
}

static int cb_embed(void * ud, const char * const * texts, size_t n_texts, bool is_query, int32_t dim, float * out_vecs) {
    (void)ud;
    (void)is_query;
    for (size_t t = 0; t < n_texts; ++t) {
        float * v = out_vecs + t * (size_t)dim;
        memset(v, 0, sizeof(float) * (size_t)dim);
        const unsigned char * s = (const unsigned char *)texts[t];
        for (size_t i = 0; s[i] != '\0'; ++i) {
            v[(s[i] * 31u + i * 7u) % (size_t)dim] += 1.0f;
        }
        float n2 = 0.0f;
        for (int32_t d = 0; d < dim; ++d) n2 += v[d] * v[d];
        float inv = (n2 > 0.0f) ? (1.0f / sqrtf(n2)) : 1.0f;
        for (int32_t d = 0; d < dim; ++d) v[d] *= inv;
    }
    return 0;
}

static int cb_rerank(void * ud, const char * query, const char * const * docs, size_t n_docs, const char * ins, float * out_scores) {
    (void)ud;
    (void)ins;
    for (size_t i = 0; i < n_docs; ++i) {
        out_scores[i] = strstr(docs[i], "54321") ? 0.95f : (strstr(docs[i], query) ? 0.80f : 0.20f);
    }
    return 0;
}

typedef struct reader_arg {
    mk_store_t * store;
    int iters;
} reader_arg_t;

#ifdef _WIN32
static DWORD WINAPI reader_thread(LPVOID p) {
#else
static void * reader_thread(void * p) {
#endif
    reader_arg_t * arg = (reader_arg_t *)p;
    mk_read_options_t ro = mk_read_options_default();
    ro.record_hits = false;
    for (int i = 0; i < arg->iters; ++i) {
        mk_read_result_t res;
        mk_status_t st = mk_store_read(arg->store, "port 54321", &ro, 12, 6, &res);
        CHECK(st == MK_OK);
        CHECK(res.profile_block != NULL);
        CHECK(res.recalled_block != NULL);
        mk_read_result_free(&res);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

int main(void) {
    mk_store_config_t cfg = mk_store_config_default(64 * 1024);
    mk_layout_t lay;
    CHECK(mk_compute_layout(&cfg, &lay) == MK_OK);
    CHECK(lay.layout_bytes <= cfg.capacity_bytes);

    mk_model_provider_t prov = mk_model_provider_default();
    prov.tokenize = cb_tokenize;
    prov.detokenize = cb_detokenize;
    prov.embed = cb_embed;
    prov.rerank = cb_rerank;

    mk_store_t * st = NULL;
    CHECK(mk_store_create(&cfg, &prov, &st) == MK_OK);
    CHECK(st != NULL);

    /* Write U and T items, verify U > T > A source lock returns MK_ERR_SOURCE_LOCK */
    const char * ents[] = { "svc-auth" };
    mk_write_options_t wo = mk_write_options_default();
    wo.src = MK_SRC_U;
    wo.owner = MK_OWNER_USER;
    wo.tier = MK_TIER_CORE;
    wo.entities = ents;
    wo.n_entities = 1;

    uint16_t u_id = MK_NONE16;
    CHECK(mk_store_write_item(st, "svc-auth listens on port 54321.", &wo, &u_id) == MK_OK);
    CHECK(u_id != MK_NONE16);

    mk_write_options_t wo_t = wo;
    wo_t.src = MK_SRC_T;
    wo_t.owner = MK_OWNER_TOOL;
    uint16_t dummy = MK_NONE16;
    mk_status_t lock_rc = mk_store_supersede_items(st, &u_id, 1, "hijack port 666", &wo_t, false, &dummy);
    CHECK(lock_rc == MK_ERR_SOURCE_LOCK);
    CHECK(strlen(mk_last_error()) > 0);

    /* Read with host callbacks */
    mk_read_options_t ro = mk_read_options_default();
    mk_read_result_t res;
    CHECK(mk_store_read(st, "svc-auth", &ro, 12, 6, &res) == MK_OK);
    CHECK(res.n_hits == 1);
    CHECK(res.hits[0].item_id == u_id);
    CHECK(strstr(res.recalled_block, "54321") != NULL);
    CHECK(strstr(res.profile_block, "User Core:") != NULL);
    mk_read_result_free(&res);

    /* Save & reload .npz, verify identical snapshot hash */
    char h1[65], h2[65];
    CHECK(mk_store_snapshot_hash(st, h1) == MK_OK);
    char tmp_npz[512];
#ifdef _WIN32
    {
        char tdir[MAX_PATH];
        DWORD n = GetTempPathA((DWORD)sizeof(tdir), tdir);
        CHECK(n > 0 && n < (DWORD)sizeof(tdir));
        snprintf(tmp_npz, sizeof(tmp_npz), "%stest_capi_store.npz", tdir);
    }
#else
    snprintf(tmp_npz, sizeof(tmp_npz), "/tmp/test_capi_store.npz");
#endif
    CHECK(mk_store_save(st, tmp_npz) == MK_OK);

    mk_store_t * st2 = NULL;
    CHECK(mk_store_from_file(tmp_npz, &prov, NULL, &st2) == MK_OK);
    CHECK(mk_store_snapshot_hash(st2, h2) == MK_OK);
    CHECK(strcmp(h1, h2) == 0);
    mk_store_destroy(st2);
    remove(tmp_npz);

    /* Concurrent reads while writer adds items */
    reader_arg_t rarg = { st, 40 };
#ifdef _WIN32
    HANDLE t1 = CreateThread(NULL, 0, reader_thread, &rarg, 0, NULL);
    HANDLE t2 = CreateThread(NULL, 0, reader_thread, &rarg, 0, NULL);
    CHECK(t1 != NULL && t2 != NULL);
#else
    pthread_t t1, t2;
    CHECK(pthread_create(&t1, NULL, reader_thread, &rarg) == 0);
    CHECK(pthread_create(&t2, NULL, reader_thread, &rarg) == 0);
#endif
    for (int i = 0; i < 20; ++i) {
        char buf[128];
        snprintf(buf, sizeof(buf), "Concurrent event note #%d for svc-auth.", i);
        wo.tier = MK_TIER_EVENT;
        CHECK(mk_store_write_item(st, buf, &wo, &dummy) == MK_OK);
    }
#ifdef _WIN32
    CHECK(WaitForSingleObject(t1, INFINITE) == WAIT_OBJECT_0);
    CHECK(WaitForSingleObject(t2, INFINITE) == WAIT_OBJECT_0);
    CloseHandle(t1);
    CloseHandle(t2);
#else
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
#endif
    CHECK(mk_store_verify_invariants(st) == MK_OK);

    mk_store_destroy(st);

    /* Stage 3: pure-C11 Session lifecycle, non-blocking ingest_turn, recall & drain */
    mk_llm_config_t lcfg = mk_llm_config_default();
    lcfg.base_url = "http://127.0.0.1:1/never";
    lcfg.api_key = "test-key";
    lcfg.use_cache = false;
    lcfg.enforce_go_billing = false;
    mk_ops_config_t ocfg = mk_ops_config_default();
    mk_session_config_t scfg = mk_session_config_default();
    CHECK(scfg.reply_reasoning_effort == NULL);
    scfg.auto_sleep_enabled = false;

    mk_session_t * sess = NULL;
    CHECK(mk_session_create(&cfg, &prov, &lcfg, &ocfg, &scfg, &sess) == MK_OK);
    CHECK(sess != NULL);
    CHECK(mk_session_ingest_turn(sess, "hello from pure C11", "hi there", NULL, 1, false) == MK_OK);

    /* Stage 4: real-time prefetch -> cache-hit recall, miss recall, pause/resume, priority & affinity */
    CHECK(mk_session_prefetch(sess, "svc-auth port 54321", 8, 256) == MK_OK);
    CHECK(mk_session_wait_prefetch(sess) == MK_OK);
    mk_read_result_t sres;
    CHECK(mk_session_recall(sess, "svc-auth port 54321", false, 8, 256, &sres) == MK_OK);
    CHECK(sres.cache_hit == true);
    mk_read_result_free(&sres);

    CHECK(mk_session_recall(sess, "different final query", false, 8, 256, &sres) == MK_OK);
    CHECK(sres.cache_hit == false);
    mk_read_result_free(&sres);

    CHECK(mk_session_pause(sess) == MK_OK);
    CHECK(mk_session_is_paused(sess) == true);
    CHECK(mk_session_resume(sess) == MK_OK);
    CHECK(mk_session_is_paused(sess) == false);

    CHECK(mk_session_set_gpu_priority(sess, MK_GPU_PRIO_LOW) == MK_OK);
    CHECK(mk_session_set_gpu_priority(sess, MK_GPU_PRIO_NORMAL) == MK_OK);
    const int32_t cpus[] = { 0, 1 };
    CHECK(mk_session_set_cpu_affinity(sess, cpus, 2, 2) == MK_OK);

    CHECK(mk_session_drain(sess) == MK_OK);
    CHECK(mk_session_pending_queue(sess) == 0);
    char shash[65];
    CHECK(mk_session_snapshot_hash(sess, shash) == MK_OK);
    CHECK(strlen(shash) == 64);
    mk_session_destroy(sess);

    printf("test_capi: ALL C11 ABI & CONCURRENCY CHECKS PASSED (hash=%s)\n", h1);
    return 0;
}
