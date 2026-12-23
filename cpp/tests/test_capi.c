/* Strict C11 pure-C test for include/memkernel.h (proves zero C++ types in ABI,
 * host-provided model callbacks, .npz round-trip, U>T>A lock, and concurrent reads/writes). */
#include "memkernel.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#  define MK_CLOSE_SOCK closesocket
#  define MK_SHUTDOWN_BOTH SD_BOTH
typedef SOCKET mk_sock_t;
typedef int mk_socklen_t;
#else
#  include <pthread.h>
#  include <sys/socket.h>
#  include <netinet/in.h>
#  include <arpa/inet.h>
#  include <unistd.h>
#  define MK_CLOSE_SOCK close
#  define MK_SHUTDOWN_BOTH SHUT_RDWR
#  ifndef INVALID_SOCKET
#    define INVALID_SOCKET (-1)
#  endif
typedef int mk_sock_t;
typedef socklen_t mk_socklen_t;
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
        out_scores[i] = (strstr(docs[i], "54321") || strstr(docs[i], "54322"))
            ? 0.95f : (strstr(docs[i], query) ? 0.80f : 0.20f);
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

/* Minimal local OpenAI-compatible mock HTTP server for session flush tests */
typedef struct mock_http_server {
    mk_sock_t listen_fd;
    int port;
    int req_count;
    volatile int hold; /* stall responses while non-zero (slow LLM) */
    volatile int fail; /* drop connections while non-zero (LLM outage) */
#ifdef _WIN32
    HANDLE thread;
#else
    pthread_t thread;
#endif
} mock_http_server_t;

static const char * mock_openai_body(int req_index) {
    static char body[2048];
    const char * fact = (req_index == 0)
        ? "svc-flush listens on port 54321."
        : "svc-flush listens on port 54322.";
    snprintf(body, sizeof(body),
        "{\"id\":\"mock\",\"model\":\"mock\",\"choices\":[{\"index\":0,"
        "\"message\":{\"role\":\"assistant\",\"content\":\"{\\\"ops\\\":[{\\\"op\\\":\\\"ADD\\\",\\\"target_ids\\\":[],"
        "\\\"src\\\":\\\"U\\\",\\\"owner\\\":\\\"user\\\",\\\"tier\\\":\\\"durable\\\",\\\"entities\\\":[\\\"svc-flush\\\"],"
        "\\\"fact\\\":\\\"%s\\\",\\\"turn_indices\\\":[0]}]}\"},"
        "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}",
        fact);
    return body;
}

static void mock_handle_client(mk_sock_t c, int req_index) {
    char buf[8192];
    size_t total = 0;
    size_t header_end = 0;
    size_t content_len = 0;
    while (total + 1 < sizeof(buf)) {
        int n = (int)recv(c, buf + total, (int)(sizeof(buf) - 1 - total), 0);
        if (n <= 0) break;
        total += (size_t)n;
        buf[total] = '\0';
        char * hdr = strstr(buf, "\r\n\r\n");
        if (hdr != NULL) {
            header_end = (size_t)(hdr - buf) + 4;
            const char * cl = strstr(buf, "Content-Length:");
            if (cl == NULL) cl = strstr(buf, "content-length:");
            if (cl != NULL) content_len = (size_t)strtoul(cl + 15, NULL, 10);
            if (total >= header_end + content_len) break;
        }
    }
    const char * body = mock_openai_body(req_index);
    char resp[3072];
    int rlen = snprintf(resp, sizeof(resp),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %lu\r\nConnection: close\r\n\r\n%s",
        (unsigned long)strlen(body), body);
    if (rlen > 0) {
        const char * p = resp;
        size_t left = (size_t)rlen;
        while (left > 0) {
            int n = (int)send(c, p, (int)left, 0);
            if (n <= 0) break;
            p += n;
            left -= (size_t)n;
        }
    }
    MK_CLOSE_SOCK(c);
}

#ifdef _WIN32
static DWORD WINAPI mock_http_loop(LPVOID p) {
#else
static void * mock_http_loop(void * p) {
#endif
    mock_http_server_t * srv = (mock_http_server_t *)p;
    for (;;) {
        mk_sock_t c = accept(srv->listen_fd, NULL, NULL);
        if (c == INVALID_SOCKET) break;
        while (srv->hold) {
#ifdef _WIN32
            Sleep(2);
#else
            struct timespec ts = {0, 2000000};
            nanosleep(&ts, NULL);
#endif
        }
        if (srv->fail) {
            MK_CLOSE_SOCK(c);
            continue;
        }
        mock_handle_client(c, srv->req_count);
        srv->req_count += 1;
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static int mock_http_start(mock_http_server_t * srv) {
    memset(srv, 0, sizeof(*srv));
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return -1;
#endif
    srv->listen_fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv->listen_fd == INVALID_SOCKET) return -1;
    int yes = 1;
    if (setsockopt(srv->listen_fd, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof(yes)) != 0) {
        MK_CLOSE_SOCK(srv->listen_fd);
        return -1;
    }
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (bind(srv->listen_fd, (const struct sockaddr *)&addr, (mk_socklen_t)sizeof(addr)) != 0) {
        MK_CLOSE_SOCK(srv->listen_fd);
        return -1;
    }
    if (listen(srv->listen_fd, 4) != 0) {
        MK_CLOSE_SOCK(srv->listen_fd);
        return -1;
    }
    mk_socklen_t alen = (mk_socklen_t)sizeof(addr);
    if (getsockname(srv->listen_fd, (struct sockaddr *)&addr, &alen) != 0) {
        MK_CLOSE_SOCK(srv->listen_fd);
        return -1;
    }
    srv->port = (int)ntohs(addr.sin_port);
#ifdef _WIN32
    srv->thread = CreateThread(NULL, 0, mock_http_loop, srv, 0, NULL);
    if (srv->thread == NULL) {
        MK_CLOSE_SOCK(srv->listen_fd);
        return -1;
    }
#else
    if (pthread_create(&srv->thread, NULL, mock_http_loop, srv) != 0) {
        MK_CLOSE_SOCK(srv->listen_fd);
        return -1;
    }
#endif
    return 0;
}

static void mock_http_stop(mock_http_server_t * srv) {
    shutdown(srv->listen_fd, MK_SHUTDOWN_BOTH);
    MK_CLOSE_SOCK(srv->listen_fd);
#ifdef _WIN32
    if (srv->thread != NULL) {
        WaitForSingleObject(srv->thread, INFINITE);
        CloseHandle(srv->thread);
    }
    WSACleanup();
#else
    pthread_join(srv->thread, NULL);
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

    /* Improvement 1: session read-only inspection + NULL handling */
    CHECK(mk_session_pressure(NULL) == 0.0);
    CHECK(strlen(mk_last_error()) > 0);
    CHECK(mk_session_verify_invariants(NULL) == MK_ERR_INVALID_ARG);
    CHECK(mk_session_write_error_count(NULL) == 0);
    {
        char * nullmsg = NULL;
        CHECK(mk_session_last_write_error(NULL, &nullmsg) == MK_ERR_INVALID_ARG);
    }

    /* Improvement 2: mk_session_flush(sess, true) flushes turns without advancing day */
    {
        mock_http_server_t msrv;
        CHECK(mock_http_start(&msrv) == 0);
        mk_llm_config_t mcfg = mk_llm_config_default();
        char mock_url[128];
        snprintf(mock_url, sizeof(mock_url), "http://127.0.0.1:%d/v1", msrv.port);
        mcfg.base_url = mock_url;
        mcfg.api_key = "test-key";
        mcfg.use_cache = false;
        mcfg.cache_dir = NULL;
        mcfg.audit_path = NULL;
        mcfg.max_retries = 0;
        mcfg.enforce_go_billing = false;
        mk_ops_config_t mops = mk_ops_config_default();
        mops.evict_chunk = 1;
        mops.update_style_focus = false;
        mk_session_config_t mscfg = mk_session_config_default();
        mscfg.window_k = 4;
        mscfg.auto_sleep_enabled = false;
        mk_session_t * msess = NULL;
        CHECK(mk_session_create(&cfg, &prov, &mcfg, &mops, &mscfg, &msess) == MK_OK);
        CHECK(msess != NULL);
        double p0 = mk_session_pressure(msess);
        CHECK(p0 >= 0.0 && p0 <= 1.0);
        CHECK(mk_session_verify_invariants(msess) == MK_OK);
        CHECK(mk_session_write_error_count(msess) == 0);
        char * msg0 = NULL;
        CHECK(mk_session_last_write_error(msess, &msg0) == MK_OK);
        CHECK(msg0 != NULL && strcmp(msg0, "") == 0);
        mk_string_free(msg0);

        CHECK(mk_session_ingest_turn(msess, "svc-flush listens on port 54321.", "ok", NULL, 1, false) == MK_OK);
        CHECK(mk_session_flush(msess, true) == MK_OK);
        mk_read_result_t fres;
        CHECK(mk_session_recall(msess, "svc-flush port 54321", false, 8, 256, &fres) == MK_OK);
        int found1 = 0;
        for (size_t i = 0; i < fres.n_hits; ++i) {
            if (fres.hits[i].text != NULL && strstr(fres.hits[i].text, "54321") != NULL) {
                CHECK(fres.hits[i].day == 1);
                found1 = 1;
            }
        }
        CHECK(found1 == 1);
        mk_read_result_free(&fres);

        /* Second flush must not increment day either: second turn is still written on day 1 */
        CHECK(mk_session_ingest_turn(msess, "svc-flush second note on port 54322.", "ok", NULL, 0, false) == MK_OK);
        CHECK(mk_session_flush(msess, true) == MK_OK);
        CHECK(mk_session_recall(msess, "svc-flush port 54322", false, 8, 256, &fres) == MK_OK);
        int found2 = 0;
        for (size_t i = 0; i < fres.n_hits; ++i) {
            if (fres.hits[i].text != NULL && strstr(fres.hits[i].text, "54322") != NULL) {
                CHECK(fres.hits[i].day == 1);
                found2 = 1;
            }
        }
        CHECK(found2 == 1);
        mk_read_result_free(&fres);

        double p1 = mk_session_pressure(msess);
        CHECK(p1 > 0.0 && p1 <= 1.0);
        CHECK(mk_session_verify_invariants(msess) == MK_OK);
        char sess_npz[512];
#ifdef _WIN32
        {
            char tdir[MAX_PATH];
            DWORD n = GetTempPathA((DWORD)sizeof(tdir), tdir);
            CHECK(n > 0 && n < (DWORD)sizeof(tdir));
            snprintf(sess_npz, sizeof(sess_npz), "%stest_capi_session_flush.npz", tdir);
        }
#else
        snprintf(sess_npz, sizeof(sess_npz), "/tmp/test_capi_session_flush.npz");
#endif
        CHECK(mk_session_save(msess, sess_npz) == MK_OK);
        remove(sess_npz);
        mk_session_destroy(msess);
        mock_http_stop(&msrv);
    }

    /* Improvement 3: background write-error observability & resilient save() */
    {
        mk_llm_config_t bad_lcfg = mk_llm_config_default();
        bad_lcfg.base_url = "http://127.0.0.1:1/never";
        bad_lcfg.api_key = "test-key";
        bad_lcfg.use_cache = false;
        bad_lcfg.cache_dir = NULL;
        bad_lcfg.audit_path = NULL;
        bad_lcfg.max_retries = 0;
        bad_lcfg.enforce_go_billing = false;
        mk_ops_config_t bad_ocfg = mk_ops_config_default();
        bad_ocfg.evict_chunk = 1;
        bad_ocfg.update_style_focus = false;
        mk_session_config_t bad_scfg = mk_session_config_default();
        bad_scfg.window_k = 1;
        bad_scfg.auto_sleep_enabled = false;
        mk_session_t * esess = NULL;
        CHECK(mk_session_create(&cfg, &prov, &bad_lcfg, &bad_ocfg, &bad_scfg, &esess) == MK_OK);
        CHECK(esess != NULL);
        CHECK(mk_session_write_error_count(esess) == 0);
        char * emsg = NULL;
        CHECK(mk_session_last_write_error(esess, &emsg) == MK_OK);
        CHECK(emsg != NULL && strcmp(emsg, "") == 0);
        mk_string_free(emsg);
        CHECK(mk_session_ingest_turn(esess, "svc-err first turn port 54321.", "ok", NULL, 1, false) == MK_OK);
        CHECK(mk_session_ingest_turn(esess, "svc-err second turn port 54321.", "ok", NULL, 1, false) == MK_OK);
        char err_npz[512];
#ifdef _WIN32
        {
            char tdir[MAX_PATH];
            DWORD n = GetTempPathA((DWORD)sizeof(tdir), tdir);
            CHECK(n > 0 && n < (DWORD)sizeof(tdir));
            snprintf(err_npz, sizeof(err_npz), "%stest_capi_session_err.npz", tdir);
        }
#else
        snprintf(err_npz, sizeof(err_npz), "/tmp/test_capi_session_err.npz");
#endif
        /* save() waits for idle and succeeds even after a background write job failed */
        CHECK(mk_session_save(esess, err_npz) == MK_OK);
        CHECK(mk_session_write_error_count(esess) >= 1);
        CHECK(mk_session_last_write_error(esess, &emsg) == MK_OK);
        CHECK(emsg != NULL && strlen(emsg) > 0);
        mk_string_free(emsg);
        /* drain() still returns and clears the historical worker error */
        CHECK(mk_session_drain(esess) != MK_OK);
        CHECK(strlen(mk_last_error()) > 0);
        CHECK(mk_session_drain(esess) == MK_OK);
        CHECK(mk_session_verify_invariants(esess) == MK_OK);
        remove(err_npz);
        mk_session_destroy(esess);
    }

    /* Improvement 4: zero-blind-spot mk_session_get_recent_turns (U/A/T separated) */
    {
        mock_http_server_t rsrv;
        CHECK(mock_http_start(&rsrv) == 0);
        char rurl[128];
        snprintf(rurl, sizeof(rurl), "http://127.0.0.1:%d", rsrv.port);

        mk_llm_config_t rlcfg = mk_llm_config_default();
        rlcfg.base_url = rurl;
        rlcfg.api_key = "mock-key";
        rlcfg.use_cache = false;
        rlcfg.cache_dir = NULL;
        rlcfg.audit_path = NULL;
        rlcfg.enforce_go_billing = false;

        mk_ops_config_t rocfg = mk_ops_config_default();
        rocfg.evict_chunk = 3;
        rocfg.update_style_focus = false;

        mk_session_config_t rscfg = mk_session_config_default();
        rscfg.window_k = 2;
        rscfg.auto_sleep_enabled = false;

        mk_session_t * rsess = NULL;
        CHECK(mk_session_create(&cfg, &prov, &rlcfg, &rocfg, &rscfg, &rsess) == MK_OK);
        CHECK(rsess != NULL);

        /* NULL argument check */
        mk_recent_turn_t * rturns = NULL;
        size_t rn = 99;
        CHECK(mk_session_get_recent_turns(NULL, &rturns, &rn) == MK_ERR_INVALID_ARG);
        CHECK(mk_session_get_recent_turns(rsess, &rturns, &rn) == MK_OK);
        CHECK(rturns == NULL && rn == 0);

        /* Push 4 turns with window_k=2, evict_chunk=3:
         * turns 1..2 are evicted into pending_flush_ (not yet committed to Store because 2 < 3),
         * turns 3..4 are in recent_turns_. ALL 4 must remain visible (zero blind spot). */
        CHECK(mk_session_ingest_turn(rsess, "turn 1 favorite color red", "got red", "play_music: Jay Chou", 1, false) == MK_OK);
        CHECK(mk_session_ingest_turn(rsess, "turn 2 city budapest", "got city", NULL, 1, false) == MK_OK);
        CHECK(mk_session_ingest_turn(rsess, "turn 3 pet orange cat", "cute cat", NULL, 1, false) == MK_OK);
        CHECK(mk_session_ingest_turn(rsess, "turn 4 drink latte", "nice latte", NULL, 1, false) == MK_OK);
        CHECK(mk_session_drain(rsess) == MK_OK);

        CHECK(mk_session_get_recent_turns(rsess, &rturns, &rn) == MK_OK);
        CHECK(rn == 4);
        CHECK(rturns != NULL);
        CHECK(rturns[0].day == 1);
        CHECK(strcmp(rturns[0].user, "turn 1 favorite color red") == 0);
        CHECK(strcmp(rturns[0].assistant, "got red") == 0);
        CHECK(strcmp(rturns[0].tool, "play_music: Jay Chou") == 0);
        CHECK(strcmp(rturns[3].user, "turn 4 drink latte") == 0);
        CHECK(strcmp(rturns[3].tool, "") == 0);
        mk_recent_turns_free(rturns, rn);

        /* Turn 5 evicts turn 3 into pending_flush_ -> hits evict_chunk=3 -> commits turns 1..3 to Store.
         * Live window now trims turns 1..3 and keeps only recent window_k=2 turns (4 and 5). */
        CHECK(mk_session_ingest_turn(rsess, "turn 5 trigger batch", "batch ok", NULL, 1, false) == MK_OK);
        CHECK(mk_session_drain(rsess) == MK_OK);

        CHECK(mk_session_get_recent_turns(rsess, &rturns, &rn) == MK_OK);
        CHECK(rn == 2);
        CHECK(strcmp(rturns[0].user, "turn 4 drink latte") == 0);
        CHECK(strcmp(rturns[1].user, "turn 5 trigger batch") == 0);
        mk_recent_turns_free(rturns, rn);

        /* flush(include_window=true) commits remaining turns 4..5 to Store and empties live window. */
        CHECK(mk_session_flush(rsess, true) == MK_OK);
        CHECK(mk_session_get_recent_turns(rsess, &rturns, &rn) == MK_OK);
        CHECK(rn == 0 && rturns == NULL);

        /* sleep_now(advance_day_after=false, flush_window=true) consolidates without error or day shift */
        CHECK(mk_session_sleep_now(NULL, false, true) == MK_ERR_INVALID_ARG);
        CHECK(mk_session_ingest_turn(rsess, "turn 6 before sleep", "goodnight", NULL, 1, false) == MK_OK);
        CHECK(mk_session_sleep_now(rsess, false, true) == MK_OK);
        CHECK(mk_session_get_recent_turns(rsess, &rturns, &rn) == MK_OK);
        CHECK(rn == 0 && rturns == NULL);
        CHECK(mk_session_verify_invariants(rsess) == MK_OK);

        mk_session_destroy(rsess);

        /* A backlog behind a slow LLM must never drop uncommitted turns, even past the soft cap (16). */
        rlcfg.max_retries = 0;
        rocfg.evict_chunk = 1;
        rscfg.window_k = 1;
        rsess = NULL;
        CHECK(mk_session_create(&cfg, &prov, &rlcfg, &rocfg, &rscfg, &rsess) == MK_OK);
        rsrv.hold = 1;
        for (int i = 0; i < 40; ++i) {
            char utext[64];
            snprintf(utext, sizeof(utext), "backlog turn %d", i);
            CHECK(mk_session_ingest_turn(rsess, utext, "ok", NULL, 1, false) == MK_OK);
        }
        CHECK(mk_session_get_recent_turns(rsess, &rturns, &rn) == MK_OK);
        CHECK(rn == 40);
        CHECK(strcmp(rturns[0].user, "backlog turn 0") == 0);
        CHECK(strcmp(rturns[39].user, "backlog turn 39") == 0);
        mk_recent_turns_free(rturns, rn);
        rsrv.hold = 0;
        CHECK(mk_session_drain(rsess) == MK_OK);
        CHECK(mk_session_get_recent_turns(rsess, &rturns, &rn) == MK_OK);
        CHECK(rn == 1);
        CHECK(strcmp(rturns[0].user, "backlog turn 39") == 0);
        mk_recent_turns_free(rturns, rn);

        /* Turns whose commit failed stay visible, but only up to the soft cap. */
        rsrv.fail = 1;
        for (int i = 0; i < 40; ++i) {
            CHECK(mk_session_ingest_turn(rsess, "outage turn", "ok", NULL, 1, false) == MK_OK);
        }
        CHECK(mk_session_drain(rsess) != MK_OK);
        CHECK(mk_session_write_error_count(rsess) == 40);
        CHECK(mk_session_get_recent_turns(rsess, &rturns, &rn) == MK_OK);
        CHECK(rn == 16);
        mk_recent_turns_free(rturns, rn);
        rsrv.fail = 0;

        mk_session_destroy(rsess);
        mock_http_stop(&rsrv);
    }

    printf("test_capi: ALL C11 ABI & CONCURRENCY CHECKS PASSED (hash=%s)\n", h1);
    return 0;
}
