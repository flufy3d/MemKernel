#ifndef MEMKERNEL_H
#define MEMKERNEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MK_VERSION_MAJOR 1
#define MK_VERSION_MINOR 2
#define MK_VERSION_PATCH 1
#define MK_VERSION_STRING "1.2.1"

#if defined(_WIN32)
#  if defined(MK_BUILDING_DLL)
#    define MK_API __declspec(dllexport)
#  elif defined(MK_STATIC)
#    define MK_API
#  else
#    define MK_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#  define MK_API __attribute__((visibility("default")))
#else
#  define MK_API
#endif

/* ================================================================ Error codes */
typedef enum mk_status {
    MK_OK                 =  0,
    MK_ERR_INVALID_ARG    = -1,
    MK_ERR_INVARIANT      = -2,
    MK_ERR_SOURCE_LOCK    = -3,
    MK_ERR_WRITE_REJECTED = -4,
    MK_ERR_TX_BUDGET      = -5,
    MK_ERR_IO             = -6,
    MK_ERR_BACKEND        = -7,
    MK_ERR_INTERNAL       = -8,
    MK_ERR_BILLING        = -9,
    MK_ERR_LLM            = -10
} mk_status_t;

/* Thread-local human-readable description of the most recent error on this thread. */
MK_API const char * mk_last_error(void);

/* ================================================================ Enums */
typedef enum mk_item_kind {
    MK_KIND_BUFFER      = 0,
    MK_KIND_EPISODIC    = 1,
    MK_KIND_FACT        = 2,
    MK_KIND_STYLE_FOCUS = 3
} mk_item_kind_t;

typedef enum mk_item_src {
    MK_SRC_U = 0,  /* User (highest trust: U > T > A) */
    MK_SRC_T = 1,  /* Tool / Subagent */
    MK_SRC_A = 2   /* Assistant (lowest trust) */
} mk_item_src_t;

typedef enum mk_item_owner {
    MK_OWNER_USER      = 0,
    MK_OWNER_ASSISTANT = 1,
    MK_OWNER_OTHER     = 2,
    MK_OWNER_TOOL      = 3
} mk_item_owner_t;

typedef enum mk_item_tier {
    MK_TIER_CORE    = 0,
    MK_TIER_DURABLE = 1,
    MK_TIER_EVENT   = 2,
    MK_TIER_BUFFER  = 3
} mk_item_tier_t;

typedef enum mk_item_status {
    MK_ITEM_FREE   = 0,
    MK_ITEM_ACTIVE = 1
} mk_item_status_t;

#define MK_NONE16      0xFFFFu
#define MK_IF_USED     1u
#define MK_IF_CHUNK    2u
#define MK_IF_MERGED   4u
#define MK_IF_DISTILL  8u
#define MK_IF_HISTORY  16u

/* ================================================================ Config & Layout */
typedef struct mk_store_config {
    uint64_t capacity_bytes;
    int32_t  page_tokens;
    int32_t  dim;
    uint32_t tx_bytes;           /* 0 = auto default_tx_bytes(capacity_bytes) */
    double   index_mult;
    double   ent_mult;
    double   edge_mult;
    double   item_mult;
    double   low_water_online;
    double   low_water_sleep;
    double   low_water_archive;
    bool     archive_superseded;
    double   history_coarse_penalty;
    int32_t  max_entities_per_item;
    int32_t  max_name_bytes;
    double   theta_syn;
    bool     merge_entities_by_embedding;
    int32_t  tool_chunk_tokens;
    int32_t  tool_max_chunks;
    int32_t  style_max_tokens;
    int32_t  m_dense;
    int32_t  k_cand;
    int32_t  k_one_hop_reserve;
    bool     use_one_hop;
    bool     use_reranker;
    bool     use_tier_eviction;
    double   tau_rel;
    int32_t  read_token_budget;
    bool     verify_every_op;
} mk_store_config_t;

typedef struct mk_layout {
    uint64_t capacity_bytes;
    int32_t  page_tokens;
    int32_t  page_bytes;
    int32_t  dim;
    int32_t  index_entry_bytes;
    int32_t  P;
    int32_t  I;
    int32_t  M;
    int32_t  E;
    int32_t  G;
    uint64_t name_arena_bytes;
    uint64_t tx_bytes;
    uint64_t page_pool_bytes;
    uint64_t index_bytes;
    uint64_t item_bytes;
    uint64_t ent_bytes;
    uint64_t edge_bytes;
    uint64_t graph_bytes;
    uint64_t layout_bytes;
    uint64_t slack_bytes;
} mk_layout_t;

MK_API mk_store_config_t mk_store_config_default(uint64_t capacity_bytes);
MK_API mk_status_t mk_compute_layout(const mk_store_config_t * cfg, mk_layout_t * out_layout);

/* ================================================================ Host Model Provider */
/* Return 0 on success, non-zero on failure.
 * - tokenize: write up to max_ids into out_ids; always set *out_n_ids to full token count.
 *   If out_ids == NULL or max_ids < *out_n_ids, caller retries with larger buffer.
 * - detokenize: write UTF-8 text (NUL-terminated) into out_buf; set *out_len to byte length (excl. NUL).
 *   If out_buf == NULL or buf_cap <= *out_len, caller retries with larger buffer.
 * - embed: write row-major float32 [n_texts * dim] into out_vecs (truncated & L2-normalized to dim;
 *   when dim <= 0, full embedding dim is written if known).
 * - rerank: write P(yes) in [0, 1] into out_scores[0..n_docs-1].
 */
typedef int (*mk_tokenize_fn)(
    void * user_data,
    const char * text,
    int32_t * out_ids,
    size_t max_ids,
    size_t * out_n_ids
);

typedef int (*mk_detokenize_fn)(
    void * user_data,
    const int32_t * ids,
    size_t n_ids,
    char * out_buf,
    size_t buf_cap,
    size_t * out_len
);

typedef int (*mk_embed_fn)(
    void * user_data,
    const char * const * texts,
    size_t n_texts,
    bool is_query,
    int32_t dim,
    float * out_vecs
);

typedef int (*mk_rerank_fn)(
    void * user_data,
    const char * query,
    const char * const * docs,
    size_t n_docs,
    const char * instruction,
    float * out_scores
);

typedef struct mk_model_provider {
    void * user_data;
    /* Option A: Host callbacks (host runs its own models, CUDA context, and scheduler). */
    mk_tokenize_fn   tokenize;
    mk_detokenize_fn detokenize;
    mk_embed_fn      embed;
    mk_rerank_fn     rerank;
    /* Option B: Borrowed llama_model* pointers (shares host weights & CUDA context; host owns lifetime). */
    void * borrowed_embed_llama_model;
    void * borrowed_rerank_llama_model;
    /* Option C: Built-in llama.cpp GGUF paths (libmemkernel loads & owns models). */
    const char * embed_gguf_path;
    const char * rerank_gguf_path;
    int32_t n_gpu_layers;       /* 999 = full GPU, 0 = pure CPU (AVX2) */
    int32_t rerank_chunk_size;  /* default 8 */
    int32_t n_threads;          /* 0 = auto */
    bool    flash_attn;         /* default true */
} mk_model_provider_t;

MK_API mk_model_provider_t mk_model_provider_default(void);

/* ================================================================ Opaque Store Handle */
typedef struct mk_store mk_store_t;

MK_API mk_status_t mk_store_create(
    const mk_store_config_t * cfg,
    const mk_model_provider_t * provider,
    mk_store_t ** out_store
);

MK_API mk_status_t mk_store_from_file(
    const char * npz_path,
    const mk_model_provider_t * provider,
    const mk_store_config_t * overrides, /* optional (NULL = use layout & defaults from file) */
    mk_store_t ** out_store
);

MK_API void mk_store_destroy(mk_store_t * store);

/* Persistence (.npz fully compatible with Python numpy savez_compressed/load) */
MK_API mk_status_t mk_store_save(const mk_store_t * store, const char * npz_path);
MK_API mk_status_t mk_store_load(mk_store_t * store, const char * npz_path);

/* Inspection & Integrity */
MK_API mk_status_t mk_store_get_layout(const mk_store_t * store, mk_layout_t * out_layout);
MK_API mk_status_t mk_store_verify_invariants(const mk_store_t * store);
MK_API double      mk_store_pressure(const mk_store_t * store);
MK_API mk_status_t mk_store_snapshot_hash(const mk_store_t * store, char out_hex[65]);
MK_API mk_status_t mk_store_usage_json(const mk_store_t * store, char ** out_json);

/* ================================================================ Write Primitives */
typedef struct mk_write_options {
    mk_item_kind_t  kind;
    mk_item_src_t   src;
    mk_item_owner_t owner;
    mk_item_tier_t  tier;
    const char * const * entities;
    size_t          n_entities;
    uint16_t        parent_event; /* MK_NONE16 if none */
    uint8_t         flags;
    bool            index_vec;
} mk_write_options_t;

MK_API mk_write_options_t mk_write_options_default(void);

MK_API mk_status_t mk_store_advance_day(mk_store_t * store, int32_t day);

MK_API mk_status_t mk_store_write_item(
    mk_store_t * store,
    const char * text,
    const mk_write_options_t * opts,
    uint16_t * out_item_id
);

MK_API mk_status_t mk_store_supersede_items(
    mk_store_t * store,
    const uint16_t * target_ids,
    size_t n_targets,
    const char * new_text,
    const mk_write_options_t * opts,
    bool is_merge,
    uint16_t * out_item_id
);

MK_API mk_status_t mk_store_delete_item(mk_store_t * store, uint16_t item_id, bool * out_deleted);
MK_API mk_status_t mk_store_write_style_focus(mk_store_t * store, const char * text, uint16_t * out_item_id);
MK_API mk_status_t mk_store_read_item_text(const mk_store_t * store, uint16_t item_id, char ** out_text);

/* ================================================================ Read & Prompt Assembly */
typedef struct mk_read_options {
    bool    record_hits;
    double  tau_rel;        /* < 0 -> use store config default */
    int32_t token_budget;   /* <= 0 -> use store config default */
    int32_t max_items;      /* <= 0 -> unlimited */
    int32_t use_reranker;   /* < 0 -> store config default, 0 = false, 1 = true */
    int32_t use_one_hop;    /* < 0 -> store config default, 0 = false, 1 = true */
    bool    include_history;
    bool    include_src_a;
} mk_read_options_t;

MK_API mk_read_options_t mk_read_options_default(void);

typedef struct mk_read_hit {
    uint16_t        item_id;
    char *          text;
    mk_item_kind_t  kind;
    mk_item_src_t   src;
    mk_item_owner_t owner;
    mk_item_tier_t  tier;
    int32_t         day;
    uint32_t        created;
    int32_t         n_tokens;
    double          dense_score;
    double          sparse_score;
    double          hop_score;
    double          coarse_score;
    double          rerank_score;
    char **         entities;
    size_t          n_entities;
    bool            is_history;
    int32_t         superseded_day;
} mk_read_hit_t;

typedef struct mk_read_result {
    mk_read_hit_t * hits;
    size_t          n_hits;
    uint16_t *      selected_iids;
    size_t          n_selected;
    int32_t         used_tokens;
    char *          profile_block;
    char *          recalled_block;
    bool            cache_hit;      /* true when mk_session_recall served directly from prefetch cache */
} mk_read_result_t;

MK_API mk_status_t mk_store_read(
    mk_store_t * store,
    const char * query,
    const mk_read_options_t * opts,
    int32_t profile_max_user,
    int32_t profile_max_ai,
    mk_read_result_t * out_result
);

MK_API void mk_read_result_free(mk_read_result_t * result);

MK_API mk_status_t mk_store_format_profile(
    const mk_store_t * store,
    int32_t max_user_items,
    int32_t max_ai_items,
    char ** out_profile_block
);

/* Free heap strings returned by mk_store_usage_json / mk_store_read_item_text / mk_store_format_profile */
MK_API void mk_string_free(char * s);

/* ================================================================ Stage 3: LLM, Ops & Async Session */
typedef struct mk_llm_config {
    const char * provider;
    const char * base_url;
    const char * model;
    const char * api_key;           /* NULL/empty -> read from api_key_env / .env */
    const char * api_key_env;
    const char * reasoning_effort;  /* NULL -> omitted */
    const char * json_schema_mode;  /* "strict" | "json_object" | "prompt" */
    const char * user_agent;
    const char * cache_dir;         /* NULL/empty -> disable disk cache */
    const char * audit_path;        /* NULL/empty -> disable audit log */
    const char * default_session_id;
    const char * usage_url;
    double       timeout_s;
    int32_t      max_retries;
    double       min_interval_s;
    bool         use_cache;
    bool         enforce_go_billing;
} mk_llm_config_t;

typedef struct mk_ops_config {
    int32_t      evict_chunk;
    int32_t      k_ctx;
    bool         include_core_in_ctx;
    int32_t      extract_max_tokens;
    bool         tool_extract_enabled;
    int32_t      tool_extract_max_tokens;
    bool         tool_fallback_raw;
    bool         sleep_enabled;
    int32_t      sleep_max_clusters;
    int32_t      sleep_max_tokens;
    bool         update_style_focus;
    bool         provenance_check;
    bool         provenance_fallback_episodic;
    const char * model;             /* NULL -> use llm_config.model */
} mk_ops_config_t;

typedef struct mk_session_config {
    const char * model;
    const char * persona_prompt;
    const char * caller_system;
    const char * session_id;
    int32_t      window_k;
    int32_t      profile_max_user;
    int32_t      profile_max_ai;
    int32_t      max_recalled_items;
    int32_t      read_token_budget;
    int32_t      reply_max_tokens;
    double       reply_temperature;
    int32_t      full_context_max_tool_chars;
    bool         auto_sleep_enabled;
    int32_t      auto_sleep_min_turns;
    double       auto_sleep_pressure;
    double       auto_sleep_idle_seconds;
    const char * reply_reasoning_effort; /* NULL -> inherit llm_config.reasoning_effort */
} mk_session_config_t;

MK_API mk_llm_config_t     mk_llm_config_default(void);
MK_API mk_ops_config_t     mk_ops_config_default(void);
MK_API mk_session_config_t mk_session_config_default(void);

typedef struct mk_session mk_session_t;

MK_API mk_status_t mk_session_create(
    const mk_store_config_t * store_cfg,
    const mk_model_provider_t * provider,
    const mk_llm_config_t * llm_cfg,
    const mk_ops_config_t * ops_cfg,
    const mk_session_config_t * session_cfg,
    mk_session_t ** out_session
);

MK_API void mk_session_destroy(mk_session_t * session);

/* Non-blocking read path (never waits on background write/sleep queue). */
MK_API mk_status_t mk_session_recall(
    mk_session_t * session,
    const char * query,
    bool record_hits,
    int32_t max_items,      /* <= 0 -> session config default */
    int32_t token_budget,   /* <= 0 -> session config default */
    mk_read_result_t * out_result
);

/* Non-blocking background write enqueue (returns immediately; worker executes extraction/sleep in FIFO order). */
MK_API mk_status_t mk_session_ingest_turn(
    mk_session_t * session,
    const char * user_text,
    const char * assistant_text,
    const char * tool_text,
    int32_t day,            /* <= 0 -> keep current day */
    bool sleep_on_day_change
);

/* ================================================================ Stage 4: Real-Time Voice / GPU Control */
typedef enum mk_gpu_priority {
    MK_GPU_PRIO_LOW    = -1, /* Background CUDA stream priority (yields to host TTS/ASR/LLM) */
    MK_GPU_PRIO_NORMAL =  0, /* Default CUDA stream priority */
    MK_GPU_PRIO_HIGH   =  1  /* Elevated CUDA stream priority */
} mk_gpu_priority_t;

/* Non-blocking speculative prefetch on partial ASR text (latest-wins coalescing).
 * When mk_session_recall() receives the exact same normalized text, it returns the cached
 * result immediately without re-running embed/rerank. */
MK_API mk_status_t mk_session_prefetch(
    mk_session_t * session,
    const char * partial_text,
    int32_t max_items,      /* <= 0 -> session config default */
    int32_t token_budget    /* <= 0 -> session config default */
);

/* Wait until any pending or in-flight prefetch finishes. */
MK_API mk_status_t mk_session_wait_prefetch(mk_session_t * session);

/* Pause GPU/rerank work so host can reclaim the GPU immediately.
 * Rerank executes in <= 8-doc chunks and checks pause between chunks; mk_session_pause()
 * returns as soon as the currently running chunk (if any) yields the GPU. */
MK_API mk_status_t mk_session_pause(mk_session_t * session);
MK_API mk_status_t mk_session_resume(mk_session_t * session);
MK_API bool        mk_session_is_paused(const mk_session_t * session);

/* Configure GPU stream priority (no-op on CPU-only builds) and CPU thread affinity. */
MK_API mk_status_t mk_session_set_gpu_priority(mk_session_t * session, mk_gpu_priority_t priority);
MK_API mk_status_t mk_session_set_cpu_affinity(
    mk_session_t * session,
    const int32_t * cpus,
    size_t n_cpus,
    int32_t n_threads       /* <= 0 -> match n_cpus or auto */
);

/* Wait until all queued background writes & sleeps finish. */
MK_API mk_status_t mk_session_drain(mk_session_t * session);
MK_API size_t      mk_session_pending_queue(const mk_session_t * session);

/* Read-only session inspection (thread-safe store queries). */
MK_API double      mk_session_pressure(const mk_session_t * session);
MK_API mk_status_t mk_session_verify_invariants(const mk_session_t * session);

/* Snapshot of live recent turns held in MemKernel's sliding window plus any evicted
 * turns that have not yet finished committing into the persistent Store. Turns awaiting a
 * commit are never dropped; turns whose commit failed stay visible until a later commit
 * succeeds, up to max(window_k + 2 * evict_chunk, 16) live turns in total.
 * Preserves U / A / T channel separation (`user`, `assistant`, `tool` are always
 * non-NULL NUL-terminated UTF-8 strings; empty when unused). Free with mk_recent_turns_free(). */
typedef struct mk_recent_turn {
    int32_t day;
    char *  user;
    char *  assistant;
    char *  tool;
} mk_recent_turn_t;

MK_API mk_status_t mk_session_get_recent_turns(
    const mk_session_t * session,
    mk_recent_turn_t ** out_turns,
    size_t * out_n_turns
);
MK_API void mk_recent_turns_free(mk_recent_turn_t * turns, size_t n_turns);

/* Flush pending writes without advancing the day or triggering sleep consolidation.
 * When include_window is true, the recent turn window is also moved into the flush batch.
 * Blocks until the flush job completes on the background worker. */
MK_API mk_status_t mk_session_flush(mk_session_t * session, bool include_window);

/* Background write-error observability. */
MK_API uint64_t    mk_session_write_error_count(const mk_session_t * session);
MK_API mk_status_t mk_session_last_write_error(const mk_session_t * session, char ** out_msg);

MK_API mk_status_t mk_session_advance_day(mk_session_t * session, int32_t next_day, bool consolidate);
MK_API mk_status_t mk_session_sleep_now(mk_session_t * session, bool advance_day_after, bool flush_window);
MK_API mk_status_t mk_session_end_day(mk_session_t * session, int32_t next_day);
MK_API mk_status_t mk_session_end_session(mk_session_t * session);
MK_API mk_status_t mk_session_save(mk_session_t * session, const char * npz_path);
MK_API mk_status_t mk_session_load(mk_session_t * session, const char * npz_path);
MK_API mk_status_t mk_session_snapshot_hash(mk_session_t * session, char out_hex[65]);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* MEMKERNEL_H */
