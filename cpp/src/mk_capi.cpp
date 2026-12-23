#include "memkernel.h"
#include "mk_llm.hpp"
#include "mk_ops.hpp"
#include "mk_session.hpp"
#include "mk_store.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct mk_store {
    std::shared_ptr<mk::Store> impl;
};

struct mk_session {
    std::unique_ptr<mk::Session> impl;
};

namespace {

thread_local std::string g_last_error;

void set_error(const std::string & msg) {
    g_last_error = msg;
}

void clear_error() {
    g_last_error.clear();
}

char * dup_cstr(const std::string & s) {
    char * p = static_cast<char *>(std::malloc(s.size() + 1));
    if (!p) return nullptr;
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

mk_status_t translate_exception(const std::exception & e) {
    set_error(e.what());
    if (dynamic_cast<const mk::BillingViolationError *>(&e)) return MK_ERR_BILLING;
    if (dynamic_cast<const mk::LLMRequestError *>(&e))       return MK_ERR_LLM;
    if (dynamic_cast<const mk::InvariantError *>(&e))        return MK_ERR_INVARIANT;
    if (dynamic_cast<const mk::SourceLockError *>(&e))       return MK_ERR_SOURCE_LOCK;
    if (dynamic_cast<const mk::WriteRejectedError *>(&e))    return MK_ERR_WRITE_REJECTED;
    if (dynamic_cast<const mk::TxBudgetError *>(&e))         return MK_ERR_TX_BUDGET;
    if (dynamic_cast<const std::invalid_argument *>(&e))     return MK_ERR_INVALID_ARG;
    return MK_ERR_INTERNAL;
}

mk::StoreConfig from_c_config(const mk_store_config_t * c) {
    if (!c) return mk::StoreConfig{};
    mk::StoreConfig out;
    out.capacity_bytes = c->capacity_bytes;
    out.page_tokens = c->page_tokens;
    out.dim = c->dim;
    out.tx_bytes = c->tx_bytes;
    out.index_mult = c->index_mult;
    out.ent_mult = c->ent_mult;
    out.edge_mult = c->edge_mult;
    out.item_mult = c->item_mult;
    out.low_water_online = c->low_water_online;
    out.low_water_sleep = c->low_water_sleep;
    out.low_water_archive = c->low_water_archive;
    out.archive_superseded = c->archive_superseded;
    out.history_coarse_penalty = c->history_coarse_penalty;
    out.max_entities_per_item = c->max_entities_per_item;
    out.max_name_bytes = c->max_name_bytes;
    out.theta_syn = c->theta_syn;
    out.merge_entities_by_embedding = c->merge_entities_by_embedding;
    out.tool_chunk_tokens = c->tool_chunk_tokens;
    out.tool_max_chunks = c->tool_max_chunks;
    out.style_max_tokens = c->style_max_tokens;
    out.m_dense = c->m_dense;
    out.k_cand = c->k_cand;
    out.k_one_hop_reserve = c->k_one_hop_reserve;
    out.use_one_hop = c->use_one_hop;
    out.use_reranker = c->use_reranker;
    out.use_tier_eviction = c->use_tier_eviction;
    out.tau_rel = c->tau_rel;
    out.read_token_budget = c->read_token_budget;
    out.verify_every_op = c->verify_every_op;
    return out;
}

mk_layout_t to_c_layout(const mk::StoreLayout & L) {
    mk_layout_t out{};
    out.capacity_bytes = L.capacity_bytes;
    out.page_tokens = L.page_tokens;
    out.page_bytes = L.page_bytes;
    out.dim = L.dim;
    out.index_entry_bytes = L.index_entry_bytes;
    out.P = L.P;
    out.I = L.I;
    out.M = L.M;
    out.E = L.E;
    out.G = L.G;
    out.name_arena_bytes = L.name_arena_bytes;
    out.tx_bytes = L.tx_bytes;
    out.page_pool_bytes = L.page_pool_bytes;
    out.index_bytes = L.index_bytes;
    out.item_bytes = L.item_bytes;
    out.ent_bytes = L.ent_bytes;
    out.edge_bytes = L.edge_bytes;
    out.graph_bytes = L.graph_bytes;
    out.layout_bytes = L.layout_bytes;
    out.slack_bytes = L.slack_bytes;
    return out;
}

mk::ModelProvider from_c_provider(const mk_model_provider_t * p) {
    mk::ModelProvider out;
    if (!p) return out;

    void * ud = p->user_data;
    if (p->tokenize) {
        auto fn = p->tokenize;
        out.tokenize_cb = [fn, ud](const std::string & text) -> std::vector<int32_t> {
            size_t n = 0;
            std::vector<int32_t> ids(text.size() + 16);
            int rc = fn(ud, text.c_str(), ids.data(), ids.size(), &n);
            if (rc != 0) throw std::runtime_error("host tokenize callback returned error");
            if (n > ids.size()) {
                ids.resize(n);
                rc = fn(ud, text.c_str(), ids.data(), ids.size(), &n);
                if (rc != 0) throw std::runtime_error("host tokenize callback retry failed");
            }
            ids.resize(n);
            return ids;
        };
    }

    if (p->detokenize) {
        auto fn = p->detokenize;
        out.detokenize_cb = [fn, ud](const std::vector<int32_t> & ids) -> std::string {
            size_t len = 0;
            std::vector<char> buf(ids.size() * 8 + 64);
            int rc = fn(ud, ids.data(), ids.size(), buf.data(), buf.size(), &len);
            if (rc != 0) throw std::runtime_error("host detokenize callback returned error");
            if (len + 1 > buf.size()) {
                buf.resize(len + 1);
                rc = fn(ud, ids.data(), ids.size(), buf.data(), buf.size(), &len);
                if (rc != 0) throw std::runtime_error("host detokenize callback retry failed");
            }
            return std::string(buf.data(), len);
        };
    }

    if (p->embed) {
        auto fn = p->embed;
        out.embed_cb = [fn, ud](const std::vector<std::string> & texts, bool is_query, int32_t dim) -> std::vector<float> {
            std::vector<const char *> ptrs;
            ptrs.reserve(texts.size());
            for (const auto & s : texts) ptrs.push_back(s.c_str());
            const int32_t d = (dim > 0) ? dim : mk::kEmbedFullDim;
            std::vector<float> vecs(texts.size() * static_cast<size_t>(d), 0.0f);
            int rc = fn(ud, ptrs.data(), ptrs.size(), is_query, d, vecs.data());
            if (rc != 0) throw std::runtime_error("host embed callback returned error");
            return vecs;
        };
    } else if (p->borrowed_embed_llama_model) {
        mk::LlamaBackendConfig lc;
        lc.n_gpu_layers = p->n_gpu_layers;
        lc.n_ctx = 1024; lc.n_batch = 1024; lc.n_ubatch = 1024;
        lc.n_threads = p->n_threads; lc.n_threads_batch = p->n_threads;
        lc.flash_attn = p->flash_attn;
        out.owned_embedder = std::make_shared<mk::LlamaEmbedder>(
            static_cast<llama_model *>(p->borrowed_embed_llama_model), lc
        );
    } else if (p->embed_gguf_path && p->embed_gguf_path[0] != '\0') {
        mk::LlamaBackendConfig lc;
        lc.model_path = p->embed_gguf_path;
        lc.n_gpu_layers = p->n_gpu_layers;
        lc.n_ctx = 1024; lc.n_batch = 1024; lc.n_ubatch = 1024;
        lc.n_threads = p->n_threads; lc.n_threads_batch = p->n_threads;
        lc.flash_attn = p->flash_attn;
        out.owned_embedder = std::make_shared<mk::LlamaEmbedder>(lc);
    }

    if (p->rerank) {
        auto fn = p->rerank;
        out.rerank_cb = [fn, ud](const std::string & q, const std::vector<std::string> & docs, const std::string & ins) -> std::vector<float> {
            std::vector<const char *> ptrs;
            ptrs.reserve(docs.size());
            for (const auto & d : docs) ptrs.push_back(d.c_str());
            std::vector<float> scores(docs.size(), 0.0f);
            int rc = fn(ud, q.c_str(), ptrs.data(), ptrs.size(), ins.c_str(), scores.data());
            if (rc != 0) throw std::runtime_error("host rerank callback returned error");
            return scores;
        };
    } else if (p->borrowed_rerank_llama_model) {
        mk::LlamaBackendConfig lc;
        lc.n_gpu_layers = p->n_gpu_layers;
        lc.chunk_size = p->rerank_chunk_size > 0 ? p->rerank_chunk_size : 8;
        int32_t n_ctx = lc.chunk_size <= 8 ? 2048 : (lc.chunk_size <= 32 ? 3072 : 4096);
        lc.n_ctx = n_ctx; lc.n_batch = n_ctx; lc.n_ubatch = n_ctx;
        lc.n_threads = p->n_threads; lc.n_threads_batch = p->n_threads;
        lc.flash_attn = p->flash_attn;
        out.owned_reranker = std::make_shared<mk::LlamaReranker>(
            static_cast<llama_model *>(p->borrowed_rerank_llama_model), lc
        );
    } else if (p->rerank_gguf_path && p->rerank_gguf_path[0] != '\0') {
        mk::LlamaBackendConfig lc;
        lc.model_path = p->rerank_gguf_path;
        lc.n_gpu_layers = p->n_gpu_layers;
        lc.chunk_size = p->rerank_chunk_size > 0 ? p->rerank_chunk_size : 8;
        int32_t n_ctx = lc.chunk_size <= 8 ? 2048 : (lc.chunk_size <= 32 ? 3072 : 4096);
        lc.n_ctx = n_ctx; lc.n_batch = n_ctx; lc.n_ubatch = n_ctx;
        lc.n_threads = p->n_threads; lc.n_threads_batch = p->n_threads;
        lc.flash_attn = p->flash_attn;
        out.owned_reranker = std::make_shared<mk::LlamaReranker>(lc);
    }

    return out;
}

}  // namespace

extern "C" {

const char * mk_last_error(void) {
    return g_last_error.c_str();
}

mk_store_config_t mk_store_config_default(uint64_t capacity_bytes) {
    mk::StoreConfig d;
    if (capacity_bytes > 0) d.capacity_bytes = capacity_bytes;
    mk_store_config_t c{};
    c.capacity_bytes = d.capacity_bytes;
    c.page_tokens = d.page_tokens;
    c.dim = d.dim;
    c.tx_bytes = 0;
    c.index_mult = d.index_mult;
    c.ent_mult = d.ent_mult;
    c.edge_mult = d.edge_mult;
    c.item_mult = d.item_mult;
    c.low_water_online = d.low_water_online;
    c.low_water_sleep = d.low_water_sleep;
    c.low_water_archive = d.low_water_archive;
    c.archive_superseded = d.archive_superseded;
    c.history_coarse_penalty = d.history_coarse_penalty;
    c.max_entities_per_item = d.max_entities_per_item;
    c.max_name_bytes = d.max_name_bytes;
    c.theta_syn = d.theta_syn;
    c.merge_entities_by_embedding = d.merge_entities_by_embedding;
    c.tool_chunk_tokens = d.tool_chunk_tokens;
    c.tool_max_chunks = d.tool_max_chunks;
    c.style_max_tokens = d.style_max_tokens;
    c.m_dense = d.m_dense;
    c.k_cand = d.k_cand;
    c.k_one_hop_reserve = d.k_one_hop_reserve;
    c.use_one_hop = d.use_one_hop;
    c.use_reranker = d.use_reranker;
    c.use_tier_eviction = d.use_tier_eviction;
    c.tau_rel = d.tau_rel;
    c.read_token_budget = d.read_token_budget;
    c.verify_every_op = d.verify_every_op;
    return c;
}

mk_status_t mk_compute_layout(const mk_store_config_t * cfg, mk_layout_t * out_layout) {
    if (!cfg || !out_layout) { set_error("null pointer argument"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        *out_layout = to_c_layout(mk::compute_layout(from_c_config(cfg)));
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_model_provider_t mk_model_provider_default(void) {
    mk_model_provider_t p{};
    p.n_gpu_layers = 999;
    p.rerank_chunk_size = 8;
    p.n_threads = 0;
    p.flash_attn = true;
    return p;
}

mk_status_t mk_store_create(
    const mk_store_config_t * cfg,
    const mk_model_provider_t * provider,
    mk_store_t ** out_store
) {
    if (!out_store) { set_error("out_store is null"); return MK_ERR_INVALID_ARG; }
    *out_store = nullptr;
    try {
        clear_error();
        auto handle = std::make_unique<mk_store>();
        handle->impl = std::make_shared<mk::Store>(from_c_config(cfg), from_c_provider(provider));
        *out_store = handle.release();
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_store_from_file(
    const char * npz_path,
    const mk_model_provider_t * provider,
    const mk_store_config_t * overrides,
    mk_store_t ** out_store
) {
    if (!npz_path || !out_store) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    *out_store = nullptr;
    try {
        clear_error();
        auto handle = std::make_unique<mk_store>();
        std::optional<mk::StoreConfig> ov = overrides ? std::optional<mk::StoreConfig>(from_c_config(overrides)) : std::nullopt;
        handle->impl = std::shared_ptr<mk::Store>(mk::Store::from_file(npz_path, from_c_provider(provider), ov).release());
        *out_store = handle.release();
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

void mk_store_destroy(mk_store_t * store) {
    delete store;
}

mk_status_t mk_store_save(const mk_store_t * store, const char * npz_path) {
    if (!store || !store->impl || !npz_path) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        store->impl->save(npz_path);
        return MK_OK;
    } catch (const std::exception & e) {
        set_error(e.what());
        return MK_ERR_IO;
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_store_load(mk_store_t * store, const char * npz_path) {
    if (!store || !store->impl || !npz_path) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        store->impl->load(npz_path);
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_store_get_layout(const mk_store_t * store, mk_layout_t * out_layout) {
    if (!store || !store->impl || !out_layout) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    *out_layout = to_c_layout(store->impl->layout());
    return MK_OK;
}

mk_status_t mk_store_verify_invariants(const mk_store_t * store) {
    if (!store || !store->impl) { set_error("null store"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        store->impl->verify_invariants();
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

double mk_store_pressure(const mk_store_t * store) {
    if (!store || !store->impl) return 0.0;
    try { return store->impl->pressure(); } catch (...) { return 0.0; }
}

mk_status_t mk_store_snapshot_hash(const mk_store_t * store, char out_hex[65]) {
    if (!store || !store->impl || !out_hex) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        std::string h = store->impl->snapshot_hash();
        std::memcpy(out_hex, h.data(), 64);
        out_hex[64] = '\0';
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_store_usage_json(const mk_store_t * store, char ** out_json) {
    if (!store || !store->impl || !out_json) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    *out_json = nullptr;
    try {
        clear_error();
        *out_json = dup_cstr(store->impl->usage_json());
        return *out_json ? MK_OK : MK_ERR_INTERNAL;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_write_options_t mk_write_options_default(void) {
    mk_write_options_t o{};
    o.kind = MK_KIND_FACT;
    o.src = MK_SRC_U;
    o.owner = MK_OWNER_USER;
    o.tier = MK_TIER_DURABLE;
    o.entities = nullptr;
    o.n_entities = 0;
    o.parent_event = MK_NONE16;
    o.flags = 0;
    o.index_vec = true;
    return o;
}

mk_status_t mk_store_advance_day(mk_store_t * store, int32_t day) {
    if (!store || !store->impl) { set_error("null store"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        store->impl->advance_day(day > 0 ? std::optional<int32_t>(day) : std::nullopt);
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_store_write_item(
    mk_store_t * store,
    const char * text,
    const mk_write_options_t * opts,
    uint16_t * out_item_id
) {
    if (!store || !store->impl || !text) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        mk_write_options_t o = opts ? *opts : mk_write_options_default();
        std::vector<std::string> ents;
        for (size_t i = 0; i < o.n_entities; ++i) {
            if (o.entities && o.entities[i]) ents.emplace_back(o.entities[i]);
        }
        uint16_t iid = store->impl->write_item(
            text,
            static_cast<mk::ItemKind>(o.kind),
            static_cast<mk::ItemSrc>(o.src),
            static_cast<mk::ItemOwner>(o.owner),
            static_cast<mk::ItemTier>(o.tier),
            ents, o.parent_event, o.flags, o.index_vec
        );
        if (out_item_id) *out_item_id = iid;
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_store_supersede_items(
    mk_store_t * store,
    const uint16_t * target_ids,
    size_t n_targets,
    const char * new_text,
    const mk_write_options_t * opts,
    bool is_merge,
    uint16_t * out_item_id
) {
    if (!store || !store->impl || !new_text) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        mk_write_options_t o = opts ? *opts : mk_write_options_default();
        std::vector<uint16_t> tids(target_ids, target_ids ? (target_ids + n_targets) : nullptr);
        std::vector<std::string> ents;
        for (size_t i = 0; i < o.n_entities; ++i) {
            if (o.entities && o.entities[i]) ents.emplace_back(o.entities[i]);
        }
        uint16_t iid = store->impl->supersede_items(
            tids, new_text,
            static_cast<mk::ItemSrc>(o.src),
            static_cast<mk::ItemOwner>(o.owner),
            static_cast<mk::ItemTier>(o.tier),
            ents,
            static_cast<mk::ItemKind>(o.kind),
            is_merge
        );
        if (out_item_id) *out_item_id = iid;
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_store_delete_item(mk_store_t * store, uint16_t item_id, bool * out_deleted) {
    if (!store || !store->impl) { set_error("null store"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        bool del = store->impl->delete_item(item_id);
        if (out_deleted) *out_deleted = del;
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_store_write_style_focus(mk_store_t * store, const char * text, uint16_t * out_item_id) {
    if (!store || !store->impl || !text) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        uint16_t iid = store->impl->write_style_focus(text);
        if (out_item_id) *out_item_id = iid;
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_store_read_item_text(const mk_store_t * store, uint16_t item_id, char ** out_text) {
    if (!store || !store->impl || !out_text) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    *out_text = nullptr;
    try {
        clear_error();
        *out_text = dup_cstr(store->impl->read_item_text(item_id));
        return *out_text ? MK_OK : MK_ERR_INTERNAL;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_read_options_t mk_read_options_default(void) {
    mk_read_options_t o{};
    o.record_hits = true;
    o.tau_rel = -1.0;
    o.token_budget = 0;
    o.max_items = 0;
    o.use_reranker = -1;
    o.use_one_hop = -1;
    o.include_history = true;
    o.include_src_a = true;
    return o;
}

mk_status_t mk_store_read(
    mk_store_t * store,
    const char * query,
    const mk_read_options_t * opts,
    int32_t profile_max_user,
    int32_t profile_max_ai,
    mk_read_result_t * out_result
) {
    if (!store || !store->impl || !query || !out_result) {
        set_error("null argument");
        return MK_ERR_INVALID_ARG;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    try {
        clear_error();
        mk::ReadOptions ro;
        if (opts) {
            ro.record_hits = opts->record_hits;
            if (opts->tau_rel >= 0.0) ro.tau_rel = opts->tau_rel;
            if (opts->token_budget > 0) ro.token_budget = opts->token_budget;
            if (opts->max_items > 0) ro.max_items = opts->max_items;
            if (opts->use_reranker >= 0) ro.use_reranker = (opts->use_reranker != 0);
            if (opts->use_one_hop >= 0) ro.use_one_hop = (opts->use_one_hop != 0);
            ro.include_history = opts->include_history;
            ro.include_src_a = opts->include_src_a;
        }
        auto res = store->impl->read(query, ro);
        auto prof = store->impl->build_profile_sections(profile_max_user, profile_max_ai);

        out_result->used_tokens = res.used_tokens;
        out_result->profile_block = dup_cstr(mk::format_profile_block(prof));
        out_result->recalled_block = dup_cstr(mk::format_recalled_block(res.hits));

        if (!res.selected_iids.empty()) {
            out_result->n_selected = res.selected_iids.size();
            out_result->selected_iids = static_cast<uint16_t *>(std::malloc(res.selected_iids.size() * sizeof(uint16_t)));
            std::memcpy(out_result->selected_iids, res.selected_iids.data(), res.selected_iids.size() * sizeof(uint16_t));
        }
        if (!res.hits.empty()) {
            out_result->n_hits = res.hits.size();
            out_result->hits = static_cast<mk_read_hit_t *>(std::calloc(res.hits.size(), sizeof(mk_read_hit_t)));
            for (size_t i = 0; i < res.hits.size(); ++i) {
                const auto & h = res.hits[i];
                auto & dst = out_result->hits[i];
                dst.item_id = h.item_id;
                dst.text = dup_cstr(h.text);
                dst.kind = static_cast<mk_item_kind_t>(h.kind);
                dst.src = static_cast<mk_item_src_t>(h.src);
                dst.owner = static_cast<mk_item_owner_t>(h.owner);
                dst.tier = static_cast<mk_item_tier_t>(h.tier);
                dst.day = h.day;
                dst.created = h.created;
                dst.n_tokens = h.n_tokens;
                dst.dense_score = h.dense_score;
                dst.sparse_score = h.sparse_score;
                dst.hop_score = h.hop_score;
                dst.coarse_score = h.coarse_score;
                dst.rerank_score = h.rerank_score;
                dst.is_history = h.is_history;
                dst.superseded_day = h.superseded_day;
                if (!h.entities.empty()) {
                    dst.n_entities = h.entities.size();
                    dst.entities = static_cast<char **>(std::calloc(h.entities.size(), sizeof(char *)));
                    for (size_t e = 0; e < h.entities.size(); ++e) {
                        dst.entities[e] = dup_cstr(h.entities[e]);
                    }
                }
            }
        }
        return MK_OK;
    } catch (const std::exception & e) {
        mk_read_result_free(out_result);
        return translate_exception(e);
    } catch (...) {
        mk_read_result_free(out_result);
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

void mk_read_result_free(mk_read_result_t * result) {
    if (!result) return;
    if (result->hits) {
        for (size_t i = 0; i < result->n_hits; ++i) {
            std::free(result->hits[i].text);
            if (result->hits[i].entities) {
                for (size_t e = 0; e < result->hits[i].n_entities; ++e) {
                    std::free(result->hits[i].entities[e]);
                }
                std::free(result->hits[i].entities);
            }
        }
        std::free(result->hits);
    }
    std::free(result->selected_iids);
    std::free(result->profile_block);
    std::free(result->recalled_block);
    std::memset(result, 0, sizeof(*result));
}

mk_status_t mk_store_format_profile(
    const mk_store_t * store,
    int32_t max_user_items,
    int32_t max_ai_items,
    char ** out_profile_block
) {
    if (!store || !store->impl || !out_profile_block) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    *out_profile_block = nullptr;
    try {
        clear_error();
        auto prof = store->impl->build_profile_sections(max_user_items, max_ai_items);
        *out_profile_block = dup_cstr(mk::format_profile_block(prof));
        return *out_profile_block ? MK_OK : MK_ERR_INTERNAL;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

void mk_string_free(char * s) {
    std::free(s);
}

/* ================================================================ Stage 3 C API */
mk_llm_config_t mk_llm_config_default(void) {
    mk_llm_config_t c{};
    c.provider = "openai_compatible";
    c.base_url = "https://api.openai.com/v1";
    c.model = "deepseek-flash";
    c.api_key = nullptr;
    c.api_key_env = "OPENAI_API_KEY";
    c.reasoning_effort = nullptr;
    c.json_schema_mode = "strict";
    c.user_agent = "memkernel/1.0";
    c.cache_dir = ".memkernel_cache/llm";
    c.audit_path = ".memkernel_cache/llm_audit.jsonl";
    c.default_session_id = "memkernel-default";
    c.usage_url = nullptr;
    c.timeout_s = 90.0;
    c.max_retries = 4;
    c.min_interval_s = 0.02;
    c.use_cache = false;
    c.enforce_go_billing = false;
    return c;
}

mk_ops_config_t mk_ops_config_default(void) {
    mk_ops_config_t c{};
    c.evict_chunk = 6;
    c.k_ctx = 28;
    c.include_core_in_ctx = true;
    c.extract_max_tokens = 1024;
    c.tool_extract_enabled = true;
    c.tool_extract_max_tokens = 512;
    c.tool_fallback_raw = true;
    c.sleep_enabled = true;
    c.sleep_max_clusters = 12;
    c.sleep_max_tokens = 768;
    c.update_style_focus = true;
    c.provenance_check = true;
    c.provenance_fallback_episodic = true;
    c.model = nullptr;
    return c;
}

mk_session_config_t mk_session_config_default(void) {
    mk_session_config_t c{};
    c.model = nullptr;
    c.persona_prompt = mk::kDefaultPersonaPrompt;
    c.caller_system = "";
    c.session_id = "memkernel-session";
    c.window_k = 4;
    c.profile_max_user = 12;
    c.profile_max_ai = 6;
    c.max_recalled_items = 12;
    c.read_token_budget = 512;
    c.reply_max_tokens = 512;
    c.reply_temperature = 0.0;
    c.full_context_max_tool_chars = 1800;
    c.auto_sleep_enabled = true;
    c.auto_sleep_min_turns = 40;
    c.auto_sleep_pressure = 0.85;
    c.auto_sleep_idle_seconds = 0.0;
    c.reply_reasoning_effort = nullptr;
    return c;
}

mk_status_t mk_session_create(
    const mk_store_config_t * store_cfg,
    const mk_model_provider_t * provider,
    const mk_llm_config_t * llm_cfg,
    const mk_ops_config_t * ops_cfg,
    const mk_session_config_t * session_cfg,
    mk_session_t ** out_session
) {
    if (!out_session) { set_error("out_session is null"); return MK_ERR_INVALID_ARG; }
    *out_session = nullptr;
    try {
        clear_error();
        auto store = std::make_shared<mk::Store>(from_c_config(store_cfg), from_c_provider(provider));

        mk::LLMConfig lc;
        if (llm_cfg) {
            if (llm_cfg->provider) lc.provider = llm_cfg->provider;
            if (llm_cfg->base_url) lc.base_url = llm_cfg->base_url;
            if (llm_cfg->model) lc.model = llm_cfg->model;
            if (llm_cfg->api_key) lc.api_key = llm_cfg->api_key;
            if (llm_cfg->api_key_env) lc.api_key_env = llm_cfg->api_key_env;
            if (llm_cfg->reasoning_effort && llm_cfg->reasoning_effort[0]) lc.reasoning_effort = llm_cfg->reasoning_effort;
            if (llm_cfg->json_schema_mode) lc.json_schema_mode = llm_cfg->json_schema_mode;
            if (llm_cfg->user_agent) lc.user_agent = llm_cfg->user_agent;
            lc.cache_dir = llm_cfg->cache_dir ? llm_cfg->cache_dir : "";
            lc.audit_path = llm_cfg->audit_path ? llm_cfg->audit_path : "";
            if (llm_cfg->default_session_id) lc.default_session_id = llm_cfg->default_session_id;
            if (llm_cfg->usage_url) lc.usage_url = llm_cfg->usage_url;
            lc.timeout_s = llm_cfg->timeout_s;
            lc.max_retries = llm_cfg->max_retries;
            lc.min_interval_s = llm_cfg->min_interval_s;
            lc.use_cache = llm_cfg->use_cache;
            lc.enforce_go_billing = llm_cfg->enforce_go_billing;
        }
        auto llm = std::make_shared<mk::LLMClient>(lc);

        mk::OpsConfig oc;
        if (ops_cfg) {
            oc.evict_chunk = ops_cfg->evict_chunk;
            oc.k_ctx = ops_cfg->k_ctx;
            oc.include_core_in_ctx = ops_cfg->include_core_in_ctx;
            oc.extract_max_tokens = ops_cfg->extract_max_tokens;
            oc.tool_extract_enabled = ops_cfg->tool_extract_enabled;
            oc.tool_extract_max_tokens = ops_cfg->tool_extract_max_tokens;
            oc.tool_fallback_raw = ops_cfg->tool_fallback_raw;
            oc.sleep_enabled = ops_cfg->sleep_enabled;
            oc.sleep_max_clusters = ops_cfg->sleep_max_clusters;
            oc.sleep_max_tokens = ops_cfg->sleep_max_tokens;
            oc.update_style_focus = ops_cfg->update_style_focus;
            oc.provenance_check = ops_cfg->provenance_check;
            oc.provenance_fallback_episodic = ops_cfg->provenance_fallback_episodic;
            if (ops_cfg->model) oc.model = ops_cfg->model;
        }

        mk::SessionConfig sc;
        if (session_cfg) {
            if (session_cfg->model) sc.model = session_cfg->model;
            if (session_cfg->persona_prompt) sc.persona_prompt = session_cfg->persona_prompt;
            if (session_cfg->caller_system) sc.caller_system = session_cfg->caller_system;
            if (session_cfg->session_id) sc.session_id = session_cfg->session_id;
            sc.window_k = session_cfg->window_k;
            sc.profile_max_user = session_cfg->profile_max_user;
            sc.profile_max_ai = session_cfg->profile_max_ai;
            sc.max_recalled_items = session_cfg->max_recalled_items;
            sc.read_token_budget = session_cfg->read_token_budget;
            sc.reply_max_tokens = session_cfg->reply_max_tokens;
            sc.reply_temperature = session_cfg->reply_temperature;
            sc.full_context_max_tool_chars = session_cfg->full_context_max_tool_chars;
            sc.auto_sleep_enabled = session_cfg->auto_sleep_enabled;
            sc.auto_sleep_min_turns = session_cfg->auto_sleep_min_turns;
            sc.auto_sleep_pressure = session_cfg->auto_sleep_pressure;
            sc.auto_sleep_idle_seconds = session_cfg->auto_sleep_idle_seconds;
            if (session_cfg->reply_reasoning_effort && session_cfg->reply_reasoning_effort[0]) {
                sc.reply_reasoning_effort = session_cfg->reply_reasoning_effort;
            }
        }

        auto handle = std::make_unique<mk_session>();
        handle->impl = std::make_unique<mk::Session>(std::move(store), std::move(llm), sc, oc);
        *out_session = handle.release();
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

void mk_session_destroy(mk_session_t * session) {
    delete session;
}

mk_status_t mk_session_recall(
    mk_session_t * session,
    const char * query,
    bool record_hits,
    int32_t max_items,
    int32_t token_budget,
    mk_read_result_t * out_result
) {
    if (!session || !session->impl || !query || !out_result) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    std::memset(out_result, 0, sizeof(*out_result));
    try {
        clear_error();
        auto pkg = session->impl->recall(
            query, record_hits,
            max_items > 0 ? std::optional<int32_t>(max_items) : std::nullopt,
            token_budget > 0 ? std::optional<int32_t>(token_budget) : std::nullopt
        );
        out_result->used_tokens = pkg.read.used_tokens;
        out_result->profile_block = dup_cstr(pkg.profile_block);
        out_result->recalled_block = dup_cstr(pkg.recalled_block);
        out_result->cache_hit = pkg.cache_hit;
        if (!pkg.read.selected_iids.empty()) {
            out_result->n_selected = pkg.read.selected_iids.size();
            out_result->selected_iids = static_cast<uint16_t *>(std::malloc(pkg.read.selected_iids.size() * sizeof(uint16_t)));
            std::memcpy(out_result->selected_iids, pkg.read.selected_iids.data(), pkg.read.selected_iids.size() * sizeof(uint16_t));
        }
        if (!pkg.read.hits.empty()) {
            out_result->n_hits = pkg.read.hits.size();
            out_result->hits = static_cast<mk_read_hit_t *>(std::calloc(pkg.read.hits.size(), sizeof(mk_read_hit_t)));
            for (size_t i = 0; i < pkg.read.hits.size(); ++i) {
                const auto & h = pkg.read.hits[i];
                auto & dst = out_result->hits[i];
                dst.item_id = h.item_id;
                dst.text = dup_cstr(h.text);
                dst.kind = static_cast<mk_item_kind_t>(h.kind);
                dst.src = static_cast<mk_item_src_t>(h.src);
                dst.owner = static_cast<mk_item_owner_t>(h.owner);
                dst.tier = static_cast<mk_item_tier_t>(h.tier);
                dst.day = h.day;
                dst.created = h.created;
                dst.n_tokens = h.n_tokens;
                dst.dense_score = h.dense_score;
                dst.sparse_score = h.sparse_score;
                dst.hop_score = h.hop_score;
                dst.coarse_score = h.coarse_score;
                dst.rerank_score = h.rerank_score;
                dst.is_history = h.is_history;
                dst.superseded_day = h.superseded_day;
                if (!h.entities.empty()) {
                    dst.n_entities = h.entities.size();
                    dst.entities = static_cast<char **>(std::calloc(h.entities.size(), sizeof(char *)));
                    for (size_t e = 0; e < h.entities.size(); ++e) dst.entities[e] = dup_cstr(h.entities[e]);
                }
            }
        }
        return MK_OK;
    } catch (const std::exception & e) {
        mk_read_result_free(out_result);
        return translate_exception(e);
    } catch (...) {
        mk_read_result_free(out_result);
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_session_ingest_turn(
    mk_session_t * session,
    const char * user_text,
    const char * assistant_text,
    const char * tool_text,
    int32_t day,
    bool sleep_on_day_change
) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        session->impl->ingest_turn_async(
            user_text ? user_text : "",
            assistant_text ? assistant_text : "",
            tool_text ? tool_text : "",
            day > 0 ? std::optional<int32_t>(day) : std::nullopt,
            sleep_on_day_change
        );
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_session_prefetch(
    mk_session_t * session,
    const char * partial_text,
    int32_t max_items,
    int32_t token_budget
) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        session->impl->prefetch(
            partial_text ? partial_text : "",
            max_items > 0 ? std::optional<int32_t>(max_items) : std::nullopt,
            token_budget > 0 ? std::optional<int32_t>(token_budget) : std::nullopt
        );
        return MK_OK;
    } catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

mk_status_t mk_session_wait_prefetch(mk_session_t * session) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try { clear_error(); session->impl->wait_prefetch(); return MK_OK; }
    catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

mk_status_t mk_session_pause(mk_session_t * session) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try { clear_error(); session->impl->pause(); return MK_OK; }
    catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

mk_status_t mk_session_resume(mk_session_t * session) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try { clear_error(); session->impl->resume(); return MK_OK; }
    catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

bool mk_session_is_paused(const mk_session_t * session) {
    if (!session || !session->impl) return false;
    return session->impl->is_paused();
}

mk_status_t mk_session_set_gpu_priority(mk_session_t * session, mk_gpu_priority_t priority) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        session->impl->set_gpu_priority(static_cast<int32_t>(priority));
        return MK_OK;
    } catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

mk_status_t mk_session_set_cpu_affinity(
    mk_session_t * session,
    const int32_t * cpus,
    size_t n_cpus,
    int32_t n_threads
) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        std::vector<int32_t> vec;
        if (cpus && n_cpus > 0) vec.assign(cpus, cpus + n_cpus);
        session->impl->set_cpu_affinity(vec, n_threads);
        return MK_OK;
    } catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

mk_status_t mk_session_drain(mk_session_t * session) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try { clear_error(); session->impl->drain(); return MK_OK; }
    catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

size_t mk_session_pending_queue(const mk_session_t * session) {
    if (!session || !session->impl) return 0;
    return session->impl->pending_queue_size();
}

double mk_session_pressure(const mk_session_t * session) {
    if (!session || !session->impl) {
        set_error("null session");
        return 0.0;
    }
    try {
        clear_error();
        return session->impl->store().pressure();
    } catch (const std::exception & e) {
        set_error(e.what());
        return 0.0;
    } catch (...) {
        set_error("unknown error");
        return 0.0;
    }
}

mk_status_t mk_session_verify_invariants(const mk_session_t * session) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        session->impl->store().verify_invariants();
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_session_get_recent_turns(
    const mk_session_t * session,
    mk_recent_turn_t ** out_turns,
    size_t * out_n_turns
) {
    if (!session || !session->impl || !out_turns || !out_n_turns) {
        set_error("null argument");
        return MK_ERR_INVALID_ARG;
    }
    *out_turns = nullptr;
    *out_n_turns = 0;
    try {
        clear_error();
        std::vector<mk::Turn> turns = session->impl->recent_turns();
        if (turns.empty()) {
            return MK_OK;
        }
        auto * arr = static_cast<mk_recent_turn_t *>(std::calloc(turns.size(), sizeof(mk_recent_turn_t)));
        if (!arr) {
            set_error("out of memory");
            return MK_ERR_INTERNAL;
        }
        for (size_t i = 0; i < turns.size(); ++i) {
            arr[i].day = turns[i].day;
            arr[i].user = dup_cstr(turns[i].user);
            arr[i].assistant = dup_cstr(turns[i].assistant);
            arr[i].tool = dup_cstr(turns[i].tool);
            if (!arr[i].user || !arr[i].assistant || !arr[i].tool) {
                mk_recent_turns_free(arr, turns.size());
                set_error("out of memory");
                return MK_ERR_INTERNAL;
            }
        }
        *out_turns = arr;
        *out_n_turns = turns.size();
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

void mk_recent_turns_free(mk_recent_turn_t * turns, size_t n_turns) {
    if (!turns) return;
    for (size_t i = 0; i < n_turns; ++i) {
        std::free(turns[i].user);
        std::free(turns[i].assistant);
        std::free(turns[i].tool);
    }
    std::free(turns);
}

mk_status_t mk_session_flush(mk_session_t * session, bool include_window) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        session->impl->flush(include_window);
        return MK_OK;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

uint64_t mk_session_write_error_count(const mk_session_t * session) {
    if (!session || !session->impl) return 0;
    try {
        return session->impl->write_error_count();
    } catch (...) {
        return 0;
    }
}

mk_status_t mk_session_last_write_error(const mk_session_t * session, char ** out_msg) {
    if (!session || !session->impl || !out_msg) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    *out_msg = nullptr;
    try {
        clear_error();
        *out_msg = dup_cstr(session->impl->last_write_error());
        return *out_msg ? MK_OK : MK_ERR_INTERNAL;
    } catch (const std::exception & e) {
        return translate_exception(e);
    } catch (...) {
        set_error("unknown error");
        return MK_ERR_INTERNAL;
    }
}

mk_status_t mk_session_advance_day(mk_session_t * session, int32_t next_day, bool consolidate) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        session->impl->advance_day(next_day > 0 ? std::optional<int32_t>(next_day) : std::nullopt, consolidate);
        return MK_OK;
    } catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

mk_status_t mk_session_sleep_now(mk_session_t * session, bool advance_day_after, bool flush_window) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        session->impl->sleep_now(advance_day_after, flush_window);
        return MK_OK;
    } catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

mk_status_t mk_session_end_day(mk_session_t * session, int32_t next_day) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        session->impl->end_day(next_day > 0 ? std::optional<int32_t>(next_day) : std::nullopt);
        return MK_OK;
    } catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

mk_status_t mk_session_end_session(mk_session_t * session) {
    if (!session || !session->impl) { set_error("null session"); return MK_ERR_INVALID_ARG; }
    try { clear_error(); session->impl->end_session(); return MK_OK; }
    catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

mk_status_t mk_session_save(mk_session_t * session, const char * npz_path) {
    if (!session || !session->impl || !npz_path) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    try { clear_error(); session->impl->save(npz_path); return MK_OK; }
    catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

mk_status_t mk_session_load(mk_session_t * session, const char * npz_path) {
    if (!session || !session->impl || !npz_path) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    try { clear_error(); session->impl->load(npz_path); return MK_OK; }
    catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

mk_status_t mk_session_snapshot_hash(mk_session_t * session, char out_hex[65]) {
    if (!session || !session->impl || !out_hex) { set_error("null argument"); return MK_ERR_INVALID_ARG; }
    try {
        clear_error();
        session->impl->drain();
        std::string h = session->impl->store().snapshot_hash();
        std::memcpy(out_hex, h.data(), 64);
        out_hex[64] = '\0';
        return MK_OK;
    } catch (const std::exception & e) { return translate_exception(e); }
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}

}  // extern "C"
