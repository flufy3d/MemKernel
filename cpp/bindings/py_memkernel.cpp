#include "mk_llama.hpp"
#include "mk_llm.hpp"
#include "mk_ops.hpp"
#include "mk_session.hpp"
#include "mk_store.hpp"
#include "mk_text.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_set.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <memory>

namespace nb = nanobind;
using json = nlohmann::json;

namespace {

// ---- GC-aware PyStore (breaks Python <-> C++ callback cycles cleanly)
struct PyStore {
    std::shared_ptr<mk::Store> impl;
    PyObject * py_tok = nullptr;
    PyObject * py_emb = nullptr;
    PyObject * py_rr  = nullptr;

    PyStore(const mk::StoreConfig & cfg,
            nb::object tok_obj,
            nb::object emb_obj,
            nb::object rr_obj,
            mk::LlamaEmbedder * native_emb,
            mk::LlamaReranker * native_rr) {
        mk::ModelProvider p;
        if (native_emb) {
            p.raw_embedder = native_emb;
            p.entity_embed_dim = native_emb->full_dim();
        }
        if (native_rr) {
            p.raw_reranker = native_rr;
        }

        if (!tok_obj.is_none()) {
            py_tok = tok_obj.inc_ref().ptr();
            PyStore * self_ptr = this;
            p.tokenize_cb = [self_ptr](const std::string & text) -> std::vector<int32_t> {
                nb::gil_scoped_acquire gil;
                if (!self_ptr->py_tok) throw std::runtime_error("tokenizer cleared");
                nb::handle h(self_ptr->py_tok);
                return nb::cast<std::vector<int32_t>>(h.attr("encode")(text));
            };
            p.detokenize_cb = [self_ptr](const std::vector<int32_t> & ids) -> std::string {
                nb::gil_scoped_acquire gil;
                if (!self_ptr->py_tok) throw std::runtime_error("tokenizer cleared");
                nb::handle h(self_ptr->py_tok);
                return nb::cast<std::string>(h.attr("decode")(ids));
            };
        }

        if (!emb_obj.is_none() && native_emb == nullptr) {
            py_emb = emb_obj.inc_ref().ptr();
            PyStore * self_ptr = this;
            p.embed_cb = [self_ptr](const std::vector<std::string> & texts, bool is_query, int32_t dim) -> std::vector<float> {
                nb::gil_scoped_acquire gil;
                if (!self_ptr->py_emb) throw std::runtime_error("embedder cleared");
                nb::handle h(self_ptr->py_emb);
                nb::object arr;
                if (is_query && texts.size() == 1) {
                    arr = h.attr("embed_query")(texts[0], nb::arg("dim") = dim);
                } else if (dim == mk::kEmbedFullDim && nb::hasattr(h, "embed_names")) {
                    arr = h.attr("embed_names")(texts);
                } else {
                    arr = h.attr("embed_docs")(texts, nb::arg("dim") = dim);
                }
                nb::object np = nb::module_::import_("numpy");
                nb::object cont = np.attr("ascontiguousarray")(arr, nb::arg("dtype") = np.attr("float32")).attr("ravel")();
                auto view = nb::cast<nb::ndarray<const float, nb::c_contig, nb::device::cpu>>(cont);
                std::vector<float> out(view.size());
                if (!out.empty()) std::memcpy(out.data(), view.data(), out.size() * sizeof(float));
                return out;
            };
        }

        if (!rr_obj.is_none() && native_rr == nullptr) {
            py_rr = rr_obj.inc_ref().ptr();
            PyStore * self_ptr = this;
            p.rerank_cb = [self_ptr](const std::string & query, const std::vector<std::string> & docs, const std::string & ins) -> std::vector<float> {
                nb::gil_scoped_acquire gil;
                if (!self_ptr->py_rr) throw std::runtime_error("reranker cleared");
                nb::handle h(self_ptr->py_rr);
                return nb::cast<std::vector<float>>(h.attr("score")(query, docs, nb::arg("instruction") = ins));
            };
        }

        impl = std::make_shared<mk::Store>(cfg, std::move(p));
    }

    void clear_py_refs() {
        if (impl) {
            auto & prov = impl->provider();
            prov.tokenize_cb = nullptr;
            prov.detokenize_cb = nullptr;
            prov.embed_cb = nullptr;
            prov.rerank_cb = nullptr;
        }
        Py_CLEAR(py_tok);
        Py_CLEAR(py_emb);
        Py_CLEAR(py_rr);
    }

    ~PyStore() {
        if (Py_IsInitialized()) {
            nb::gil_scoped_acquire gil;
            clear_py_refs();
        }
    }

    mk::Store & st() { return *impl; }
    const mk::Store & st() const { return *impl; }
};

int pystore_tp_traverse(PyObject * self, visitproc visit, void * arg) {
    Py_VISIT(Py_TYPE(self));
    if (nb::inst_ready(self)) {
        PyStore * p = nb::inst_ptr<PyStore>(self);
        Py_VISIT(p->py_tok);
        Py_VISIT(p->py_emb);
        Py_VISIT(p->py_rr);
    }
    return 0;
}

int pystore_tp_clear(PyObject * self) {
    if (nb::inst_ready(self)) {
        nb::inst_ptr<PyStore>(self)->clear_py_refs();
    }
    return 0;
}

PyType_Slot pystore_slots[] = {
    {Py_tp_traverse, (void *) pystore_tp_traverse},
    {Py_tp_clear,    (void *) pystore_tp_clear},
    {0, nullptr}
};

// ---- GC-aware PyLLMClient (supports optional Python override/mock callback cleanly)
struct PyLLMClient {
    std::shared_ptr<mk::LLMClient> impl;
    PyObject * py_override = nullptr;

    PyLLMClient(const mk::LLMConfig & cfg, nb::object override_obj) {
        mk::LLMClient::OverrideFn ov;
        if (!override_obj.is_none()) {
            py_override = override_obj.inc_ref().ptr();
            PyLLMClient * self_ptr = this;
            ov = [self_ptr](const json & payload, const std::string & cache_key, const std::string & tag) -> std::optional<mk::LLMResponse> {
                nb::gil_scoped_acquire gil;
                if (!self_ptr->py_override) return std::nullopt;
                nb::handle h(self_ptr->py_override);
                nb::object res = h(payload.dump(-1, ' ', false, json::error_handler_t::replace), cache_key, tag);
                if (res.is_none()) return std::nullopt;
                if (nb::isinstance<mk::LLMResponse>(res)) {
                    return nb::cast<mk::LLMResponse>(res);
                }
                // Accept JSON string (cached dict) or plain text
                std::string s = nb::cast<std::string>(res);
                try {
                    json j = json::parse(s);
                    if (j.is_object() && j.contains("content")) {
                        auto r = mk::LLMResponse::from_cache_json(j);
                        r.from_cache = j.value("from_cache", false);
                        return r;
                    }
                } catch (...) {}
                mk::LLMResponse r;
                r.content = s;
                r.model = self_ptr->impl ? self_ptr->impl->config().model : "mock-llm";
                r.billing_source = "mock";
                return r;
            };
        }
        impl = std::make_shared<mk::LLMClient>(cfg, std::move(ov));
    }

    void clear_py_refs() {
        if (impl) impl->set_override_handler(nullptr);
        Py_CLEAR(py_override);
    }

    ~PyLLMClient() {
        if (Py_IsInitialized()) {
            nb::gil_scoped_acquire gil;
            clear_py_refs();
        }
    }
};

int pyllm_tp_traverse(PyObject * self, visitproc visit, void * arg) {
    Py_VISIT(Py_TYPE(self));
    if (nb::inst_ready(self)) {
        Py_VISIT(nb::inst_ptr<PyLLMClient>(self)->py_override);
    }
    return 0;
}

int pyllm_tp_clear(PyObject * self) {
    if (nb::inst_ready(self)) {
        nb::inst_ptr<PyLLMClient>(self)->clear_py_refs();
    }
    return 0;
}

PyType_Slot pyllm_slots[] = {
    {Py_tp_traverse, (void *) pyllm_tp_traverse},
    {Py_tp_clear,    (void *) pyllm_tp_clear},
    {0, nullptr}
};

// ---- GC-aware PySession (keeps PyStore and PyLLMClient alive while background worker runs!)
struct PySession {
    std::unique_ptr<mk::Session> impl;
    PyObject * py_store = nullptr;
    PyObject * py_llm   = nullptr;

    PySession(nb::object store_obj, nb::object llm_obj, const mk::SessionConfig & sc, const mk::OpsConfig & oc) {
        auto & ps = nb::cast<PyStore &>(store_obj);
        auto & pl = nb::cast<PyLLMClient &>(llm_obj);
        py_store = store_obj.inc_ref().ptr();
        py_llm   = llm_obj.inc_ref().ptr();
        impl = std::make_unique<mk::Session>(ps.impl, pl.impl, sc, oc);
    }

    void close() {
        {
            nb::gil_scoped_release rel;
            impl.reset();  // stops & joins background worker BEFORE releasing Python store/llm refs!
        }
        Py_CLEAR(py_store);
        Py_CLEAR(py_llm);
    }

    ~PySession() {
        if (Py_IsInitialized()) {
            nb::gil_scoped_acquire gil;
            close();
        } else {
            impl.reset();
        }
    }
};

int pysess_tp_traverse(PyObject * self, visitproc visit, void * arg) {
    Py_VISIT(Py_TYPE(self));
    if (nb::inst_ready(self)) {
        PySession * p = nb::inst_ptr<PySession>(self);
        Py_VISIT(p->py_store);
        Py_VISIT(p->py_llm);
    }
    return 0;
}

int pysess_tp_clear(PyObject * self) {
    if (nb::inst_ready(self)) {
        nb::inst_ptr<PySession>(self)->close();
    }
    return 0;
}

PyType_Slot pysess_slots[] = {
    {Py_tp_traverse, (void *) pysess_tp_traverse},
    {Py_tp_clear,    (void *) pysess_tp_clear},
    {0, nullptr}
};

}  // namespace

NB_MODULE(_native, m) {
    m.doc() = "MemKernel native C++ core (llama.cpp inference, fixed-byte store, write ops & async session)";

    // ---- Custom exception types
    auto exc_store = nb::exception<mk::StoreError>(m, "StoreError");
    nb::exception<mk::InvariantError>(m, "InvariantError", PyExc_AssertionError);
    nb::exception<mk::SourceLockError>(m, "SourceLockError", exc_store);
    nb::exception<mk::WriteRejectedError>(m, "WriteRejectedError", exc_store);
    nb::exception<mk::TxBudgetError>(m, "TxBudgetError", exc_store);
    nb::exception<mk::BillingViolationError>(m, "BillingViolationError");
    nb::exception<mk::LLMRequestError>(m, "LLMRequestError");

    // ---- Text primitives
    m.def("clean_text", &mk::clean_text);
    m.def("norm_key", &mk::norm_key);
    m.def("neutralize_xml", &mk::neutralize_xml);
    m.def("extract_hard_literals", &mk::extract_hard_literals);
    m.def("truncate_bytes_utf8", &mk::truncate_bytes_utf8);
    m.def("sha256_text", &mk::sha256_text);
    m.def("check_hard_literal_provenance", &mk::check_hard_literal_provenance);
    m.def("llm_cache_key_json", [](const std::string & payload_json) {
        return mk::llm_cache_key(json::parse(payload_json));
    });
    m.def("verify_go_billing_json", [](const std::string & usage_json) {
        auto bi = mk::verify_go_billing(json::parse(usage_json));
        return std::make_tuple(bi.billing_source, bi.cost, bi.allowance_usd);
    });

    // Frozen prompt & schema constants (for exact parity checks)
    m.attr("EXTRACT_SYS") = mk::kExtractSys;
    m.attr("TOOL_EXTRACT_SYS") = mk::kToolExtractSys;
    m.attr("SLEEP_SYS") = mk::kSleepSys;
    m.attr("STYLE_SYS") = mk::kStyleSys;
    m.def("micro_batch_schema_json", []() { return mk::micro_batch_schema().dump(); });
    m.def("tool_schema_json", []() { return mk::tool_schema().dump(); });
    m.def("sleep_schema_json", []() { return mk::sleep_schema().dump(); });

    // ---- Stage 1: GPU / llama.cpp inference
    nb::class_<mk::GpuMemInfo>(m, "GpuMemInfo")
        .def_ro("available", &mk::GpuMemInfo::available)
        .def_ro("device_name", &mk::GpuMemInfo::device_name)
        .def_ro("free_mb", &mk::GpuMemInfo::free_mb)
        .def_ro("total_mb", &mk::GpuMemInfo::total_mb)
        .def_ro("used_mb", &mk::GpuMemInfo::used_mb);

    m.def("query_gpu_mem_info", &mk::query_gpu_mem_info);

    nb::class_<mk::LlamaBackendConfig>(m, "LlamaBackendConfig")
        .def(nb::init<>())
        .def_rw("model_path", &mk::LlamaBackendConfig::model_path)
        .def_rw("n_gpu_layers", &mk::LlamaBackendConfig::n_gpu_layers)
        .def_rw("n_ctx", &mk::LlamaBackendConfig::n_ctx)
        .def_rw("n_batch", &mk::LlamaBackendConfig::n_batch)
        .def_rw("n_ubatch", &mk::LlamaBackendConfig::n_ubatch)
        .def_rw("n_threads", &mk::LlamaBackendConfig::n_threads)
        .def_rw("n_threads_batch", &mk::LlamaBackendConfig::n_threads_batch)
        .def_rw("max_len", &mk::LlamaBackendConfig::max_len)
        .def_rw("chunk_size", &mk::LlamaBackendConfig::chunk_size)
        .def_rw("flash_attn", &mk::LlamaBackendConfig::flash_attn);

    nb::class_<mk::LlamaEmbedder>(m, "LlamaEmbedder")
        .def(nb::init<const mk::LlamaBackendConfig &>())
        .def_prop_ro("full_dim", &mk::LlamaEmbedder::full_dim)
        .def_prop_ro("load_ms", &mk::LlamaEmbedder::load_ms)
        .def("encode_tokens", [](const mk::LlamaEmbedder & self, const std::string & text) {
            mk::LlamaTokenizer tok(self.vocab());
            return tok.encode(text, false, false);
        })
        .def("decode_tokens", [](const mk::LlamaEmbedder & self, const std::vector<int32_t> & ids) {
            mk::LlamaTokenizer tok(self.vocab());
            return tok.decode(ids, true);
        })
        .def("embed_full", [](mk::LlamaEmbedder & self, const std::vector<std::string> & texts, bool is_query) {
            std::vector<float> flat;
            { nb::gil_scoped_release rel; flat = self.embed_full(texts, is_query); }
            const size_t n = texts.size(), d = static_cast<size_t>(self.full_dim());
            float * buf = new float[flat.size()];
            if (!flat.empty()) std::memcpy(buf, flat.data(), flat.size() * sizeof(float));
            nb::capsule owner(buf, [](void * p) noexcept { delete[] static_cast<float *>(p); });
            return nb::ndarray<nb::numpy, float, nb::ndim<2>>(buf, {n, d}, owner);
        }, nb::arg("texts"), nb::arg("is_query") = false)
        .def("embed_docs", [](mk::LlamaEmbedder & self, const std::vector<std::string> & texts, int32_t dim) {
            std::vector<float> flat;
            { nb::gil_scoped_release rel; flat = self.embed_docs(texts, dim); }
            const size_t n = texts.size(), d = static_cast<size_t>(dim > 0 ? dim : self.full_dim());
            float * buf = new float[flat.size()];
            if (!flat.empty()) std::memcpy(buf, flat.data(), flat.size() * sizeof(float));
            nb::capsule owner(buf, [](void * p) noexcept { delete[] static_cast<float *>(p); });
            return nb::ndarray<nb::numpy, float, nb::ndim<2>>(buf, {n, d}, owner);
        }, nb::arg("texts"), nb::arg("dim") = mk::kEmbedDefaultDim)
        .def("embed_query", [](mk::LlamaEmbedder & self, const std::string & text, int32_t dim) {
            std::vector<float> vec;
            { nb::gil_scoped_release rel; vec = self.embed_query(text, dim); }
            const size_t d = vec.size();
            float * buf = new float[d];
            if (!vec.empty()) std::memcpy(buf, vec.data(), d * sizeof(float));
            nb::capsule owner(buf, [](void * p) noexcept { delete[] static_cast<float *>(p); });
            return nb::ndarray<nb::numpy, float, nb::ndim<1>>(buf, {d}, owner);
        }, nb::arg("text"), nb::arg("dim") = mk::kEmbedDefaultDim)
        .def("set_threads", &mk::LlamaEmbedder::set_threads);

    nb::class_<mk::LlamaReranker>(m, "LlamaReranker")
        .def(nb::init<const mk::LlamaBackendConfig &>())
        .def_prop_ro("load_ms", &mk::LlamaReranker::load_ms)
        .def_prop_ro("chunk_size", &mk::LlamaReranker::chunk_size)
        .def_prop_ro("is_encoder", &mk::LlamaReranker::is_encoder)
        .def_prop_ro("model_arch", &mk::LlamaReranker::model_arch)
        .def("score", [](mk::LlamaReranker & self,
                         const std::string & query,
                         const std::vector<std::string> & docs,
                         const std::string & instruction) {
            nb::gil_scoped_release rel;
            return self.score(query, docs, instruction);
        }, nb::arg("query"), nb::arg("docs"), nb::arg("instruction") = mk::kRerankDefaultInstruction)
        .def("set_threads", &mk::LlamaReranker::set_threads);

    // ---- Stage 2: Store Config, Layout & Read/Profile structs
    m.def("default_tx_bytes", &mk::default_tx_bytes);

    nb::class_<mk::StoreConfig>(m, "StoreConfig")
        .def(nb::init<>())
        .def_rw("capacity_bytes", &mk::StoreConfig::capacity_bytes)
        .def_rw("page_tokens", &mk::StoreConfig::page_tokens)
        .def_rw("dim", &mk::StoreConfig::dim)
        .def_rw("tx_bytes", &mk::StoreConfig::tx_bytes)
        .def_rw("index_mult", &mk::StoreConfig::index_mult)
        .def_rw("ent_mult", &mk::StoreConfig::ent_mult)
        .def_rw("edge_mult", &mk::StoreConfig::edge_mult)
        .def_rw("item_mult", &mk::StoreConfig::item_mult)
        .def_rw("low_water_online", &mk::StoreConfig::low_water_online)
        .def_rw("low_water_sleep", &mk::StoreConfig::low_water_sleep)
        .def_rw("low_water_archive", &mk::StoreConfig::low_water_archive)
        .def_rw("archive_superseded", &mk::StoreConfig::archive_superseded)
        .def_rw("history_coarse_penalty", &mk::StoreConfig::history_coarse_penalty)
        .def_rw("max_entities_per_item", &mk::StoreConfig::max_entities_per_item)
        .def_rw("max_name_bytes", &mk::StoreConfig::max_name_bytes)
        .def_rw("theta_syn", &mk::StoreConfig::theta_syn)
        .def_rw("merge_entities_by_embedding", &mk::StoreConfig::merge_entities_by_embedding)
        .def_rw("tool_chunk_tokens", &mk::StoreConfig::tool_chunk_tokens)
        .def_rw("tool_max_chunks", &mk::StoreConfig::tool_max_chunks)
        .def_rw("style_max_tokens", &mk::StoreConfig::style_max_tokens)
        .def_rw("m_dense", &mk::StoreConfig::m_dense)
        .def_rw("k_cand", &mk::StoreConfig::k_cand)
        .def_rw("k_one_hop_reserve", &mk::StoreConfig::k_one_hop_reserve)
        .def_rw("use_one_hop", &mk::StoreConfig::use_one_hop)
        .def_rw("use_reranker", &mk::StoreConfig::use_reranker)
        .def_rw("use_tier_eviction", &mk::StoreConfig::use_tier_eviction)
        .def_rw("tau_rel", &mk::StoreConfig::tau_rel)
        .def_rw("tau_gate", &mk::StoreConfig::tau_gate)
        .def_rw("read_token_budget", &mk::StoreConfig::read_token_budget)
        .def_rw("logdet_tau", &mk::StoreConfig::logdet_tau)
        .def_rw("logdet_gamma", &mk::StoreConfig::logdet_gamma)
        .def_rw("logdet_beta", &mk::StoreConfig::logdet_beta)
        .def_rw("lex_weight", &mk::StoreConfig::lex_weight)
        .def_rw("ent_weight", &mk::StoreConfig::ent_weight)
        .def_rw("bridge_alpha", &mk::StoreConfig::bridge_alpha)
        .def_rw("facloc_lam_e", &mk::StoreConfig::facloc_lam_e)
        .def_rw("facloc_lam_t", &mk::StoreConfig::facloc_lam_t)
        .def_rw("evict_alpha", &mk::StoreConfig::evict_alpha)
        .def_rw("evict_beta", &mk::StoreConfig::evict_beta)
        .def_rw("verify_every_op", &mk::StoreConfig::verify_every_op);

    nb::class_<mk::StoreLayout>(m, "StoreLayout")
        .def_ro("capacity_bytes", &mk::StoreLayout::capacity_bytes)
        .def_ro("page_tokens", &mk::StoreLayout::page_tokens)
        .def_ro("page_bytes", &mk::StoreLayout::page_bytes)
        .def_ro("dim", &mk::StoreLayout::dim)
        .def_ro("index_entry_bytes", &mk::StoreLayout::index_entry_bytes)
        .def_ro("P", &mk::StoreLayout::P)
        .def_ro("I", &mk::StoreLayout::I)
        .def_ro("M", &mk::StoreLayout::M)
        .def_ro("E", &mk::StoreLayout::E)
        .def_ro("G", &mk::StoreLayout::G)
        .def_ro("name_arena_bytes", &mk::StoreLayout::name_arena_bytes)
        .def_ro("tx_bytes", &mk::StoreLayout::tx_bytes)
        .def_ro("page_pool_bytes", &mk::StoreLayout::page_pool_bytes)
        .def_ro("index_bytes", &mk::StoreLayout::index_bytes)
        .def_ro("item_bytes", &mk::StoreLayout::item_bytes)
        .def_ro("ent_bytes", &mk::StoreLayout::ent_bytes)
        .def_ro("edge_bytes", &mk::StoreLayout::edge_bytes)
        .def_ro("graph_bytes", &mk::StoreLayout::graph_bytes)
        .def_ro("layout_bytes", &mk::StoreLayout::layout_bytes)
        .def_ro("slack_bytes", &mk::StoreLayout::slack_bytes);

    m.def("compute_layout", &mk::compute_layout);

    nb::class_<mk::ReadOptions>(m, "ReadOptions")
        .def(nb::init<>())
        .def_rw("record_hits", &mk::ReadOptions::record_hits)
        .def_rw("tau_rel", &mk::ReadOptions::tau_rel)
        .def_rw("token_budget", &mk::ReadOptions::token_budget)
        .def_rw("max_items", &mk::ReadOptions::max_items)
        .def_rw("use_reranker", &mk::ReadOptions::use_reranker)
        .def_rw("use_one_hop", &mk::ReadOptions::use_one_hop)
        .def_rw("include_history", &mk::ReadOptions::include_history)
        .def_rw("include_src_a", &mk::ReadOptions::include_src_a);

    nb::class_<mk::ReadHit>(m, "ReadHit")
        .def_ro("item_id", &mk::ReadHit::item_id)
        .def_ro("text", &mk::ReadHit::text)
        .def_prop_ro("kind", [](const mk::ReadHit & h) { return static_cast<int>(h.kind); })
        .def_prop_ro("src", [](const mk::ReadHit & h) { return static_cast<int>(h.src); })
        .def_prop_ro("owner", [](const mk::ReadHit & h) { return static_cast<int>(h.owner); })
        .def_prop_ro("tier", [](const mk::ReadHit & h) { return static_cast<int>(h.tier); })
        .def_ro("day", &mk::ReadHit::day)
        .def_ro("created", &mk::ReadHit::created)
        .def_ro("n_tokens", &mk::ReadHit::n_tokens)
        .def_ro("dense_score", &mk::ReadHit::dense_score)
        .def_ro("sparse_score", &mk::ReadHit::sparse_score)
        .def_ro("hop_score", &mk::ReadHit::hop_score)
        .def_ro("coarse_score", &mk::ReadHit::coarse_score)
        .def_ro("rerank_score", &mk::ReadHit::rerank_score)
        .def_ro("rerank_raw", &mk::ReadHit::rerank_raw)
        .def_ro("entities", &mk::ReadHit::entities)
        .def_ro("is_history", &mk::ReadHit::is_history)
        .def_ro("superseded_day", &mk::ReadHit::superseded_day);

    nb::class_<mk::ReadResult>(m, "ReadResult")
        .def_ro("query_clean", &mk::ReadResult::query_clean)
        .def_ro("selected_iids", &mk::ReadResult::selected_iids)
        .def_ro("candidates", &mk::ReadResult::candidates)
        .def_ro("hits", &mk::ReadResult::hits)
        .def_ro("used_tokens", &mk::ReadResult::used_tokens)
        .def_ro("tau_rel", &mk::ReadResult::tau_rel)
        .def_ro("use_reranker", &mk::ReadResult::use_reranker)
        .def_ro("use_one_hop", &mk::ReadResult::use_one_hop);

    nb::class_<mk::ProfileSections>(m, "ProfileSections")
        .def(nb::init<>())
        .def_rw("user_core", &mk::ProfileSections::user_core)
        .def_rw("assistant_identity", &mk::ProfileSections::assistant_identity)
        .def_rw("style_focus", &mk::ProfileSections::style_focus);

    nb::class_<mk::ActiveItemInfo>(m, "ActiveItemInfo")
        .def_ro("item_id", &mk::ActiveItemInfo::item_id)
        .def_ro("text", &mk::ActiveItemInfo::text)
        .def_prop_ro("kind", [](const mk::ActiveItemInfo & i) { return static_cast<int>(i.kind); })
        .def_prop_ro("src", [](const mk::ActiveItemInfo & i) { return static_cast<int>(i.src); })
        .def_prop_ro("owner", [](const mk::ActiveItemInfo & i) { return static_cast<int>(i.owner); })
        .def_prop_ro("tier", [](const mk::ActiveItemInfo & i) { return static_cast<int>(i.tier); })
        .def_ro("day", &mk::ActiveItemInfo::day)
        .def_ro("created", &mk::ActiveItemInfo::created)
        .def_ro("n_tokens", &mk::ActiveItemInfo::n_tokens)
        .def_ro("useful_hits", &mk::ActiveItemInfo::useful_hits)
        .def_ro("entities", &mk::ActiveItemInfo::entities)
        .def_ro("is_history", &mk::ActiveItemInfo::is_history)
        .def_ro("superseded_day", &mk::ActiveItemInfo::superseded_day);

    nb::class_<mk::StoreSnapshot>(m, "StoreSnapshot");

    nb::class_<mk::ChatMessage>(m, "ChatMessage")
        .def_ro("role", &mk::ChatMessage::role)
        .def_ro("content", &mk::ChatMessage::content);

    m.def("format_profile_block", &mk::format_profile_block);
    m.def("format_recalled_block", &mk::format_recalled_block);
    m.def("format_turn_user_content", &mk::format_turn_user_content,
          nb::arg("user"), nb::arg("tool") = "", nb::arg("recalled_block") = "", nb::arg("max_tool_chars") = 1800);
    m.def("build_system_prompt", &mk::build_system_prompt);
    m.def("build_probe_messages", &mk::build_probe_messages,
          nb::arg("query"), nb::arg("hits"), nb::arg("profile"),
          nb::arg("persona_prompt") = mk::kDefaultPersonaPrompt, nb::arg("caller_system") = "");

    nb::class_<PyStore>(m, "Store", nb::type_slots(pystore_slots))
        .def(nb::init<const mk::StoreConfig &, nb::object, nb::object, nb::object, mk::LlamaEmbedder *, mk::LlamaReranker *>(),
             nb::arg("cfg"), nb::arg("tok") = nb::none(), nb::arg("emb") = nb::none(), nb::arg("rr") = nb::none(),
             nb::arg("native_emb") = nullptr, nb::arg("native_rr") = nullptr)
        .def_prop_ro("layout", [](const PyStore & s) { return s.st().layout(); })
        .def_prop_ro("cur_day", [](const PyStore & s) { return s.st().cur_day(); })
        .def_prop_ro("tick", [](const PyStore & s) { return s.st().tick(); })
        .def_prop_ro("style_item_id", [](const PyStore & s) { return s.st().style_item_id(); })
        .def("buffer_bytes", [](const PyStore & s) { return s.st().buffer_bytes(); })
        .def("verify_invariants", [](const PyStore & s) { nb::gil_scoped_release rel; s.st().verify_invariants(); })
        .def("snapshot_hash", [](const PyStore & s) { nb::gil_scoped_release rel; return s.st().snapshot_hash(); })
        .def("snapshot_bytes", [](const PyStore & s) { return s.st().snapshot_bytes(); })
        .def("restore_bytes", [](PyStore & s, const mk::StoreSnapshot & snap) { s.st().restore_bytes(snap); })
        .def("begin_tx", [](PyStore & s, uint64_t b) { s.st().begin_tx(b); }, nb::arg("staged_bytes") = 0)
        .def("tx_charge", [](PyStore & s, uint64_t b) { s.st().tx_charge(b); })
        .def("commit_tx", [](PyStore & s) { s.st().commit_tx(); })
        .def("rollback_tx", [](PyStore & s) { s.st().rollback_tx(); })
        .def("pressure", [](const PyStore & s) { return s.st().pressure(); })
        .def("usage_json", [](const PyStore & s) { return s.st().usage_json(); })
        .def("counters", [](const PyStore & s) { return s.st().counters(); })
        .def("raw_pages_bytes", [](const PyStore & s) {
            const auto & v = s.st().raw_pages();
            return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size());
        })
        .def("raw_idx_vecs_bytes", [](const PyStore & s) {
            const auto & v = s.st().raw_idx_vecs();
            return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size());
        })
        .def("raw_idx_meta_bytes", [](const PyStore & s) {
            const auto & v = s.st().raw_idx_meta();
            return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(mk::IndexMetaRec));
        })
        .def("raw_items_bytes", [](const PyStore & s) {
            const auto & v = s.st().raw_items();
            return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(mk::ItemRec));
        })
        .def("raw_ents_bytes", [](const PyStore & s) {
            const auto & v = s.st().raw_ents();
            return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(mk::EntRec));
        })
        .def("raw_name_arena_bytes", [](const PyStore & s) {
            const auto & v = s.st().raw_name_arena();
            return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size());
        })
        .def("raw_edges_bytes", [](const PyStore & s) {
            const auto & v = s.st().raw_edges();
            return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(mk::EdgeRec));
        })
        .def("read_item_text", [](const PyStore & s, uint16_t iid) {
            nb::gil_scoped_release rel;
            return s.st().read_item_text(iid);
        })
        .def("get_entity_name", [](const PyStore & s, uint16_t eid) { return s.st().get_entity_name(eid); })
        .def("item_entities", [](const PyStore & s, uint16_t iid) { return s.st().item_entities(iid); })
        .def("item_canonical_ids", [](const PyStore & s, uint16_t iid) { return s.st().item_canonical_ids(iid); })
        .def("is_history_item", [](const PyStore & s, uint16_t iid) { return s.st().is_history_item(iid); })
        .def("active_items", [](const PyStore & s, bool include_history) {
            nb::gil_scoped_release rel;
            return s.st().active_items(include_history);
        }, nb::arg("include_history") = true)
        .def("dirty_canonical_clusters", [](const PyStore & s) { return s.st().dirty_canonical_clusters(); })
        .def("clear_dirty_flags", [](PyStore & s) { s.st().clear_dirty_flags(); })
        .def("compact_name_arena", [](PyStore & s) { return s.st().compact_name_arena(); })
        .def("gc_orphan_entities", [](PyStore & s) { return s.st().gc_orphan_entities(); })
        .def("evict_to_low_water", [](PyStore & s, std::optional<double> w) { return s.st().evict_to_low_water(w); }, nb::arg("target_water") = std::nullopt)
        .def("shadow_price", [](const PyStore & s) { return s.st().shadow_price(); })
        .def("eviction_key", [](const PyStore & s, uint16_t iid) { return s.st().eviction_key(iid); })
        .def("evict_one", [](PyStore & s, const std::unordered_set<uint16_t> & p, bool ac) { return s.st().evict_one(p, ac); },
             nb::arg("protect") = std::unordered_set<uint16_t>{}, nb::arg("allow_core") = true)
        .def("advance_day", [](PyStore & s, std::optional<int32_t> d) { s.st().advance_day(d); }, nb::arg("day") = std::nullopt)
        .def("find_or_create_entity", [](PyStore & s, const std::string & raw_name, bool is_event) {
            nb::gil_scoped_release rel;
            return s.st().find_or_create_entity(raw_name, is_event);
        }, nb::arg("raw_name"), nb::arg("is_event") = false)
        .def("write_item", [](PyStore & s,
                              const std::string & text,
                              int kind, int src, int owner, int tier,
                              const std::vector<std::string> & entities,
                              uint16_t parent_event, uint8_t flags, bool index_vec,
                              const std::unordered_set<uint16_t> & protect) {
            nb::gil_scoped_release rel;
            return s.st().write_item(
                text, static_cast<mk::ItemKind>(kind), static_cast<mk::ItemSrc>(src),
                static_cast<mk::ItemOwner>(owner), static_cast<mk::ItemTier>(tier),
                entities, parent_event, flags, index_vec, protect
            );
        }, nb::arg("text"), nb::arg("kind") = 2, nb::arg("src") = 0, nb::arg("owner") = 0, nb::arg("tier") = 1,
           nb::arg("entities") = std::vector<std::string>{}, nb::arg("parent_event") = mk::kNone16,
           nb::arg("flags") = 0, nb::arg("index_vec") = true, nb::arg("protect") = std::unordered_set<uint16_t>{})
        .def("write_items", [](PyStore & s,
                               const std::vector<std::string> & texts,
                               int kind, int src, int owner, int tier,
                               const std::vector<std::string> & entities,
                               uint16_t parent_event, uint8_t flags, bool index_vec,
                               const std::unordered_set<uint16_t> & protect) {
            nb::gil_scoped_release rel;
            return s.st().write_items(
                texts, static_cast<mk::ItemKind>(kind), static_cast<mk::ItemSrc>(src),
                static_cast<mk::ItemOwner>(owner), static_cast<mk::ItemTier>(tier),
                entities, parent_event, flags, index_vec, protect
            );
        }, nb::arg("texts"), nb::arg("kind") = 2, nb::arg("src") = 0, nb::arg("owner") = 0, nb::arg("tier") = 1,
           nb::arg("entities") = std::vector<std::string>{}, nb::arg("parent_event") = mk::kNone16,
           nb::arg("flags") = 0, nb::arg("index_vec") = true, nb::arg("protect") = std::unordered_set<uint16_t>{})
        .def("supersede_items", [](PyStore & s,
                                   const std::vector<uint16_t> & target_ids,
                                   const std::string & new_text,
                                   int src, int owner, int tier,
                                   const std::vector<std::string> & entities,
                                   int kind, bool is_merge) {
            nb::gil_scoped_release rel;
            return s.st().supersede_items(
                target_ids, new_text, static_cast<mk::ItemSrc>(src),
                static_cast<mk::ItemOwner>(owner), static_cast<mk::ItemTier>(tier),
                entities, static_cast<mk::ItemKind>(kind), is_merge
            );
        }, nb::arg("target_ids"), nb::arg("new_text"),
           nb::arg("src") = 0, nb::arg("owner") = 0, nb::arg("tier") = 1,
           nb::arg("entities") = std::vector<std::string>{}, nb::arg("kind") = 2, nb::arg("is_merge") = false)
        .def("delete_item", [](PyStore & s, uint16_t iid) { return s.st().delete_item(iid); })
        .def("write_style_focus", [](PyStore & s, const std::string & text) {
            nb::gil_scoped_release rel;
            return s.st().write_style_focus(text);
        })
        .def("write_tool_output", [](PyStore & s, const std::string & tool_text,
                                     const std::string & event_label, const std::vector<std::string> & entities) {
            nb::gil_scoped_release rel;
            return s.st().write_tool_output(tool_text, event_label, entities);
        }, nb::arg("tool_text"), nb::arg("event_label") = "", nb::arg("entities") = std::vector<std::string>{})
        .def("read", [](PyStore & s, const std::string & query, const mk::ReadOptions & opts) {
            nb::gil_scoped_release rel;
            return s.st().read(query, opts);
        }, nb::arg("query"), nb::arg("opts") = mk::ReadOptions{})
        .def("build_profile_sections", [](const PyStore & s, int32_t max_user, int32_t max_ai) {
            nb::gil_scoped_release rel;
            return s.st().build_profile_sections(max_user, max_ai);
        }, nb::arg("max_user_items") = 12, nb::arg("max_ai_items") = 6)
        .def("save", [](const PyStore & s, const std::string & path) { nb::gil_scoped_release rel; s.st().save(path); })
        .def("load", [](PyStore & s, const std::string & path) { nb::gil_scoped_release rel; s.st().load(path); });

    // ---- Stage 3: LLM, Ops & Async Session
    nb::class_<mk::LLMConfig>(m, "LLMConfig")
        .def(nb::init<>())
        .def_rw("provider", &mk::LLMConfig::provider)
        .def_rw("base_url", &mk::LLMConfig::base_url)
        .def_rw("model", &mk::LLMConfig::model)
        .def_rw("fast_model", &mk::LLMConfig::fast_model)
        .def_rw("api_key", &mk::LLMConfig::api_key)
        .def_rw("api_key_env", &mk::LLMConfig::api_key_env)
        .def_rw("reasoning_effort", &mk::LLMConfig::reasoning_effort)
        .def_rw("json_schema_mode", &mk::LLMConfig::json_schema_mode)
        .def_rw("extra_headers", &mk::LLMConfig::extra_headers)
        .def_rw("user_agent", &mk::LLMConfig::user_agent)
        .def_rw("timeout_s", &mk::LLMConfig::timeout_s)
        .def_rw("max_retries", &mk::LLMConfig::max_retries)
        .def_rw("min_interval_s", &mk::LLMConfig::min_interval_s)
        .def_rw("use_cache", &mk::LLMConfig::use_cache)
        .def_rw("cache_dir", &mk::LLMConfig::cache_dir)
        .def_rw("audit_path", &mk::LLMConfig::audit_path)
        .def_rw("default_session_id", &mk::LLMConfig::default_session_id)
        .def_rw("enforce_go_billing", &mk::LLMConfig::enforce_go_billing)
        .def_rw("usage_url", &mk::LLMConfig::usage_url);

    nb::class_<mk::LLMResponse>(m, "LLMResponse")
        .def(nb::init<>())
        .def_rw("content", &mk::LLMResponse::content)
        .def_rw("model", &mk::LLMResponse::model)
        .def_rw("finish_reason", &mk::LLMResponse::finish_reason)
        .def_prop_ro("tool_calls_json", [](const mk::LLMResponse & r) { return r.tool_calls.dump(); })
        .def_rw("prompt_tokens", &mk::LLMResponse::prompt_tokens)
        .def_rw("completion_tokens", &mk::LLMResponse::completion_tokens)
        .def_rw("reasoning_tokens", &mk::LLMResponse::reasoning_tokens)
        .def_rw("cached_tokens", &mk::LLMResponse::cached_tokens)
        .def_rw("billing_source", &mk::LLMResponse::billing_source)
        .def_rw("cost", &mk::LLMResponse::cost)
        .def_rw("allowance_usd", &mk::LLMResponse::allowance_usd)
        .def_rw("latency_ms", &mk::LLMResponse::latency_ms)
        .def_rw("from_cache", &mk::LLMResponse::from_cache)
        .def_prop_ro("raw_usage_json", [](const mk::LLMResponse & r) { return r.raw_usage.dump(); });

    nb::class_<mk::ChatRequestOptions>(m, "ChatRequestOptions")
        .def(nb::init<>())
        .def_rw("model", &mk::ChatRequestOptions::model)
        .def_rw("max_tokens", &mk::ChatRequestOptions::max_tokens)
        .def_rw("temperature", &mk::ChatRequestOptions::temperature)
        .def_rw("session_id", &mk::ChatRequestOptions::session_id)
        .def_rw("reasoning_effort", &mk::ChatRequestOptions::reasoning_effort)
        .def_rw("use_cache", &mk::ChatRequestOptions::use_cache)
        .def_rw("tag", &mk::ChatRequestOptions::tag);

    nb::class_<PyLLMClient>(m, "LLMClient", nb::type_slots(pyllm_slots))
        .def(nb::init<const mk::LLMConfig &, nb::object>(), nb::arg("cfg"), nb::arg("override_fn") = nb::none())
        .def_prop_ro("chat_url", [](const PyLLMClient & c) { return c.impl->chat_url(); })
        .def("chat_json_str", [](PyLLMClient & c, const std::string & messages_json,
                                 const mk::ChatRequestOptions & opts,
                                 const std::string & response_format_json,
                                 const std::string & tools_json,
                                 const std::string & tool_choice_json) {
            mk::ChatRequestOptions o = opts;
            if (!response_format_json.empty()) o.response_format = json::parse(response_format_json);
            if (!tools_json.empty()) o.tools = json::parse(tools_json);
            if (!tool_choice_json.empty()) o.tool_choice = json::parse(tool_choice_json);
            json msgs = json::parse(messages_json);
            nb::gil_scoped_release rel;
            return c.impl->chat(msgs, o);
        }, nb::arg("messages_json"), nb::arg("opts") = mk::ChatRequestOptions{},
           nb::arg("response_format_json") = "", nb::arg("tools_json") = "", nb::arg("tool_choice_json") = "")
        .def("chat_structured", [](PyLLMClient & c, const std::string & messages_json,
                                   const std::string & schema_name, const std::string & schema_json,
                                   const mk::ChatRequestOptions & opts) {
            json msgs = json::parse(messages_json);
            json sch = json::parse(schema_json);
            std::pair<std::optional<json>, mk::LLMResponse> pr;
            {
                nb::gil_scoped_release rel;
                pr = c.impl->chat_json(msgs, schema_name, sch, opts);
            }
            std::optional<std::string> obj_str;
            if (pr.first.has_value()) obj_str = pr.first->dump(-1, ' ', false, json::error_handler_t::replace);
            return std::make_pair(obj_str, pr.second);
        }, nb::arg("messages_json"), nb::arg("schema_name"), nb::arg("schema_json"), nb::arg("opts") = mk::ChatRequestOptions{})
        .def("chat_stream", [](PyLLMClient & c, const std::string & messages_json,
                               nb::object on_delta, const mk::ChatRequestOptions & opts) {
            json msgs = json::parse(messages_json);
            mk::LLMClient::StreamDeltaFn cb;
            if (!on_delta.is_none()) {
                cb = [&on_delta](const std::string & delta) {
                    nb::gil_scoped_acquire gil;
                    on_delta(delta);
                };
            }
            nb::gil_scoped_release rel;
            return c.impl->chat_stream(msgs, cb, opts);
        }, nb::arg("messages_json"), nb::arg("on_delta") = nb::none(), nb::arg("opts") = mk::ChatRequestOptions{})
        .def("get_usage_json", [](PyLLMClient & c) {
            nb::gil_scoped_release rel;
            return c.impl->get_usage().dump();
        })
        .def("stats_json", [](const PyLLMClient & c) { return c.impl->stats_json().dump(); });

    nb::class_<mk::Turn>(m, "Turn")
        .def(nb::init<>())
        .def(nb::init<int32_t, std::string, std::string, std::string, int32_t>(),
             nb::arg("day"), nb::arg("user"), nb::arg("assistant") = "", nb::arg("tool") = "", nb::arg("ref") = 0)
        .def_rw("day", &mk::Turn::day)
        .def_rw("user", &mk::Turn::user)
        .def_rw("assistant", &mk::Turn::assistant)
        .def_rw("tool", &mk::Turn::tool)
        .def_rw("ref", &mk::Turn::ref);

    nb::class_<mk::OpsConfig>(m, "OpsConfig")
        .def(nb::init<>())
        .def_rw("evict_chunk", &mk::OpsConfig::evict_chunk)
        .def_rw("k_ctx", &mk::OpsConfig::k_ctx)
        .def_rw("include_core_in_ctx", &mk::OpsConfig::include_core_in_ctx)
        .def_rw("extract_max_tokens", &mk::OpsConfig::extract_max_tokens)
        .def_rw("tool_extract_enabled", &mk::OpsConfig::tool_extract_enabled)
        .def_rw("tool_extract_max_tokens", &mk::OpsConfig::tool_extract_max_tokens)
        .def_rw("tool_fallback_raw", &mk::OpsConfig::tool_fallback_raw)
        .def_rw("sleep_enabled", &mk::OpsConfig::sleep_enabled)
        .def_rw("sleep_max_clusters", &mk::OpsConfig::sleep_max_clusters)
        .def_rw("sleep_max_tokens", &mk::OpsConfig::sleep_max_tokens)
        .def_rw("update_style_focus", &mk::OpsConfig::update_style_focus)
        .def_rw("provenance_check", &mk::OpsConfig::provenance_check)
        .def_rw("provenance_fallback_episodic", &mk::OpsConfig::provenance_fallback_episodic)
        .def_rw("residual_audit_enabled", &mk::OpsConfig::residual_audit_enabled)
        .def_rw("residual_cov_threshold", &mk::OpsConfig::residual_cov_threshold)
        .def_rw("residual_uncovered_ratio", &mk::OpsConfig::residual_uncovered_ratio)
        .def_rw("model", &mk::OpsConfig::model);

    nb::class_<mk::ToolIngestResult>(m, "ToolIngestResult")
        .def_ro("chunk_ids", &mk::ToolIngestResult::chunk_ids)
        .def_ro("fact_ids", &mk::ToolIngestResult::fact_ids)
        .def_ro("fabricated_rejected", &mk::ToolIngestResult::fabricated_rejected);

    nb::class_<mk::MicroBatchResult>(m, "MicroBatchResult")
        .def_ro("per_turn_ids", &mk::MicroBatchResult::per_turn_ids)
        .def_ro("n_ops", &mk::MicroBatchResult::n_ops)
        .def_ro("fabricated_rejected", &mk::MicroBatchResult::fabricated_rejected)
        .def_ro("lock_blocked", &mk::MicroBatchResult::lock_blocked)
        .def_ro("audit_triggered", &mk::MicroBatchResult::audit_triggered)
        .def_ro("audit_ops_added", &mk::MicroBatchResult::audit_ops_added)
        .def_ro("parse_ok", &mk::MicroBatchResult::parse_ok);

    nb::class_<mk::SleepResult>(m, "SleepResult")
        .def_ro("day", &mk::SleepResult::day)
        .def_ro("pressure_before", &mk::SleepResult::pressure_before)
        .def_ro("pressure_after", &mk::SleepResult::pressure_after)
        .def_ro("reached_low_water", &mk::SleepResult::reached_low_water)
        .def_ro("n_clusters", &mk::SleepResult::n_clusters)
        .def_ro("commits", &mk::SleepResult::commits)
        .def_ro("rollbacks", &mk::SleepResult::rollbacks)
        .def_ro("ops_applied", &mk::SleepResult::ops_applied)
        .def_ro("ops_rejected", &mk::SleepResult::ops_rejected)
        .def_ro("evicted", &mk::SleepResult::evicted)
        .def_ro("lineage", &mk::SleepResult::lineage);

    m.def("run_tool_ingest", [](PyLLMClient & llm, const mk::OpsConfig & cfg, PyStore & store,
                                const mk::Turn & turn, const std::string & sid, const std::vector<mk::Turn> & prior) {
        nb::gil_scoped_release rel;
        mk::ToolChannelIngestor ing(llm.impl, cfg);
        return ing.ingest(store.st(), turn, sid, prior);
    }, nb::arg("llm"), nb::arg("cfg"), nb::arg("store"), nb::arg("turn"),
       nb::arg("session_id") = "", nb::arg("prior_context") = std::vector<mk::Turn>{});

    m.def("run_micro_batch", [](PyLLMClient & llm, const mk::OpsConfig & cfg, PyStore & store,
                                const std::vector<mk::Turn> & turns, const std::string & sid, const std::vector<mk::Turn> & prev) {
        nb::gil_scoped_release rel;
        mk::MicroBatchUpdater up(llm.impl, cfg);
        return up.process(store.st(), turns, sid, prev);
    }, nb::arg("llm"), nb::arg("cfg"), nb::arg("store"), nb::arg("turns"),
       nb::arg("session_id") = "", nb::arg("prev_turns") = std::vector<mk::Turn>{});

    m.def("run_sleep", [](PyLLMClient & llm, const mk::OpsConfig & cfg, PyStore & store,
                          std::optional<int32_t> day, const std::vector<std::string> & notes, const std::string & sid) {
        nb::gil_scoped_release rel;
        mk::NightlyConsolidator sl(llm.impl, cfg);
        return sl.sleep(store.st(), day, notes, sid);
    }, nb::arg("llm"), nb::arg("cfg"), nb::arg("store"),
       nb::arg("day") = std::nullopt, nb::arg("recent_user_notes") = std::vector<std::string>{}, nb::arg("session_id") = "");

    nb::class_<mk::SessionConfig>(m, "SessionConfig")
        .def(nb::init<>())
        .def_rw("model", &mk::SessionConfig::model)
        .def_rw("persona_prompt", &mk::SessionConfig::persona_prompt)
        .def_rw("caller_system", &mk::SessionConfig::caller_system)
        .def_rw("window_k", &mk::SessionConfig::window_k)
        .def_rw("profile_max_user", &mk::SessionConfig::profile_max_user)
        .def_rw("profile_max_ai", &mk::SessionConfig::profile_max_ai)
        .def_rw("max_recalled_items", &mk::SessionConfig::max_recalled_items)
        .def_rw("read_token_budget", &mk::SessionConfig::read_token_budget)
        .def_rw("reply_max_tokens", &mk::SessionConfig::reply_max_tokens)
        .def_rw("reply_temperature", &mk::SessionConfig::reply_temperature)
        .def_rw("reply_reasoning_effort", &mk::SessionConfig::reply_reasoning_effort)
        .def_rw("full_context_max_tool_chars", &mk::SessionConfig::full_context_max_tool_chars)
        .def_rw("auto_sleep_enabled", &mk::SessionConfig::auto_sleep_enabled)
        .def_rw("auto_sleep_min_turns", &mk::SessionConfig::auto_sleep_min_turns)
        .def_rw("auto_sleep_pressure", &mk::SessionConfig::auto_sleep_pressure)
        .def_rw("auto_sleep_idle_seconds", &mk::SessionConfig::auto_sleep_idle_seconds)
        .def_rw("session_id", &mk::SessionConfig::session_id);

    nb::class_<mk::RecallPackage>(m, "RecallPackage")
        .def_ro("read", &mk::RecallPackage::read)
        .def_ro("profile", &mk::RecallPackage::profile)
        .def_ro("profile_block", &mk::RecallPackage::profile_block)
        .def_ro("recalled_block", &mk::RecallPackage::recalled_block)
        .def_ro("cache_hit", &mk::RecallPackage::cache_hit);

    nb::class_<mk::ChatResult>(m, "ChatResult")
        .def_ro("reply", &mk::ChatResult::reply)
        .def_ro("model", &mk::ChatResult::model)
        .def_ro("finish_reason", &mk::ChatResult::finish_reason)
        .def_prop_ro("tool_calls_json", [](const mk::ChatResult & r) { return r.tool_calls.dump(); })
        .def_ro("recall", &mk::ChatResult::recall)
        .def_ro("prompt_tokens", &mk::ChatResult::prompt_tokens)
        .def_ro("completion_tokens", &mk::ChatResult::completion_tokens)
        .def_ro("cached_tokens", &mk::ChatResult::cached_tokens)
        .def_ro("reasoning_tokens", &mk::ChatResult::reasoning_tokens)
        .def_ro("latency_ms", &mk::ChatResult::latency_ms)
        .def_ro("from_cache", &mk::ChatResult::from_cache)
        .def_ro("billing_source", &mk::ChatResult::billing_source)
        .def_ro("cost", &mk::ChatResult::cost)
        .def_ro("allowance_usd", &mk::ChatResult::allowance_usd);

    nb::class_<PySession>(m, "Session", nb::type_slots(pysess_slots))
        .def(nb::init<nb::object, nb::object, const mk::SessionConfig &, const mk::OpsConfig &>(),
             nb::arg("store"), nb::arg("llm"), nb::arg("session_cfg") = mk::SessionConfig{}, nb::arg("ops_cfg") = mk::OpsConfig{})
        .def_prop_ro("cur_day", [](const PySession & s) { return s.impl->cur_day(); })
        .def_prop_ro("turn_counter", [](const PySession & s) { return s.impl->turn_counter(); })
        .def_prop_ro("turns_since_sleep", [](const PySession & s) { return s.impl->turns_since_sleep(); })
        .def_prop_ro("last_auto_sleep", [](const PySession & s) { return s.impl->last_auto_sleep(); })
        .def("set_persona_prompt", [](PySession & s, const std::string & p) { s.impl->set_persona_prompt(p); })
        .def("pending_queue_size", [](const PySession & s) { return s.impl->pending_queue_size(); })
        .def("prefetch", [](PySession & s, const std::string & partial_text,
                            std::optional<int32_t> max_items, std::optional<int32_t> token_budget) {
            nb::gil_scoped_release rel;
            s.impl->prefetch(partial_text, max_items, token_budget);
        }, nb::arg("partial_text"), nb::arg("max_items") = std::nullopt, nb::arg("token_budget") = std::nullopt)
        .def("wait_prefetch", [](PySession & s) {
            nb::gil_scoped_release rel;
            s.impl->wait_prefetch();
        })
        .def("pause", [](PySession & s) {
            nb::gil_scoped_release rel;
            s.impl->pause();
        })
        .def("resume", [](PySession & s) {
            nb::gil_scoped_release rel;
            s.impl->resume();
        })
        .def_prop_ro("is_paused", [](const PySession & s) { return s.impl->is_paused(); })
        .def("set_gpu_priority", [](PySession & s, int32_t priority_level) {
            return s.impl->set_gpu_priority(priority_level);
        }, nb::arg("priority_level"))
        .def("set_cpu_affinity", [](PySession & s, const std::vector<int32_t> & cpus, int32_t n_threads) {
            nb::gil_scoped_release rel;
            return s.impl->set_cpu_affinity(cpus, n_threads);
        }, nb::arg("cpus"), nb::arg("n_threads") = 0)
        .def("recall", [](PySession & s, const std::string & q, bool record_hits,
                          std::optional<int32_t> max_items, std::optional<int32_t> token_budget) {
            nb::gil_scoped_release rel;
            return s.impl->recall(q, record_hits, max_items, token_budget);
        }, nb::arg("query"), nb::arg("record_hits") = true, nb::arg("max_items") = std::nullopt, nb::arg("token_budget") = std::nullopt)
        .def("build_messages_json", [](const PySession & s, const std::string & user, const std::string & tool,
                                       const std::vector<mk::ReadHit> & hits, bool include_window) {
            nb::gil_scoped_release rel;
            return s.impl->build_messages(user, tool, hits, include_window).dump(-1, ' ', false, json::error_handler_t::replace);
        }, nb::arg("user"), nb::arg("tool") = "", nb::arg("recalled_hits") = std::vector<mk::ReadHit>{}, nb::arg("include_window") = true)
        .def("ingest_turn_async", [](PySession & s, const std::string & user, const std::string & assistant,
                                     const std::string & tool, std::optional<int32_t> day, bool sleep_on_day_change) {
            nb::gil_scoped_release rel;
            s.impl->ingest_turn_async(user, assistant, tool, day, sleep_on_day_change);
        }, nb::arg("user"), nb::arg("assistant") = "", nb::arg("tool") = "",
           nb::arg("day") = std::nullopt, nb::arg("sleep_on_day_change") = true)
        .def("drain", [](PySession & s) { nb::gil_scoped_release rel; s.impl->drain(); })
        .def("flush", [](PySession & s, bool include_window) {
            nb::gil_scoped_release rel;
            s.impl->flush(include_window);
        }, nb::arg("include_window") = true)
        .def_prop_ro("write_error_count", [](const PySession & s) { return s.impl->write_error_count(); })
        .def_prop_ro("last_write_error", [](const PySession & s) { return s.impl->last_write_error(); })
        .def("advance_day", [](PySession & s, std::optional<int32_t> next_day, bool consolidate) {
            nb::gil_scoped_release rel;
            return s.impl->advance_day(next_day, consolidate);
        }, nb::arg("next_day") = std::nullopt, nb::arg("consolidate") = false)
        .def("sleep_now", [](PySession & s, bool advance_day_after, bool flush_window) {
            nb::gil_scoped_release rel;
            return s.impl->sleep_now(advance_day_after, flush_window);
        }, nb::arg("advance_day") = true, nb::arg("flush_window") = false)
        .def("end_day", [](PySession & s, std::optional<int32_t> next_day) {
            nb::gil_scoped_release rel;
            return s.impl->end_day(next_day);
        }, nb::arg("next_day") = std::nullopt)
        .def("end_session", [](PySession & s) { nb::gil_scoped_release rel; return s.impl->end_session(); })
        .def("ingest_subagent_report", [](PySession & s, const std::string & task, const std::string & report, std::optional<int32_t> day) {
            nb::gil_scoped_release rel;
            return s.impl->ingest_subagent_report(task, report, day);
        }, nb::arg("task"), nb::arg("report"), nb::arg("day") = std::nullopt)
        .def("chat", [](PySession & s, const std::string & user, const std::string & tool,
                        std::optional<int32_t> day, bool record_hits, const std::string & tag, nb::object on_delta,
                        std::optional<std::string> reasoning_effort, std::optional<int32_t> max_tokens) {
            mk::LLMClient::StreamDeltaFn cb;
            if (!on_delta.is_none()) {
                cb = [&on_delta](const std::string & delta) {
                    nb::gil_scoped_acquire gil;
                    on_delta(delta);
                };
            }
            nb::gil_scoped_release rel;
            return s.impl->chat(user, tool, day, record_hits, tag, cb, reasoning_effort, max_tokens);
        }, nb::arg("user"), nb::arg("tool") = "", nb::arg("day") = std::nullopt,
           nb::arg("record_hits") = true, nb::arg("tag") = "chat", nb::arg("on_delta") = nb::none(),
           nb::arg("reasoning_effort") = std::nullopt, nb::arg("max_tokens") = std::nullopt)
        .def("answer_probe", [](PySession & s, const std::string & q, const std::string & tag,
                                std::optional<std::string> reasoning_effort, std::optional<int32_t> max_tokens) {
            nb::gil_scoped_release rel;
            return s.impl->answer_probe(q, tag, reasoning_effort, max_tokens);
        }, nb::arg("query"), nb::arg("tag") = "probe",
           nb::arg("reasoning_effort") = std::nullopt, nb::arg("max_tokens") = std::nullopt)
        .def("save", [](PySession & s, const std::string & path) { nb::gil_scoped_release rel; s.impl->save(path); })
        .def("load", [](PySession & s, const std::string & path) { nb::gil_scoped_release rel; s.impl->load(path); })
        .def("close", &PySession::close);

    m.def("set_gpu_priority", &mk::set_gpu_priority, nb::arg("priority_level"));
    m.def("get_gpu_priority", &mk::get_gpu_priority);
}
