#include "mk_llama.hpp"
#include "mk_store.hpp"
#include "mk_text.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_set.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <memory>

namespace nb = nanobind;

namespace {

// GC-aware wrapper around mk::Store so Python cyclic GC can traverse & break cycles
// between Store and Python host callback objects (tok, emb, rr).
struct PyStore {
    std::unique_ptr<mk::Store> impl;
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
                if (!out.empty()) {
                    std::memcpy(out.data(), view.data(), out.size() * sizeof(float));
                }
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

        impl = std::make_unique<mk::Store>(cfg, std::move(p));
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
        PyStore * p = nb::inst_ptr<PyStore>(self);
        p->clear_py_refs();
    }
    return 0;
}

PyType_Slot pystore_slots[] = {
    {Py_tp_traverse, (void *) pystore_tp_traverse},
    {Py_tp_clear,    (void *) pystore_tp_clear},
    {0, nullptr}
};

}  // namespace

NB_MODULE(_native, m) {
    m.doc() = "MemKernel native C++ core (llama.cpp inference & fixed-byte semantic paging kernel)";

    // ---- Custom exception types
    auto exc_store = nb::exception<mk::StoreError>(m, "StoreError");
    nb::exception<mk::InvariantError>(m, "InvariantError", PyExc_AssertionError);
    nb::exception<mk::SourceLockError>(m, "SourceLockError", exc_store);
    nb::exception<mk::WriteRejectedError>(m, "WriteRejectedError", exc_store);
    nb::exception<mk::TxBudgetError>(m, "TxBudgetError", exc_store);

    // ---- Text primitives
    m.def("clean_text", &mk::clean_text);
    m.def("norm_key", &mk::norm_key);
    m.def("neutralize_xml", &mk::neutralize_xml);
    m.def("extract_hard_literals", &mk::extract_hard_literals);
    m.def("truncate_bytes_utf8", &mk::truncate_bytes_utf8);
    m.def("sha256_text", &mk::sha256_text);

    // ---- GPU / llama.cpp inference (Stage 1)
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
            {
                nb::gil_scoped_release rel;
                flat = self.embed_full(texts, is_query);
            }
            const size_t n = texts.size();
            const size_t d = static_cast<size_t>(self.full_dim());
            float * buf = new float[flat.size()];
            if (!flat.empty()) std::memcpy(buf, flat.data(), flat.size() * sizeof(float));
            nb::capsule owner(buf, [](void * p) noexcept { delete[] static_cast<float *>(p); });
            return nb::ndarray<nb::numpy, float, nb::ndim<2>>(buf, {n, d}, owner);
        }, nb::arg("texts"), nb::arg("is_query") = false)
        .def("embed_docs", [](mk::LlamaEmbedder & self, const std::vector<std::string> & texts, int32_t dim) {
            std::vector<float> flat;
            {
                nb::gil_scoped_release rel;
                flat = self.embed_docs(texts, dim);
            }
            const size_t n = texts.size();
            const size_t d = static_cast<size_t>(dim > 0 ? dim : self.full_dim());
            float * buf = new float[flat.size()];
            if (!flat.empty()) std::memcpy(buf, flat.data(), flat.size() * sizeof(float));
            nb::capsule owner(buf, [](void * p) noexcept { delete[] static_cast<float *>(p); });
            return nb::ndarray<nb::numpy, float, nb::ndim<2>>(buf, {n, d}, owner);
        }, nb::arg("texts"), nb::arg("dim") = mk::kEmbedDefaultDim)
        .def("embed_query", [](mk::LlamaEmbedder & self, const std::string & text, int32_t dim) {
            std::vector<float> vec;
            {
                nb::gil_scoped_release rel;
                vec = self.embed_query(text, dim);
            }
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
        .def("score", [](mk::LlamaReranker & self,
                         const std::string & query,
                         const std::vector<std::string> & docs,
                         const std::string & instruction) {
            nb::gil_scoped_release rel;
            return self.score(query, docs, instruction);
        }, nb::arg("query"), nb::arg("docs"), nb::arg("instruction") = mk::kRerankDefaultInstruction)
        .def("set_threads", &mk::LlamaReranker::set_threads);

    // ---- Store Config, Layout & Read/Profile structs (Stage 2)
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
        .def_rw("read_token_budget", &mk::StoreConfig::read_token_budget)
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

    // ---- Native Store (GC-aware wrapper)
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
                text,
                static_cast<mk::ItemKind>(kind),
                static_cast<mk::ItemSrc>(src),
                static_cast<mk::ItemOwner>(owner),
                static_cast<mk::ItemTier>(tier),
                entities, parent_event, flags, index_vec, protect
            );
        }, nb::arg("text"), nb::arg("kind") = 2, nb::arg("src") = 0, nb::arg("owner") = 0, nb::arg("tier") = 1,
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
                target_ids, new_text,
                static_cast<mk::ItemSrc>(src),
                static_cast<mk::ItemOwner>(owner),
                static_cast<mk::ItemTier>(tier),
                entities,
                static_cast<mk::ItemKind>(kind),
                is_merge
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
        .def("save", [](const PyStore & s, const std::string & path) {
            nb::gil_scoped_release rel;
            s.st().save(path);
        })
        .def("load", [](PyStore & s, const std::string & path) {
            nb::gil_scoped_release rel;
            s.st().load(path);
        });
}
