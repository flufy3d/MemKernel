#include "mk_llama.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

NB_MODULE(_native, m) {
    m.doc() = "MemKernel native C++ core (llama.cpp inference & semantic paging kernel)";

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
            std::memcpy(buf, flat.data(), flat.size() * sizeof(float));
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
            std::memcpy(buf, flat.data(), flat.size() * sizeof(float));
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
            std::memcpy(buf, vec.data(), d * sizeof(float));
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
}
