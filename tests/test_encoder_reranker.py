"""Tests for native C++ bidirectional encoder reranker support & fast-rerank config profile."""
from __future__ import annotations

from pathlib import Path

import pytest

from memkernel.config import MemKernelConfig
from memkernel.embed import LlamaCppEmbedder, LlamaCppReranker, LlamaCppTokenizer, resolve_gguf_path
from memkernel.store import ItemKind, ItemOwner, ItemSrc, ItemTier, MemKernelStore

REPO_ROOT = Path(__file__).resolve().parents[1]
FAST_CFG_PATH = REPO_ROOT / "configs" / "fast_rerank_128kb.json"
DEFAULT_CFG_PATH = REPO_ROOT / "configs" / "default_128kb.json"
ENCODER_GGUF = "jina-reranker-v2-base-multilingual-q8_0.gguf"
EMBED_GGUF = "qwen3-embedding-0.6b-q8_0.gguf"


def _has_local_gguf(name: str) -> bool:
    try:
        return resolve_gguf_path(name).is_file()
    except Exception:
        return False


def test_default_config_stays_apache_qwen3() -> None:
    """Default config must remain 100% Apache-2.0 Qwen3-0.6B with original gate thresholds."""
    cfg = MemKernelConfig.from_file(DEFAULT_CFG_PATH)
    assert cfg.retrieval.embed_model == "qwen3-embedding-0.6b-q8_0.gguf"
    assert cfg.retrieval.rerank_model == "qwen3-reranker-0.6b-q8_0.gguf"
    assert cfg.store.tau_rel == pytest.approx(0.05)
    assert cfg.store.tau_gate == pytest.approx(0.10)


def test_fast_rerank_preset() -> None:
    cfg = MemKernelConfig.from_file(FAST_CFG_PATH)
    assert cfg.retrieval.embed_model == EMBED_GGUF
    assert cfg.retrieval.rerank_model == ENCODER_GGUF
    assert cfg.retrieval.rerank_chunk_size == 16
    assert cfg.store.tau_rel == pytest.approx(0.25)
    assert cfg.store.tau_gate == pytest.approx(0.35)
    assert cfg.store.use_dual_judge_gate is True
    assert cfg.store.ood_dense_floor == pytest.approx(0.45)


@pytest.mark.skipif(
    not (_has_local_gguf(EMBED_GGUF) and _has_local_gguf(ENCODER_GGUF)),
    reason="Requires local qwen3-embedding-0.6b-q8_0.gguf and jina-reranker-v2-base-multilingual-q8_0.gguf",
)
def test_native_encoder_reranker_end_to_end() -> None:
    """Verify native C++ bidirectional encoder detection, sigmoid calibration, chunking, and Store gate."""
    cfg = MemKernelConfig.from_file(FAST_CFG_PATH)
    emb = LlamaCppEmbedder(cfg.retrieval.embed_model, n_gpu_layers=999, lazy=False, use_cache=False)
    rr = LlamaCppReranker(
        cfg.retrieval.rerank_model,
        n_gpu_layers=999,
        chunk_size=4,  # intentionally smaller than 6 docs to exercise multi-chunk loop
        lazy=False,
        use_cache=False,
    )
    try:
        assert rr.is_encoder is True
        assert rr.model_arch in {"bert", "jina-bert-v2", "xlm-roberta"}
        assert rr.prewarm() == pytest.approx(0.0)
        assert rr.stats()["is_encoder"] is True
        assert rr.stats()["model_arch"] == rr.model_arch

        docs = [
            "svc-auth listens on port 54321 and requires TLS 1.3.",
            "User prefers dark mode and concise answers.",
            "生产环境数据库连接池上限设为 64，空闲回收超时 300 秒。",
            "Lunch today was a tasty noodle bowl.",
            "TLS certificates must be rotated every 90 days.",
            "今天下午的咖啡稍微有点苦，下次换拿铁。",
        ]
        # Multi-chunk scoring (> chunk_size=4)
        en_scores = rr.score("Which port does svc-auth listen on?", docs)
        assert len(en_scores) == len(docs)
        assert all(0.0 <= s <= 1.0 for s in en_scores)
        assert en_scores[0] > 0.65
        assert max(en_scores[1:]) < 0.35

        # Cached repeat must return identical scores regardless of instruction string (encoder ignores instruction)
        en_scores_cached = rr.score("Which port does svc-auth listen on?", docs, instruction="different instruction")
        assert en_scores_cached == pytest.approx(en_scores, abs=1e-6)

        # Bilingual Chinese relevance
        zh_scores = rr.score("生产数据库连接池最多开多少个连接？", docs)
        assert zh_scores[2] > 0.60
        assert zh_scores[2] == max(zh_scores)

        # Native C++ Store path (calibrated zero-inject gate)
        tok = LlamaCppTokenizer(emb)
        st = MemKernelStore(tok, emb, rr, config=cfg.store)
        for text in docs:
            st.write_item(text, kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER, tier=ItemTier.DURABLE)

        hits_en = st.read("Which port does svc-auth listen on?", max_items=3, use_reranker=True)
        assert hits_en and "54321" in hits_en[0].text
        assert hits_en[0].rerank_score >= cfg.store.tau_gate

        hits_zh = st.read("生产数据库连接池最多开多少个连接？", max_items=3, use_reranker=True)
        assert hits_zh and "64" in hits_zh[0].text
        assert hits_zh[0].rerank_score >= cfg.store.tau_gate

        # Hard negative & same-entity adversarial negatives must ALL be blocked (zero injection)
        adv_negs = [
            "What is the Kubernetes ingress timeout setting?",
            "Which database engine does svc-auth use?",
            "生产环境 PostgreSQL 的慢查询阈值是多少毫秒？",
            "微信小程序审核驳回后的加急申诉流程是什么？",
        ]
        for q_neg in adv_negs:
            assert st.read(q_neg, max_items=3, use_reranker=True) == [], f"false positive on {q_neg!r}"

        # Contrast: verify dual-judge gate materially suppresses same-entity mismatch vs raw reranker
        cfg_raw = MemKernelConfig.from_file(FAST_CFG_PATH).store
        cfg_raw.use_dual_judge_gate = False
        cfg_raw.tau_rel = 0.0
        cfg_raw.tau_gate = 0.0
        st_raw = MemKernelStore(tok, emb, rr, config=cfg_raw)
        for text in docs:
            st_raw.write_item(text, kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER, tier=ItemTier.DURABLE)
        raw_pg = st_raw.read("生产环境 PostgreSQL 的慢查询阈值是多少毫秒？", max_items=1, use_reranker=True)
        cfg_dj_open = MemKernelConfig.from_file(FAST_CFG_PATH).store
        cfg_dj_open.tau_rel = 0.0
        cfg_dj_open.tau_gate = 0.0
        st_dj = MemKernelStore(tok, emb, rr, config=cfg_dj_open)
        for text in docs:
            st_dj.write_item(text, kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER, tier=ItemTier.DURABLE)
        dj_pg = st_dj.read("生产环境 PostgreSQL 的慢查询阈值是多少毫秒？", max_items=1, use_reranker=True)
        assert raw_pg and dj_pg
        assert dj_pg[0].rerank_score < raw_pg[0].rerank_score - 0.15
    finally:
        rr.close()
        emb.close()


@pytest.mark.skipif(
    not (_has_local_gguf(EMBED_GGUF) and _has_local_gguf(ENCODER_GGUF)),
    reason="Requires local qwen3-embedding-0.6b-q8_0.gguf and jina-reranker-v2-base-multilingual-q8_0.gguf",
)
def test_anchor_gate_blocks_pure_hangul_entity_mismatch() -> None:
    """Pure-Hangul queries must count as CJK so a leading ASCII entity (Postgres) is a soft anchor.

    Regression: CJK detection once covered only U+4000-9FFF, so Korean queries kept the English-only
    capitalization rule and let a MySQL fact answer a Postgres question.
    """
    cfg = MemKernelConfig.from_file(FAST_CFG_PATH)
    emb = LlamaCppEmbedder(cfg.retrieval.embed_model, n_gpu_layers=999, lazy=False, use_cache=False)
    rr = LlamaCppReranker(cfg.retrieval.rerank_model, n_gpu_layers=999, chunk_size=16, lazy=False, use_cache=False)
    try:
        st = MemKernelStore(LlamaCppTokenizer(emb), emb, rr, config=cfg.store)
        for text in ("MySQL 연결 풀의 최대 크기는 50이다.", "Kafka 파티션 수는 12개이고 보존 기간은 7일이다."):
            st.write_item(text, kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER, tier=ItemTier.DURABLE)
        assert st.read("Postgres 연결 풀의 최대 크기는 얼마인가요?", max_items=3, use_reranker=True) == []
        hits = st.read("MySQL 연결 풀의 최대 크기는 얼마인가요?", max_items=3, use_reranker=True)
        assert hits and "50" in hits[0].text
    finally:
        rr.close()
        emb.close()


@pytest.mark.skipif(
    not (_has_local_gguf(EMBED_GGUF) and _has_local_gguf(ENCODER_GGUF)),
    reason="Requires local qwen3-embedding-0.6b-q8_0.gguf and jina-reranker-v2-base-multilingual-q8_0.gguf",
)
def test_anchor_gate_ignores_abbreviation_anchors_and_blocks_same_relation_negative() -> None:
    """Abbreviations (k8s, PG, JS, TS) must not be literal anchors; same-relation negatives stay blocked.

    Regression: the soft-anchor extractor treated short acronyms as literal anchors, so a doc that
    spells the term out (Kubernetes, PostgreSQL, JavaScript, TypeScript) was penalized for not
    containing the abbreviation.
    """
    cfg = MemKernelConfig.from_file(FAST_CFG_PATH)
    emb = LlamaCppEmbedder(cfg.retrieval.embed_model, n_gpu_layers=999, lazy=False, use_cache=False)
    rr = LlamaCppReranker(cfg.retrieval.rerank_model, n_gpu_layers=999, chunk_size=16, lazy=False, use_cache=False)
    docs = [
        "The production cluster runs on Kubernetes 1.29 with three control-plane nodes.",
        "我们的主数据库是 PostgreSQL 16，部署在 db-prod-01 上。",
        "The frontend is written in TypeScript with React 19.",
        "The JavaScript interview with Stripe is scheduled for March 3.",
        "CI pipelines run on GitHub Actions; the nightly job starts at 02:00 UTC.",
    ]
    kw = dict(kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER, tier=ItemTier.DURABLE)
    try:
        st = MemKernelStore(LlamaCppTokenizer(emb), emb, rr, config=cfg.store)
        st.write_items(docs, **kw)
        for q, want in [
            ("How many control plane nodes does the k8s cluster have?", "control-plane"),
            ("生产集群用的 k8s 是哪个版本？", "1.29"),
            ("Which PG version is the primary database?", "PostgreSQL 16"),
            ("TS 前端用的什么框架？", "React"),
            ("When is my JS interview?", "March 3"),
        ]:
            hits = st.read(q, max_items=3, use_reranker=True)
            assert hits and want in hits[0].text, f"abbreviation anchor dropped a valid hit: {q!r}"
        assert st.read("GitLab CI 的夜间任务几点跑？", max_items=3, use_reranker=True) == []
    finally:
        rr.close()
        emb.close()


@pytest.mark.skipif(
    not (_has_local_gguf(EMBED_GGUF) and _has_local_gguf(ENCODER_GGUF)),
    reason="Requires local qwen3-embedding-0.6b-q8_0.gguf and jina-reranker-v2-base-multilingual-q8_0.gguf",
)
def test_write_items_matches_write_item_loop() -> None:
    """write_items() only batches the embedding; ids, texts, and read results must equal a write_item loop."""
    cfg = MemKernelConfig.from_file(FAST_CFG_PATH)
    emb = LlamaCppEmbedder(cfg.retrieval.embed_model, n_gpu_layers=999, lazy=False, use_cache=False)
    rr = LlamaCppReranker(cfg.retrieval.rerank_model, n_gpu_layers=999, chunk_size=16, lazy=False, use_cache=False)
    kw = dict(kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER, tier=ItemTier.DURABLE)
    texts = [f"服务 svc-{i} 监听端口 {40000 + i}，超时 {i} 秒。" for i in range(70)] + ["", "  "]  # >2 batches + blanks
    try:
        tok = LlamaCppTokenizer(emb)
        a = MemKernelStore(tok, emb, rr, config=cfg.store)
        b = MemKernelStore(tok, emb, rr, config=cfg.store)
        assert a.write_items([], **kw) == []
        ids_a = [a.write_item(t, **kw) for t in texts if t.strip()]
        ids_b = b.write_items([t for t in texts if t.strip()], **kw)
        assert ids_a == ids_b
        q = "svc-37 监听哪个端口"
        ha, hb = a.read(q, max_items=3, use_reranker=True), b.read(q, max_items=3, use_reranker=True)
        assert ha and hb and ha[0].text == hb[0].text and "40037" in hb[0].text
        assert a.read("今天天气怎样", use_reranker=True) == b.read("今天天气怎样", use_reranker=True) == []
        # index_vec=False must skip the embedding warm-up and still write
        assert len(b.write_items(["仅文本记录 alpha"], index_vec=False, **kw)) == 1
    finally:
        rr.close()
        emb.close()
