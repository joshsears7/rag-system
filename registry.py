# ruff: noqa: C408  (dict(...) reads better than literals for this table)
"""RAG system map: every first-party module, its stage, what runs it, and every kind of
shared data on the knowledge hub.

Enforced by tests/test_framework.py (every test run) and health_checks.py (daily via
~/stockbot/tools/auditor.py):
  - a .py file not listed here is a HIGH finding (nothing joins the system unannounced)
  - a DORMANT module that live code imports is a finding (wake it deliberately)
  - a hub kind with no real poster or reader is a finding

Excluded from the map (not first-party modules):
  - hf_space/        — vendored deployment copy of demo.py for HuggingFace Space; not part
                       of the importable system; would create a confusing duplicate entry
  - conftest.py      — pytest fixtures, not a system module
  - core/__init__.py, utils/__init__.py, tests/__init__.py — package markers only
  - tests/           — enforcement layer, not system modules; listed in pytest.ini testpaths

Adding a module: list it here first (COMPONENTS, LIBRARIES, or TOOLS). If it computes
something another module could use rather than re-compute, add a HUB_KINDS entry and call
knowledge_hub.post/get in the real producers and consumers. tests/test_framework.py will
fail if a listed poster or reader does not contain the matching call.
"""

STAGES = (
    "ingest",  # document loading, chunking, embedding, deduplication
    "retrieval",  # dense/sparse/hybrid search, reranking, HyDE, caching
    "generation",  # LLM backends, prompt construction, sufficient-context gate
    "technique",  # named retrieval/generation strategies (CoT, RAPTOR, A-RAG, …)
    "conversation",  # multi-turn state, reference resolution
    "evaluation",  # eval harness, RAGAS metrics, benchmarks
    "data",  # feedback loop, embedding fine-tuning, security/audit
    "interface",  # CLI, FastAPI, Streamlit demo
    "observability",  # Prometheus metrics, Langfuse tracing
    "platform",  # config, shared models, registry, hub
    "ops",  # health checks, benchmark scripts
)

# Freshness budgets for hub entries (hours).
HOURS_1 = 1
HOURS_24 = 24
DAYS_7 = 24 * 7

# ── Components: things that run on their own ───────────────────────────────────
# trigger: "manual:<command>" — the system runs on-demand, not on a schedule
# outputs: {path under repo root: max age in hours} for files that must exist and stay fresh
COMPONENTS = {
    "main.py": dict(
        stage="interface",
        trigger="manual:python main.py <command>",
        note="Typer CLI — all commands; no persistent output (stateless per invocation)",
    ),
    "api.py": dict(
        stage="interface",
        trigger="manual:uvicorn api:app",
        note="FastAPI server — 35+ endpoints; no persistent output (stateless per request)",
    ),
    "demo.py": dict(
        stage="interface",
        trigger="manual:streamlit run demo.py",
        note="Streamlit demo UI",
    ),
    "scripts/live_probe.py": dict(
        stage="ops",
        trigger="subprocess:health_checks.py",
        outputs={"data/live_probe.json": HOURS_24},
        note="called by health_checks.py once per day; writes probe result to data/live_probe.json",
    ),
}

# ── Libraries: imported by components and other libraries, never run standalone ─
LIBRARIES = {
    # ingest
    "core/ingestion.py": "ingest",
    "core/document_processor.py": "ingest",
    "utils/chunking.py": "ingest",
    # retrieval
    "core/retrieval.py": "retrieval",
    "core/reranker.py": "retrieval",
    "core/contextual_retrieval.py": "retrieval",
    "core/router.py": "retrieval",
    # generation
    "core/generation.py": "generation",
    "core/sufficient_context.py": "generation",
    "core/token_budget.py": "generation",
    # techniques (named RAG/retrieval strategies — each is a self-contained approach)
    "core/adaptive_rag.py": "technique",
    "core/agent.py": "technique",
    "core/arag.py": "technique",
    "core/brain.py": "technique",
    "core/cot_rag.py": "technique",
    "core/graph_rag.py": "technique",
    "core/light_rag.py": "technique",
    "core/multimodal.py": "technique",
    "core/raptor.py": "technique",
    "core/speculative_rag.py": "technique",
    "core/sql_retrieval.py": "technique",
    "core/ttrag.py": "technique",
    "core/web_search.py": "technique",
    # conversation
    "core/conversation.py": "conversation",
    "core/chat_store.py": "conversation",
    # evaluation
    "core/evaluation.py": "evaluation",
    # data
    "core/feedback.py": "data",
    "core/embedding_finetuner.py": "data",
    "core/security.py": "data",
    # observability
    "core/observability.py": "observability",
    "monitoring.py": "observability",
    # platform
    "config.py": "platform",
    "models.py": "platform",
    "knowledge_hub.py": "platform",
    # ops (not run standalone, but imported by health_checks.py and tests)
    "registry.py": "ops",
}

# ── Tools: run by hand on purpose (benchmarks, eval setup) ────────────────────
TOOLS = {
    "health_checks.py": "run daily by ~/stockbot/tools/auditor.py; read-only health gate",
    "scripts/benchmark_suite.py": "latency/throughput benchmark across retrieval stacks",
    "scripts/beir_benchmark.py": "BEIR named-dataset benchmark (TREC, NFCorpus, etc.)",
    "scripts/eval_setup.py": "CI eval corpus setup — synthetic docs + QA pairs",
}

# ── Dormant: not run, not imported. Kept for reference. ───────────────────────
# (None yet — all first-party .py files are active.)
DORMANT: dict[str, str] = {}

# ── Hub kinds: data that flows from one module to another via knowledge_hub ────
# posted_by / read_by: the exact module paths that call knowledge_hub.post/get for this kind.
# tests/test_framework.py greps each file to verify the calls are present.
HUB_KINDS = {
    "sufficiency_verdict": dict(
        key="collection:question_hash",
        ttl_hours=HOURS_24,
        posted_by=("core/generation.py",),
        read_by=("core/feedback.py", "health_checks.py"),
        note=(
            "Sufficient-context gate result for the most recent query on a collection. "
            "feedback.py uses it to distinguish thumbs-down on a real answer from thumbs-down "
            "on an abstention. health_checks.py flags a sustained abstention rate above 50%."
        ),
    ),
    "eval_summary": dict(
        key="collection",
        ttl_hours=DAYS_7,
        posted_by=("core/evaluation.py",),
        read_by=("health_checks.py",),
        note=(
            "RAGAS-style evaluation results for a collection (faithfulness, recall@k, latency). "
            "health_checks.py flags faithfulness below 2.0/5 or recall@k below 0.5."
        ),
    ),
    "collection_stats": dict(
        key="collection",
        ttl_hours=HOURS_1,
        posted_by=("core/ingestion.py",),
        read_by=("core/router.py", "health_checks.py"),
        note=(
            "Chunk count and embedding model for a collection after each ingest. "
            "router.py uses it to skip a ChromaDB re-query on auto-register. "
            "health_checks.py flags empty collections without opening ChromaDB."
        ),
    ),
}


def all_listed() -> dict:
    out: dict = {}
    for group in (COMPONENTS, LIBRARIES, TOOLS, DORMANT):
        out.update(dict.fromkeys(group, group))
    return out
