import json
from pathlib import Path

from agent_project.graph import build_rag_graph, run_rag_graph
from agent_project.llm import MockClient
from agent_project.rag import (
    build_index,
    chunk_markdown,
    search_knowledge,
    verify_citations,
)


class _KeywordEmbedder:
    """Deterministyczny embedder testowy bez sieci i bez modelu ONNX."""

    model_name = "test-keyword-embedder"
    vocab = (
        "feta",
        "twaróg",
        "oliwa",
        "ryż",
        "lodówka",
        "piekarnik",
        "alergeny",
        "gluten",
        "kaczka",
    )

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vectors.append([1.0 if word in lower else 0.0 for word in self.vocab])
        return vectors


def _mock_reply(text: str = "", tool_calls: list | None = None) -> dict:
    return {
        "text": text,
        "tool_calls": tool_calls or [],
        "finish_reason": "tool_calls" if tool_calls else "stop",
        "model": "mock-model",
        "provider": "mock-provider",
        "latency_ms": 25,
        "usage": {"cost": 0.0, "total_tokens": 40},
    }


# ---------------------------------------------------------------------------
# 1. Retrieval & citation verification tests (independent of LLM)
# ---------------------------------------------------------------------------


def test_chunk_markdown_preserves_sources_and_sections() -> None:
    md = "# Tytuł\n\n## Sekcja A\nTekst A.\n\n## Sekcja B\nTekst B."
    chunks = chunk_markdown("example.md", md)
    assert len(chunks) == 2
    assert chunks[0]["source"] == "example.md"
    assert chunks[0]["section"] == "Sekcja A"
    assert chunks[1]["source"] == "example.md"
    assert chunks[1]["section"] == "Sekcja B"


def test_build_index_and_search_with_deterministic_embedder(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "ser.md").write_text(
        "# Sery\n\n## Feta\nZamiast feta użyj twaróg.", encoding="utf-8"
    )
    (docs_dir / "ryz.md").write_text(
        "# Ryż\n\n## Przechowywanie\nUgotowany ryż trzymaj w lodówka 2 dni.",
        encoding="utf-8",
    )

    embedder = _KeywordEmbedder()
    index_path = tmp_path / "rag_index.json"
    idx = build_index(docs_dir=docs_dir, index_path=index_path, embedder=embedder)
    assert idx["chunk_count"] == 2
    assert index_path.exists()

    hit = search_knowledge(
        "feta twaróg",
        top_k=2,
        relevance_threshold=0.5,
        docs_dir=docs_dir,
        index_path=index_path,
        embedder=embedder,
    )
    assert hit["ok"] is True
    assert hit["status"] == "ok"
    assert hit["results"][0]["source"] == "ser.md"

    miss = search_knowledge(
        "kaczka",
        top_k=2,
        relevance_threshold=0.5,
        docs_dir=docs_dir,
        index_path=index_path,
        embedder=embedder,
    )
    assert miss["ok"] is True
    assert miss["status"] == "low_confidence"
    assert miss["top_score"] == 0.0


def test_real_fastembed_retrieval_hits_expected_docs() -> None:
    feta = search_knowledge("Czym zastąpić ser feta w sałatce greckiej?", top_k=3)
    assert feta["ok"] is True
    assert feta["status"] == "ok"
    assert feta["results"][0]["source"] == "substitutions.md"

    storage = search_knowledge(
        "Jak długo można trzymać ugotowany ryż w lodówce?", top_k=3
    )
    assert storage["ok"] is True
    assert any(r["source"] == "food_storage.md" for r in storage["results"])

    equip = search_knowledge("Który przepis wymaga piekarnika?", top_k=3)
    assert equip["ok"] is True
    assert any(r["source"] == "kitchen_equipment.md" for r in equip["results"])


def test_verify_citations_allows_only_retrieved_sources() -> None:
    ok = verify_citations(
        "Zamiast fety użyj twarogu [substitutions.md].",
        {"substitutions.md", "food_storage.md"},
    )
    assert ok["valid"] is True
    assert ok["valid_citations"] == ["substitutions.md"]

    uncited = verify_citations(
        "Zamiast fety użyj twarogu.",
        {"substitutions.md"},
    )
    assert uncited["valid"] is False

    hallucinated = verify_citations(
        "Użyj sera koziego [fake_cookbook.md].",
        {"substitutions.md"},
    )
    assert hallucinated["valid"] is False
    assert hallucinated["invalid_citations"] == ["fake_cookbook.md"]


# ---------------------------------------------------------------------------
# 2. LangGraph state transitions & generation tests (MockClient)
# ---------------------------------------------------------------------------


def test_graph_mermaid_structure_contains_all_nodes() -> None:
    compiled = build_rag_graph(client=MockClient([]))
    mermaid = compiled.get_graph().draw_mermaid()
    for node_name in (
        "decide",
        "retrieve",
        "domain_tool",
        "verify_citations",
        "finalize_answer",
        "clarify",
        "abstain",
    ):
        assert node_name in mermaid


def test_graph_grounded_answer_with_verified_citations(tmp_path: Path) -> None:
    embedder = _KeywordEmbedder()
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "substitutions.md").write_text(
        "# Zamienniki\n\n## Ser\nZamiast feta użyj twaróg.", encoding="utf-8"
    )
    index_path = tmp_path / "rag_index.json"
    build_index(docs_dir=docs_dir, index_path=index_path, embedder=embedder)

    client = MockClient(
        [
            _mock_reply(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_knowledge",
                        "arguments": json.dumps({"query": "feta twaróg"}),
                    }
                ]
            ),
            _mock_reply(
                text="Zamiast sera feta możesz użyć twarogu [substitutions.md]."
            ),
        ]
    )

    trace_file = tmp_path / "cited.jsonl"
    result = run_rag_graph(
        "Czym zastąpić feta?",
        client=client,
        trace_file=trace_file,
        docs_dir=docs_dir,
        index_path=index_path,
        embedder=embedder,
    )

    assert result["outcome"] == "answered"
    assert result["citation_check"]["valid"] is True
    assert result["citation_check"]["valid_citations"] == ["substitutions.md"]
    assert trace_file.exists()


def test_graph_bounded_second_search_when_first_insufficient(tmp_path: Path) -> None:
    embedder = _KeywordEmbedder()
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "food_storage.md").write_text(
        "# Przechowywanie\n\n## Ryż\nUgotowany ryż trzymaj w lodówka max 2 dni.",
        encoding="utf-8",
    )
    index_path = tmp_path / "rag_index.json"
    build_index(docs_dir=docs_dir, index_path=index_path, embedder=embedder)

    client = MockClient(
        [
            # 1. Słabe zapytanie -> low_confidence
            _mock_reply(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_knowledge",
                        "arguments": json.dumps({"query": "kaczka"}),
                    }
                ]
            ),
            # 2. Agent reformułuje zapytanie i szuka drugi raz
            _mock_reply(
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "search_knowledge",
                        "arguments": json.dumps({"query": "ryż lodówka"}),
                    }
                ]
            ),
            # 3. Odpowiedź z cytowaniem
            _mock_reply(
                text="Ugotowany ryż przechowuj w lodówce do 2 dni [food_storage.md]."
            ),
        ]
    )

    result = run_rag_graph(
        "Jak przechowywać ugotowany ryż?",
        client=client,
        trace_file=tmp_path / "second_search.jsonl",
        docs_dir=docs_dir,
        index_path=index_path,
        embedder=embedder,
    )

    assert result["outcome"] == "answered"
    assert len(result["search_queries"]) == 2
    assert result["citation_check"]["valid"] is True


def test_graph_uses_domain_tool_and_cites_recipes_json(tmp_path: Path) -> None:
    client = MockClient(
        [
            _mock_reply(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "get_recipe",
                        "arguments": json.dumps({"recipe_id": "recipe_4"}),
                    }
                ]
            ),
            _mock_reply(
                text="Makaron aglio e olio zajmuje 12 minut [recipes.json]."
            ),
        ]
    )

    result = run_rag_graph(
        "Ile czasu zajmuje przepis recipe_4?",
        client=client,
        trace_file=tmp_path / "domain_tool.jsonl",
    )

    assert result["outcome"] == "answered"
    assert "recipes.json" in result["retrieved_sources"]
    assert result["tool_observations"][0]["tool"] == "get_recipe"


def test_graph_clarification_branch(tmp_path: Path) -> None:
    client = MockClient(
        [
            _mock_reply(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "ask_clarification",
                        "arguments": json.dumps(
                            {
                                "question": "Jakie składniki masz i ile masz czasu?",
                                "reason": "Brak kryteriów wyboru dania.",
                            }
                        ),
                    }
                ]
            )
        ]
    )

    result = run_rag_graph(
        "Co lepiej ugotować?",
        client=client,
        trace_file=tmp_path / "clarify.jsonl",
    )

    assert result["outcome"] == "clarification_needed"
    assert "składniki" in result["final_answer"]


def test_graph_abstention_branch_names_missing_evidence(tmp_path: Path) -> None:
    embedder = _KeywordEmbedder()
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "food_storage.md").write_text(
        "# Przechowywanie\n\n## Ryż\nUgotowany ryż w lodówka 2 dni.",
        encoding="utf-8",
    )
    index_path = tmp_path / "rag_index.json"
    build_index(docs_dir=docs_dir, index_path=index_path, embedder=embedder)

    client = MockClient(
        [
            _mock_reply(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_knowledge",
                        "arguments": json.dumps({"query": "kaczka"}),
                    }
                ]
            ),
            _mock_reply(
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "abstain",
                        "arguments": json.dumps(
                            {
                                "missing_evidence": (
                                    "przepis i temperatura pieczenia kaczki"
                                ),
                                "explanation": (
                                    "W lokalnej bazie nie ma danych o pieczeniu kaczki."
                                ),
                            }
                        ),
                    }
                ]
            ),
        ]
    )

    result = run_rag_graph(
        "W jakiej temperaturze piec kaczkę?",
        client=client,
        trace_file=tmp_path / "abstain.jsonl",
        docs_dir=docs_dir,
        index_path=index_path,
        embedder=embedder,
    )

    assert result["outcome"] == "abstained"
    assert "kaczki" in result["missing_evidence"]


def test_graph_citation_guard_retries_and_blocks_hallucination(
    tmp_path: Path,
) -> None:
    embedder = _KeywordEmbedder()
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "substitutions.md").write_text(
        "# Zamienniki\n\n## Ser\nZamiast feta użyj twaróg.", encoding="utf-8"
    )
    index_path = tmp_path / "rag_index.json"
    build_index(docs_dir=docs_dir, index_path=index_path, embedder=embedder)

    # Scenariusz A: model najpierw halucynuje niepobrane źródło, po korekcie poprawia
    client_retry = MockClient(
        [
            _mock_reply(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_knowledge",
                        "arguments": json.dumps({"query": "feta"}),
                    }
                ]
            ),
            _mock_reply(text="Użyj twarogu [zmyslone_zrodlo.md]."),
            _mock_reply(text="Użyj twarogu [substitutions.md]."),
        ]
    )

    ok_res = run_rag_graph(
        "Czym zastąpić feta?",
        client=client_retry,
        trace_file=tmp_path / "retry_ok.jsonl",
        docs_dir=docs_dir,
        index_path=index_path,
        embedder=embedder,
    )
    assert ok_res["outcome"] == "answered"
    assert ok_res["citation_check"]["valid"] is True

    # Scenariusz B: model nie podaje źródeł mimo korekty -> graf bezpiecznie wstrzymuje
    client_fail = MockClient(
        [
            _mock_reply(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_knowledge",
                        "arguments": json.dumps({"query": "feta"}),
                    }
                ]
            ),
            _mock_reply(text="Użyj twarogu bez cytowania."),
            _mock_reply(text="Nadal bez cytowania [nieistniejacy.md]."),
        ]
    )

    abstained_res = run_rag_graph(
        "Czym zastąpić feta?",
        client=client_fail,
        trace_file=tmp_path / "retry_abstain.jsonl",
        docs_dir=docs_dir,
        index_path=index_path,
        embedder=embedder,
    )
    assert abstained_res["outcome"] == "abstained"
    assert abstained_res["citation_check"]["valid"] is False


def test_eval_dataset_meets_checkpoint_requirements() -> None:
    from agent_project.eval_rag import load_eval_questions

    questions = load_eval_questions()
    assert len(questions) >= 10
    unanswerable = [q for q in questions if q["category"] == "unanswerable"]
    assert len(unanswerable) >= 3


def test_retrieve_hides_low_confidence_chunks_and_prompts_second_search(
    tmp_path: Path,
) -> None:
    embedder = _KeywordEmbedder()
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "kitchen_equipment.md").write_text(
        "# Sprzęt\n\n## Piekarnik\nZapiekanka wymaga piekarnik.", encoding="utf-8"
    )
    index_path = tmp_path / "rag_index.json"
    build_index(docs_dir=docs_dir, index_path=index_path, embedder=embedder)

    captured_tool_msgs: list[dict] = []

    class _InspectingMockClient(MockClient):
        def complete(self, messages, tools=None):
            for msg in messages:
                if msg.get("role") == "tool":
                    captured_tool_msgs.append(json.loads(msg["content"]))
            return super().complete(messages, tools)

    client = _InspectingMockClient(
        [
            _mock_reply(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_knowledge",
                        "arguments": json.dumps({"query": "kaczka"}),
                    }
                ]
            ),
            _mock_reply(
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "search_knowledge",
                        "arguments": json.dumps({"query": "piekarnik"}),
                    }
                ]
            ),
            _mock_reply(
                text="Zapiekanka wymaga piekarnika [kitchen_equipment.md]."
            ),
        ]
    )

    res = run_rag_graph(
        "Który przepis wymaga piekarnika?",
        client=client,
        trace_file=tmp_path / "second_search_hint.jsonl",
        docs_dir=docs_dir,
        index_path=index_path,
        embedder=embedder,
    )

    assert res["outcome"] == "answered"
    assert len(res["search_queries"]) == 2
    first_obs = captured_tool_msgs[0]
    assert first_obs["status"] == "low_confidence"
    assert first_obs["results"] == []
    assert "next_step_hint" in first_obs


