"""Stateful LangGraph workflow with FastEmbed RAG, tools, citations, and abstention."""

import json
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agent_project.llm import ModelClient, is_broken_reply
from agent_project.main import execute_tool_call, get_default_client
from agent_project.rag import (
    DEFAULT_RELEVANCE_THRESHOLD,
    DOCS_DIR,
    INDEX_PATH,
    Embedder,
    search_knowledge,
    verify_citations,
)
from agent_project.tools import TOOL_REGISTRY
from agent_project.tracing import append_trace

GRAPH_DOMAIN_TOOLS: tuple[str, ...] = (
    "search_recipes",
    "get_recipe",
    "list_meal_plan",
)


class SearchKnowledgeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        description="Konkretne pytanie lub fraza do wyszukania w bazie wiedzy."
    )
    top_k: int = Field(
        default=3,
        description="Liczba fragmentów do pobrania (od 1 do 5).",
    )

    @field_validator("query", mode="before")
    @classmethod
    def _validate_query(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Pole 'query' musi być niepustym tekstem.")
        return value.strip()

    @field_validator("top_k", mode="before")
    @classmethod
    def _validate_top_k(cls, value: Any) -> int:
        if value is None:
            return 3
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not (1 <= value <= 5)
        ):
            raise ValueError("Pole 'top_k' musi być liczbą całkowitą z zakresu 1–5.")
        return value


class AskClarificationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        description="Krótkie pytanie doprecyzowujące do użytkownika po polsku."
    )
    reason: str = Field(
        default="",
        description="Dlaczego intencja użytkownika jest niejednoznaczna.",
    )

    @field_validator("question", mode="before")
    @classmethod
    def _validate_question(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Pole 'question' musi być niepustym tekstem.")
        return value.strip()


class AbstainInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    missing_evidence: str = Field(
        description="Nazwa lub opis konkretnej informacji, której brakuje w bazie."
    )
    explanation: str = Field(
        default="",
        description=(
            "Krótkie wyjaśnienie dla użytkownika po polsku, "
            "dlaczego nie można odpowiedzieć."
        ),
    )

    @field_validator("missing_evidence", mode="before")
    @classmethod
    def _validate_non_empty(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Pole 'missing_evidence' musi być niepustym tekstem.")
        return value.strip()

    @field_validator("explanation", mode="before")
    @classmethod
    def _validate_explanation(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()


def _schema_without_title(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema.pop("title", None)
    return schema


def _build_graph_tools() -> list[dict[str, Any]]:
    """Buduje listę narzędzi dostępnych dla węzła decyzyjnego grafu."""
    tools_list: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "search_knowledge",
                "description": (
                    "Przeszukuje lokalne dokumenty wiedzy kulinarnej (zamienniki, "
                    "czasy gotowania, przechowywanie, alergeny, sprzęt). "
                    "Zawsze przekazuj pełne pytanie po polsku (nie skracaj do "
                    "jednego słowa). Możesz wywołać ponownie z innym zapytaniem, "
                    "jeśli pierwsze wyszukiwanie nie dało pełnych dowodów."
                ),
                "parameters": _schema_without_title(SearchKnowledgeInput),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ask_clarification",
                "description": (
                    "Użyj, gdy prośba użytkownika jest zbyt ogólna lub "
                    "niejednoznaczna i wymaga doprecyzowania."
                ),
                "parameters": _schema_without_title(AskClarificationInput),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "abstain",
                "description": (
                    "Użyj, gdy po przeszukaniu bazy brakuje wiarygodnych dowodów "
                    "do odpowiedzi (np. kalorie, indeks glikemiczny, diety "
                    "medyczne, dania spoza bazy). Wskaż dokładnie, czego brakuje."
                ),
                "parameters": _schema_without_title(AbstainInput),
            },
        },
    ]

    for name in GRAPH_DOMAIN_TOOLS:
        spec = TOOL_REGISTRY[name]
        tools_list.append(
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": _schema_without_title(spec.input_model),
                },
            }
        )
    return tools_list


GRAPH_TOOLS: list[dict[str, Any]] = _build_graph_tools()


class RagGraphState(TypedDict):
    user_query: str
    messages: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    retrieved_sources: list[str]
    search_queries: list[str]
    tool_observations: list[dict[str, Any]]
    pending_call: dict[str, Any] | None
    next_route: str
    draft_answer: str
    citation_check: dict[str, Any]
    citation_retries: int
    clarification_question: str
    missing_evidence: str
    abstain_explanation: str
    final_answer: str
    outcome: str
    steps_taken: int
    max_steps: int
    max_searches: int
    total_tokens: int
    total_cost: float
    total_latency_ms: int


def _parse_args(raw: Any) -> tuple[bool, str | None, dict[str, Any]]:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return False, f"Błąd parsowania JSON: {exc}", {}
    elif isinstance(raw, dict):
        parsed = raw
    else:
        return False, "Argumenty muszą być obiektem JSON.", {}
    if not isinstance(parsed, dict):
        return False, "Argumenty muszą być słownikiem JSON.", {}
    return True, None, parsed


def _validate_pydantic(
    model: type[BaseModel], raw_args: Any
) -> tuple[bool, str | None, dict[str, Any]]:
    ok, err, parsed = _parse_args(raw_args)
    if not ok:
        return False, err, {}
    try:
        validated = model.model_validate(parsed)
    except ValidationError as exc:
        parts = []
        for item in exc.errors():
            loc = ".".join(str(p) for p in item.get("loc", ()))
            parts.append(f"{loc}: {item['msg']}" if loc else item["msg"])
        return False, "; ".join(parts), {}
    return True, None, validated.model_dump()


def _source_for_domain_tool(tool_name: str) -> str:
    if tool_name == "list_meal_plan":
        return "meal_plan.json"
    return "recipes.json"


def build_rag_graph(
    client: ModelClient,
    trace_file: Path | None = None,
    docs_dir: Path = DOCS_DIR,
    index_path: Path = INDEX_PATH,
    embedder: Embedder | None = None,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
):
    """Buduje i kompiluje jawny graf stanów LangGraph dla agenta RAG."""

    def _trace(event: str, payload: dict[str, Any]) -> None:
        if trace_file is not None:
            append_trace(trace_file, event, payload)

    def decide_node(state: RagGraphState) -> dict[str, Any]:
        if state["steps_taken"] >= state["max_steps"]:
            return {
                "next_route": "end",
                "outcome": "step_limit_reached",
                "final_answer": (
                    "Przekroczono maksymalny limit kroków decyzyjnych bez "
                    "uzyskania pełnej, zweryfikowanej odpowiedzi."
                ),
            }

        step_index = state["steps_taken"]
        response = client.complete(messages=state["messages"], tools=GRAPH_TOOLS)
        _trace(f"step_{step_index}_decide", response)

        usage = response.get("usage") or {}
        total_tokens = state["total_tokens"] + int(usage.get("total_tokens") or 0)
        total_cost = state["total_cost"] + float(usage.get("cost") or 0.0)
        total_latency_ms = state["total_latency_ms"] + int(
            response.get("latency_ms") or 0
        )

        text = response.get("text") or ""
        tool_calls = response.get("tool_calls") or []

        if is_broken_reply(text, tool_calls):
            return {
                "steps_taken": step_index + 1,
                "total_tokens": total_tokens,
                "total_cost": total_cost,
                "total_latency_ms": total_latency_ms,
                "next_route": "end",
                "outcome": "error",
                "final_answer": "",
            }

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": text}
        if tool_calls:
            primary_call = tool_calls[0]
            assistant_msg["tool_calls"] = [
                {
                    "id": primary_call["id"],
                    "type": "function",
                    "function": {
                        "name": primary_call["name"],
                        "arguments": (
                            primary_call["arguments"]
                            if isinstance(primary_call["arguments"], str)
                            else json.dumps(primary_call["arguments"])
                        ),
                    },
                }
            ]
        messages = [*state["messages"], assistant_msg]

        if not tool_calls:
            return {
                "messages": messages,
                "steps_taken": step_index + 1,
                "total_tokens": total_tokens,
                "total_cost": total_cost,
                "total_latency_ms": total_latency_ms,
                "draft_answer": text,
                "pending_call": None,
                "next_route": "verify_citations",
            }

        primary_call = tool_calls[0]
        tool_name = primary_call["name"]

        if tool_name == "search_knowledge":
            if len(state["search_queries"]) >= state["max_searches"]:
                # Ograniczenie liczby wyszukiwań (bounded search)
                if not state["retrieved_sources"]:
                    return {
                        "messages": messages,
                        "steps_taken": step_index + 1,
                        "total_tokens": total_tokens,
                        "total_cost": total_cost,
                        "total_latency_ms": total_latency_ms,
                        "missing_evidence": (
                            "Wyczerpano limit wyszukiwań w bazie wiedzy bez "
                            "znalezienia wystarczających dowodów."
                        ),
                        "abstain_explanation": (
                            "Nie udało się znaleźć wystarczających informacji "
                            "w dostępnych dokumentach po maksymalnej liczbie "
                            "wyszukiwań."
                        ),
                        "next_route": "abstain",
                    }
                limit_msg = {
                    "role": "tool",
                    "tool_call_id": primary_call["id"],
                    "content": json.dumps(
                        {
                            "ok": False,
                            "status": "search_limit_reached",
                            "error": (
                                "Osiągnięto limit wyszukiwań. Odpowiedz na "
                                "podstawie zebranych źródeł z cytowaniami "
                                "albo wywołaj 'abstain'."
                            ),
                        },
                        ensure_ascii=False,
                    ),
                }
                return {
                    "messages": [*messages, limit_msg],
                    "steps_taken": step_index + 1,
                    "total_tokens": total_tokens,
                    "total_cost": total_cost,
                    "total_latency_ms": total_latency_ms,
                    "pending_call": None,
                    "next_route": "decide",
                }
            route = "retrieve"
        elif tool_name in GRAPH_DOMAIN_TOOLS:
            route = "domain_tool"
        elif tool_name == "ask_clarification":
            route = "clarify"
        elif tool_name == "abstain":
            route = "abstain"
        else:
            err_msg = {
                "role": "tool",
                "tool_call_id": primary_call["id"],
                "content": json.dumps(
                    {
                        "ok": False,
                        "status": "validation_error",
                        "error": f"Nieznane narzędzie grafu: '{tool_name}'.",
                    },
                    ensure_ascii=False,
                ),
            }
            return {
                "messages": [*messages, err_msg],
                "steps_taken": step_index + 1,
                "total_tokens": total_tokens,
                "total_cost": total_cost,
                "total_latency_ms": total_latency_ms,
                "pending_call": None,
                "next_route": "decide",
            }

        return {
            "messages": messages,
            "steps_taken": step_index + 1,
            "total_tokens": total_tokens,
            "total_cost": total_cost,
            "total_latency_ms": total_latency_ms,
            "pending_call": primary_call,
            "next_route": route,
        }

    def retrieve_node(state: RagGraphState) -> dict[str, Any]:
        call = state["pending_call"]
        assert call is not None
        valid, err_msg, parsed = _validate_pydantic(
            SearchKnowledgeInput, call.get("arguments", "{}")
        )

        if not valid:
            result: dict[str, Any] = {
                "ok": False,
                "status": "validation_error",
                "error": err_msg,
                "results": [],
            }
            new_queries = state["search_queries"]
            retrieved_chunks = state["retrieved_chunks"]
            retrieved_sources = state["retrieved_sources"]
        else:
            result = search_knowledge(
                query=parsed["query"],
                top_k=parsed["top_k"],
                relevance_threshold=relevance_threshold,
                docs_dir=docs_dir,
                index_path=index_path,
                embedder=embedder,
            )
            new_queries = [*state["search_queries"], parsed["query"]]

            relevant_chunks = [
                c
                for c in result.get("results", [])
                if float(c.get("score") or 0.0) >= relevance_threshold
            ]
            below_threshold = [
                {"chunk_id": c["chunk_id"], "source": c["source"], "score": c["score"]}
                for c in result.get("results", [])
                if float(c.get("score") or 0.0) < relevance_threshold
            ]
            existing_ids = {c["chunk_id"] for c in state["retrieved_chunks"]}
            new_chunks = [
                c for c in relevant_chunks if c["chunk_id"] not in existing_ids
            ]
            retrieved_chunks = [*state["retrieved_chunks"], *new_chunks]

            sources_set = list(
                dict.fromkeys(
                    [
                        *state["retrieved_sources"],
                        *(c["source"] for c in relevant_chunks),
                    ]
                )
            )
            retrieved_sources = sources_set
            searches_left = state["max_searches"] - len(new_queries)

            tool_payload: dict[str, Any] = {
                "ok": result["ok"],
                "status": result["status"],
                "query": result["query"],
                "top_score": result["top_score"],
                "threshold": relevance_threshold,
                "results": relevant_chunks,
                "below_threshold_count": len(below_threshold),
                "new_chunks_added": len(new_chunks),
                "searches_used": len(new_queries),
                "max_searches": state["max_searches"],
                "allowed_citations": [f"[{src}]" for src in sources_set],
            }
            if not relevant_chunks and searches_left > 0:
                tool_payload["next_step_hint"] = (
                    "Żaden fragment nie przekroczył progu pewności "
                    f"({relevance_threshold}). Masz jeszcze {searches_left} "
                    "wyszukiwanie: wywołaj 'search_knowledge' ponownie z "
                    "pełniejszym, lepiej sformułowanym zapytaniem po polsku "
                    "(użyj słów z pytania użytkownika), zanim się wstrzymasz."
                )
            elif relevant_chunks and searches_left > 0:
                tool_payload["next_step_hint"] = (
                    "Sprawdź, czy zwrócone fragmenty odpowiadają na WSZYSTKIE "
                    "części pytania użytkownika. Jeśli brakuje informacji dla "
                    "drugiej części pytania, wywołaj 'search_knowledge' ponownie "
                    "z zapytaniem skupionym wyłącznie na brakującym wątku."
                )
            elif not retrieved_sources:
                tool_payload["next_step_hint"] = (
                    "Brak wiarygodnych fragmentów w bazie i wykorzystano limit "
                    "wyszukiwań — wywołaj 'abstain' i nazwij brakujące dane."
                )

        _trace(
            f"step_{state['steps_taken'] - 1}_retrieve",
            {
                "query": parsed.get("query") if valid else None,
                "status": result.get("status"),
                "top_score": result.get("top_score"),
                "sources": [c["source"] for c in result.get("results", [])],
                "accepted_sources": (
                    [c["source"] for c in relevant_chunks] if valid else []
                ),
                "new_chunks_added": len(new_chunks) if valid else 0,
            },
        )

        tool_msg = {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(
                tool_payload if valid else result, ensure_ascii=False
            ),
        }
        return {
            "messages": [*state["messages"], tool_msg],
            "search_queries": new_queries,
            "retrieved_chunks": retrieved_chunks,
            "retrieved_sources": retrieved_sources,
            "pending_call": None,
        }

    def domain_tool_node(state: RagGraphState) -> dict[str, Any]:
        call = state["pending_call"]
        assert call is not None
        tool_name = call["name"]
        raw_args = call.get("arguments", "{}")

        result, control = execute_tool_call(tool_name, raw_args)
        _trace(
            f"step_{state['steps_taken'] - 1}_domain_tool_{tool_name}",
            {"control": control, "result": result},
        )

        sources = list(state["retrieved_sources"])
        if result.get("ok"):
            src_name = _source_for_domain_tool(tool_name)
            if src_name not in sources:
                sources.append(src_name)

        observations = [
            *state["tool_observations"],
            {"tool": tool_name, "status": result.get("status"), "ok": result.get("ok")},
        ]
        tool_msg = {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(result, ensure_ascii=False),
        }
        return {
            "messages": [*state["messages"], tool_msg],
            "retrieved_sources": sources,
            "tool_observations": observations,
            "pending_call": None,
        }

    def verify_citations_node(state: RagGraphState) -> dict[str, Any]:
        allowed = set(state["retrieved_sources"])
        check = verify_citations(state["draft_answer"], allowed)
        _trace("verify_citations", check)

        if check["valid"]:
            return {
                "citation_check": check,
                "next_route": "finalize",
            }

        if (
            allowed
            and state["citation_retries"] < 1
            and state["steps_taken"] < state["max_steps"]
        ):
            tags = ", ".join(f"[{src}]" for src in sorted(allowed))
            feedback = (
                f"BŁĄD WERYFIKACJI CYTOWAŃ: {check['reason']} "
                f"Dozwolone tagi cytowań: {tags}. "
                "Przepisz swoją odpowiedź końcową i umieść w tekście dokładny "
                f"tag źródła (np. {tags.split(', ')[0]}), z którego pochodzą "
                "fakty. Nie używaj źródeł spoza tej listy."
            )
            return {
                "citation_check": check,
                "citation_retries": state["citation_retries"] + 1,
                "messages": [
                    *state["messages"],
                    {"role": "user", "content": feedback},
                ],
                "next_route": "retry",
            }

        missing = (
            check["reason"]
            or "Brak zweryfikowanych cytowań z pobranych dokumentów."
        )
        return {
            "citation_check": check,
            "missing_evidence": missing,
            "abstain_explanation": (
                "Wstrzymuję odpowiedź, ponieważ nie udało się jej podeprzeć "
                f"zweryfikowanymi źródłami z bazy wiedzy ({missing})."
            ),
            "next_route": "abstain",
        }

    def finalize_answer_node(state: RagGraphState) -> dict[str, Any]:
        _trace(
            "finalize_answer",
            {
                "outcome": "answered",
                "cited_sources": state["citation_check"].get("valid_citations", []),
            },
        )
        return {
            "final_answer": state["draft_answer"],
            "outcome": "answered",
        }

    def clarify_node(state: RagGraphState) -> dict[str, Any]:
        call = state["pending_call"]
        question = (
            "Czy możesz doprecyzować swoje pytanie "
            "(np. składniki, przepis lub limit czasu)?"
        )
        reason = ""
        if call is not None:
            valid, _err, parsed = _validate_pydantic(
                AskClarificationInput, call.get("arguments", "{}")
            )
            if valid:
                question = parsed["question"]
                reason = parsed.get("reason", "")

        _trace("clarify", {"question": question, "reason": reason})
        return {
            "clarification_question": question,
            "final_answer": question,
            "outcome": "clarification_needed",
            "pending_call": None,
        }

    def abstain_node(state: RagGraphState) -> dict[str, Any]:
        call = state["pending_call"]
        missing = (
            state.get("missing_evidence")
            or "Brak odpowiednich danych w bazie wiedzy."
        )
        explanation = state.get("abstain_explanation") or ""

        if call is not None and call.get("name") == "abstain":
            valid, _err, parsed = _validate_pydantic(
                AbstainInput, call.get("arguments", "{}")
            )
            if valid:
                missing = parsed["missing_evidence"]
                explanation = parsed["explanation"]

        final_text = (
            f"{explanation}\nBrakujące informacje w bazie wiedzy: {missing}"
            if explanation
            else (
                "Nie mogę udzielić pewnej odpowiedzi. "
                f"Brakujące informacje w bazie wiedzy: {missing}"
            )
        )
        _trace(
            "abstain",
            {"missing_evidence": missing, "explanation": explanation},
        )
        return {
            "missing_evidence": missing,
            "abstain_explanation": explanation,
            "final_answer": final_text,
            "outcome": "abstained",
            "pending_call": None,
        }

    def _route_after_decide(state: RagGraphState) -> str:
        return state["next_route"]

    def _route_after_verify(state: RagGraphState) -> str:
        return state["next_route"]

    builder = StateGraph(RagGraphState)
    builder.add_node("decide", decide_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("domain_tool", domain_tool_node)
    builder.add_node("verify_citations", verify_citations_node)
    builder.add_node("finalize_answer", finalize_answer_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("abstain", abstain_node)

    builder.add_edge(START, "decide")
    builder.add_conditional_edges(
        "decide",
        _route_after_decide,
        {
            "decide": "decide",
            "retrieve": "retrieve",
            "domain_tool": "domain_tool",
            "verify_citations": "verify_citations",
            "clarify": "clarify",
            "abstain": "abstain",
            "end": END,
        },
    )
    builder.add_edge("retrieve", "decide")
    builder.add_edge("domain_tool", "decide")
    builder.add_conditional_edges(
        "verify_citations",
        _route_after_verify,
        {
            "finalize": "finalize_answer",
            "retry": "decide",
            "abstain": "abstain",
        },
    )
    builder.add_edge("finalize_answer", END)
    builder.add_edge("clarify", END)
    builder.add_edge("abstain", END)

    return builder.compile()


def run_rag_graph(
    user_query: str,
    client: ModelClient | None = None,
    trace_file: Path | str | None = None,
    max_steps: int = 8,
    max_searches: int = 2,
    docs_dir: Path = DOCS_DIR,
    index_path: Path = INDEX_PATH,
    embedder: Embedder | None = None,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
) -> dict[str, Any]:
    """Uruchamia graf RAG LangGraph i zwraca ustrukturyzowany wynik przebiegu."""
    active_client = client or get_default_client()
    target_trace = Path(trace_file) if trace_file else Path("traces/rag_run.jsonl")
    if target_trace.exists():
        target_trace.unlink()

    append_trace(
        target_trace,
        "graph_start",
        {
            "user_query": user_query,
            "client": type(active_client).__name__,
            "max_steps": max_steps,
            "max_searches": max_searches,
        },
    )

    compiled = build_rag_graph(
        client=active_client,
        trace_file=target_trace,
        docs_dir=docs_dir,
        index_path=index_path,
        embedder=embedder,
        relevance_threshold=relevance_threshold,
    )

    system_prompt = (
        "Jesteś asystentem kulinarnym Planera Obiadu opartym wyłącznie na "
        "zweryfikowanych źródłach. Odpowiadaj zwięźle po polsku.\n"
        "Zasady podejmowania decyzji:\n"
        "1. Jeśli pytanie użytkownika jest bardzo ogólne i nie zawiera ani "
        "składników, ani konkretnego pytania (np. 'Co mam dzisiaj zrobić na "
        "obiad?'), od razu wywołaj 'ask_clarification'.\n"
        "2. Dla pytań o fakty kulinarne (zamienniki, czasy, temperatura, "
        "przechowywanie, alergeny, sprzęt) wywołaj 'search_knowledge' z PEŁNYM "
        "pytaniem użytkownika. Jeśli pytanie dotyczy też czasu lub składników "
        "przepisu z bazy, możesz dodatkowo użyć 'get_recipe' lub 'search_recipes'.\n"
        "3. Jeśli pierwsze wyszukiwanie zwróci status 'low_confidence' (pusta "
        "lista 'results') ALBO odpowie tylko na jedną część pytania "
        "dwuczęściowego, OBOWIĄZKOWO wywołaj 'search_knowledge' DRUGI RAZ z "
        "lepiej doprecyzowanym zapytaniem o brakującą informację.\n"
        "4. Jeśli pobrane fragmenty NIE odpowiadają na pytanie (np. kalorie, "
        "indeks glikemiczny, pieczenie kaczki, diety medyczne), NIE pisz "
        "odpowiedzi tekstowej — OBOWIĄZKOWO wywołaj narzędzie 'abstain' i "
        "nazwij brakujące informacje.\n"
        "5. Jeśli pobrane fragmenty zawierają odpowiedź, napisz ją po polsku "
        "i na końcu zdania ZAWSZE dodaj dokładny tag źródła z pola "
        "'allowed_citations', np. [substitutions.md] lub [food_storage.md]."
    )

    initial_state: RagGraphState = {
        "user_query": user_query,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ],
        "retrieved_chunks": [],
        "retrieved_sources": [],
        "search_queries": [],
        "tool_observations": [],
        "pending_call": None,
        "next_route": "decide",
        "draft_answer": "",
        "citation_check": {},
        "citation_retries": 0,
        "clarification_question": "",
        "missing_evidence": "",
        "abstain_explanation": "",
        "final_answer": "",
        "outcome": "error",
        "steps_taken": 0,
        "max_steps": max_steps,
        "max_searches": max_searches,
        "total_tokens": 0,
        "total_cost": 0.0,
        "total_latency_ms": 0,
    }

    final_state = compiled.invoke(initial_state)

    append_trace(
        target_trace,
        "graph_end",
        {
            "outcome": final_state["outcome"],
            "steps_taken": final_state["steps_taken"],
            "search_queries": final_state["search_queries"],
            "retrieved_sources": final_state["retrieved_sources"],
            "citation_check": final_state["citation_check"],
            "missing_evidence": final_state["missing_evidence"],
            "total_tokens": final_state["total_tokens"],
            "total_cost": round(final_state["total_cost"], 6),
            "total_latency_ms": final_state["total_latency_ms"],
        },
    )

    return {
        "outcome": final_state["outcome"],
        "final_answer": final_state["final_answer"],
        "steps_taken": final_state["steps_taken"],
        "search_queries": final_state["search_queries"],
        "retrieved_sources": final_state["retrieved_sources"],
        "citation_check": final_state["citation_check"],
        "missing_evidence": final_state["missing_evidence"],
        "tool_observations": final_state["tool_observations"],
        "total_tokens": final_state["total_tokens"],
        "total_cost": round(final_state["total_cost"], 6),
        "total_latency_ms": final_state["total_latency_ms"],
        "trace_file": str(target_trace),
    }


if __name__ == "__main__":
    import sys

    query = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "Czym zastąpić ser feta w sałatce greckiej?"
    )
    res = run_rag_graph(query)
    print(f"\n[{res['outcome'].upper()}] ({res['steps_taken']} kroków)")
    print(res["final_answer"])
