"""Local FastEmbed RAG indexing, semantic search, and citation verification."""

import json
import math
import re
from pathlib import Path
from typing import Any, Protocol

from fastembed import TextEmbedding

PROJECT_ROOT = Path(__file__).parent.parent.parent
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
INDEX_PATH = PROJECT_ROOT / "data" / "rag_index.json"
CACHE_DIR = PROJECT_ROOT / ".cache" / "fastembed"

DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_RELEVANCE_THRESHOLD = 0.60

_CITATION_PATTERN = re.compile(r"\[([a-zA-Z0-9_.-]+\.(?:md|json))\]")
_EMBEDDER_CACHE: dict[tuple[str, str], "FastEmbedder"] = {}


class Embedder(Protocol):
    model_name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedder:
    """Lokalny embedder FastEmbed z cache'em modelu w katalogu projektu (.cache/)."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        cache_dir: Path = CACHE_DIR,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(
            model_name=self.model_name,
            cache_dir=str(self.cache_dir),
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = list(self._model.embed(texts))
        return [vec.tolist() for vec in vectors]


def get_default_embedder(
    model_name: str = DEFAULT_EMBED_MODEL,
    cache_dir: Path = CACHE_DIR,
) -> FastEmbedder:
    """Zwraca współdzieloną instancję FastEmbedder bez ponownego ładowania modelu."""
    key = (model_name, str(Path(cache_dir).resolve()))
    if key not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[key] = FastEmbedder(
            model_name=model_name, cache_dir=cache_dir
        )
    return _EMBEDDER_CACHE[key]


def _normalize_vector(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [round(v / norm, 6) for v in vec]


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def chunk_markdown(
    source_name: str,
    content: str,
    max_chars: int = 480,
) -> list[dict[str, Any]]:
    """Dzieli dokument Markdown na spójne fragmenty z zachowaniem nazwy źródła."""
    lines = content.splitlines()
    doc_title = source_name
    sections: list[tuple[str, list[str]]] = []
    current_section = "Wprowadzenie"
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# "):
            doc_title = stripped[2:].strip()
            continue
        if stripped.startswith("## "):
            if current_lines:
                sections.append((current_section, current_lines))
                current_lines = []
            current_section = stripped[3:].strip()
            continue
        current_lines.append(line)

    if current_lines:
        sections.append((current_section, current_lines))

    chunks: list[dict[str, Any]] = []
    chunk_num = 0
    for section, sec_lines in sections:
        body = "\n".join(sec_lines).strip()
        if not body:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buffer = ""
        for para in paragraphs:
            candidate = f"{buffer}\n\n{para}".strip() if buffer else para
            if len(candidate) <= max_chars or not buffer:
                buffer = candidate
            else:
                chunk_num += 1
                chunks.append(
                    {
                        "chunk_id": f"{source_name}#chunk_{chunk_num}",
                        "source": source_name,
                        "section": section,
                        "text": f"{doc_title} — {section}: {buffer}",
                    }
                )
                buffer = para
        if buffer:
            chunk_num += 1
            chunks.append(
                {
                    "chunk_id": f"{source_name}#chunk_{chunk_num}",
                    "source": source_name,
                    "section": section,
                    "text": f"{doc_title} — {section}: {buffer}",
                }
            )

    return chunks


def build_index(
    docs_dir: Path = DOCS_DIR,
    index_path: Path = INDEX_PATH,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Buduje powtarzalny lokalny indeks wektorowy z dokumentów w data/docs/."""
    docs_path = Path(docs_dir)
    target_path = Path(index_path)

    doc_files = sorted(docs_path.glob("*.md"))
    chunks: list[dict[str, Any]] = []
    for path in doc_files:
        content = path.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(path.name, content))

    active_embedder = embedder or get_default_embedder()
    texts = [chunk["text"] for chunk in chunks]
    raw_vectors = active_embedder.embed(texts)
    normalized_vectors = [_normalize_vector(vec) for vec in raw_vectors]

    index_data: dict[str, Any] = {
        "model_name": active_embedder.model_name,
        "chunk_count": len(chunks),
        "sources": [path.name for path in doc_files],
        "chunks": chunks,
        "embeddings": normalized_vectors,
    }

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(
        json.dumps(index_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return index_data


def load_or_build_index(
    docs_dir: Path = DOCS_DIR,
    index_path: Path = INDEX_PATH,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Ładuje zapisany indeks lub buduje go od nowa, jeśli brak pliku."""
    target_path = Path(index_path)
    if target_path.exists():
        data = json.loads(target_path.read_text(encoding="utf-8"))
        expected_model = embedder.model_name if embedder else DEFAULT_EMBED_MODEL
        if data.get("model_name") == expected_model and data.get("chunks"):
            return data
    return build_index(docs_dir=docs_dir, index_path=target_path, embedder=embedder)


def search_knowledge(
    query: str,
    top_k: int = 3,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
    docs_dir: Path = DOCS_DIR,
    index_path: Path = INDEX_PATH,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Wyszukuje semantycznie fragmenty dokumentów za pomocą FastEmbed."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return {
            "ok": False,
            "status": "validation_error",
            "error": "Zapytanie do bazy wiedzy nie może być puste.",
            "results": [],
        }

    index_data = load_or_build_index(
        docs_dir=docs_dir, index_path=index_path, embedder=embedder
    )
    chunks = index_data["chunks"]
    embeddings = index_data["embeddings"]
    if not chunks:
        return {
            "ok": True,
            "status": "not_found",
            "query": cleaned_query,
            "top_score": 0.0,
            "threshold": relevance_threshold,
            "results": [],
        }

    active_embedder = embedder or get_default_embedder(
        model_name=index_data["model_name"]
    )
    query_vec = active_embedder.embed([cleaned_query])[0]

    scored: list[dict[str, Any]] = []
    for chunk, vec in zip(chunks, embeddings, strict=True):
        score = round(_cosine_similarity(query_vec, vec), 4)
        scored.append(
            {
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "section": chunk["section"],
                "score": score,
                "text": chunk["text"],
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    top_results = scored[: max(1, min(top_k, 5))]
    top_score = top_results[0]["score"] if top_results else 0.0
    status = "ok" if top_score >= relevance_threshold else "low_confidence"

    return {
        "ok": True,
        "status": status,
        "query": cleaned_query,
        "top_score": top_score,
        "threshold": relevance_threshold,
        "results": top_results,
    }


def verify_citations(text: str, allowed_sources: set[str]) -> dict[str, Any]:
    """Deterministycznie sprawdza, czy odpowiedź cytuje wyłącznie pobrane źródła."""
    raw_matches = _CITATION_PATTERN.findall(text or "")
    cited_unique: list[str] = list(dict.fromkeys(raw_matches))
    valid_citations = [src for src in cited_unique if src in allowed_sources]
    invalid_citations = [src for src in cited_unique if src not in allowed_sources]

    if not cited_unique:
        return {
            "valid": False,
            "cited_sources": [],
            "valid_citations": [],
            "invalid_citations": [],
            "allowed_sources": sorted(allowed_sources),
            "reason": (
                "Odpowiedź nie zawiera żadnych cytowań pobranych źródeł "
                "(np. [substitutions.md])."
            ),
        }

    if invalid_citations:
        bad = ", ".join(invalid_citations)
        return {
            "valid": False,
            "cited_sources": cited_unique,
            "valid_citations": valid_citations,
            "invalid_citations": invalid_citations,
            "allowed_sources": sorted(allowed_sources),
            "reason": f"Cytowano niepobrane lub nieistniejące źródła: {bad}.",
        }

    return {
        "valid": True,
        "cited_sources": cited_unique,
        "valid_citations": valid_citations,
        "invalid_citations": [],
        "allowed_sources": sorted(allowed_sources),
        "reason": None,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Lokalny indeks RAG (FastEmbed).")
    parser.add_argument(
        "--rebuild", action="store_true", help="Przebuduj indeks data/rag_index.json."
    )
    parser.add_argument("--query", type=str, default="", help="Przetestuj zapytanie.")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if args.rebuild or not INDEX_PATH.exists():
        idx = build_index()
        print(
            f"Zbudowano indeks: {idx['chunk_count']} fragmentów "
            f"z {len(idx['sources'])} plików ({idx['model_name']})."
        )

    if args.query:
        res = search_knowledge(args.query, top_k=args.top_k)
        print(json.dumps(res, ensure_ascii=False, indent=2))
