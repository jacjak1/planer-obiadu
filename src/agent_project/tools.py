import json
from pathlib import Path
from typing import Any

# Ścieżka do pliku JSON z przepisami w katalogu data
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "recipes.json"


def _load_recipes() -> list[dict[str, Any]]:
    """Pomocnicza funkcja do ładowania pliku JSON z przepisami."""
    if not DATA_PATH.exists():
        return []
    with open(DATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def search_recipes(
    ingredients: list[str], max_time_mins: int | None = None
) -> list[dict[str, Any]]:
    """Szuka przepisów zawierających chociaż jeden z podanych składników.

    Opcjonalnie filtruje po maksymalnym czasie przygotowania (w minutach).
    Zwraca podstawowe informacje (id, title, time_minutes), aby agent
    nie pobierał zbędnych danych przed podjęciem decyzji.
    """
    recipes = _load_recipes()
    results = []

    ingredients_lower = [i.strip().lower() for i in ingredients if i.strip()]

    for r in recipes:
        # Sprawdzamy limit czasu, jeśli został podany
        if max_time_mins is not None and r.get("time_minutes", 999) > max_time_mins:
            continue

        # Sprawdzamy pokrycie składników
        recipe_ingredients = [i.lower() for i in r.get("ingredients", [])]
        match = any(i in recipe_ingredients for i in ingredients_lower)

        if match:
            results.append({
                "id": r["id"],
                "title": r["title"],
                "time_minutes": r["time_minutes"],
            })

    return results


def get_recipe(recipe_id: str) -> dict[str, Any]:
    """Zwraca pełne szczegóły danego przepisu na podstawie unikalnego ID."""
    recipes = _load_recipes()
    for r in recipes:
        if r["id"] == recipe_id:
            return r
    return {"error": f"Przepis o ID '{recipe_id}' nie został znaleziony."}
