import json
from pathlib import Path

# Ustawiamy ścieżkę do pliku JSON (dwa katalogi w górę od tools.py, czyli do korzenia projektu i do folderu data)
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "recipes.json"

def _load_recipes() -> list[dict]:
    """Pomocnicza funkcja do ładowania pliku JSON."""
    if not DATA_PATH.exists():
        return []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def search_recipes(ingredients: list[str], max_time_mins: int = None) -> list[dict]:
    """
    Szuka przepisów, które zawierają chociaż jeden z podanych składników.
    Opcjonalnie filtruje po maksymalnym czasie gotowania.
    Zwraca tylko podstawowe info, żeby nie wrzucać agentowi naraz całych instrukcji.
    """
    recipes = _load_recipes()
    results = []
    
    # Małe litery, żeby "Pomidor" równało się "pomidor"
    ingredients_lower = [i.lower() for i in ingredients]
    
    for r in recipes:
        # Sprawdzamy limit czasu, jeśli podano
        if max_time_mins is not None and r.get("time_minutes", 999) > max_time_mins:
            continue
            
        # Sprawdzamy, czy pokrywają się jakiekolwiek składniki
        recipe_ingredients = [i.lower() for i in r.get("ingredients", [])]
        match = any(i in recipe_ingredients for i in ingredients_lower)
        
        if match:
            # Dodajemy tylko podstawowe informacje do wyników wyszukiwania
            results.append({
                "id": r["id"],
                "title": r["title"],
                "time_minutes": r["time_minutes"]
            })
            
    return results

def get_recipe(recipe_id: str) -> dict:
    """
    Zwraca wszystkie szczegóły danego przepisu, włącznie z instrukcją gotowania.
    """
    recipes = _load_recipes()
    for r in recipes:
        if r["id"] == recipe_id:
            return r
    return {"error": f"Przepis o ID '{recipe_id}' nie został znaleziony."}
