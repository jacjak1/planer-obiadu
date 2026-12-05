"""Typed domain tools (read-only, reversible write, sensitive) for Dinner Planner."""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "recipes.json"
MEAL_PLAN_PATH = PROJECT_ROOT / "data" / "meal_plan.json"
_SANDBOX_MEAL_PLAN_PATH: ContextVar[Path | None] = ContextVar(
    "_SANDBOX_MEAL_PLAN_PATH", default=None
)

PermissionLevel = Literal["read_only", "reversible_write", "sensitive"]
DayOfWeek = Literal[
    "poniedziałek",
    "wtorek",
    "środa",
    "czwartek",
    "piątek",
    "sobota",
    "niedziela",
]

_DAY_ALIASES: dict[str, DayOfWeek] = {
    "poniedziałek": "poniedziałek",
    "poniedzialek": "poniedziałek",
    "wtorek": "wtorek",
    "środa": "środa",
    "sroda": "środa",
    "czwartek": "czwartek",
    "piątek": "piątek",
    "piatek": "piątek",
    "sobota": "sobota",
    "niedziela": "niedziela",
}

_INGREDIENT_ALIASES: dict[str, str] = {
    "pomidory": "pomidor",
    "pomidorów": "pomidor",
    "cebulę": "cebula",
    "cebule": "cebula",
    "cebulka": "cebula",
    "cebulki": "cebula",
    "cebulica": "cebula",
    "czosnku": "czosnek",
    "jajka": "jajko",
    "jajek": "jajko",
    "brokuły": "brokuł",
    "brokuła": "brokuł",
    "ogórki": "ogórek",
    "oliwki": "oliwka",
    "truskawki": "truskawka",
    "kurczaka": "kurczak",
    "ryżu": "ryż",
    "ryz": "ryż",
    "ogorek": "ogórek",
    "zolty": "żółty",
    "ser zolty": "ser żółty",
    "makaronu": "makaron",
}


def _normalize_ingredient(name: str) -> str:
    """Normalizuje nazwę składnika do podstawowej formy małymi literami."""
    cleaned = name.strip().lower()
    return _INGREDIENT_ALIASES.get(cleaned, cleaned)


def _normalize_day(day: str) -> DayOfWeek | None:
    """Normalizuje polską nazwę dnia tygodnia (z polskimi znakami lub bez)."""
    if not isinstance(day, str):
        return None
    return _DAY_ALIASES.get(day.strip().lower())


def _load_recipes() -> list[dict[str, Any]]:
    """Ładuje lokalną bazę przepisów z pliku JSON."""
    if not DATA_PATH.exists():
        return []
    with DATA_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def _active_meal_plan_path() -> Path:
    return _SANDBOX_MEAL_PLAN_PATH.get() or MEAL_PLAN_PATH


@contextmanager
def meal_plan_sandbox(path: Path) -> Iterator[Path]:
    """Kieruje operacje planu obiadów do izolowanego pliku w piaskownicy."""
    token = _SANDBOX_MEAL_PLAN_PATH.set(Path(path))
    try:
        yield Path(path)
    finally:
        _SANDBOX_MEAL_PLAN_PATH.reset(token)


def _load_meal_plan() -> list[dict[str, Any]]:
    """Ładuje lokalny plan obiadów z pliku JSON."""
    target = _active_meal_plan_path()
    if not target.exists():
        return []
    with target.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, list) else []


def _save_meal_plan(entries: list[dict[str, Any]]) -> None:
    """Zapisuje plan obiadów do pliku JSON."""
    target = _active_meal_plan_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Typed Pydantic input schemas (shared validation contract)
# ---------------------------------------------------------------------------


class SearchRecipesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ingredients: list[str] = Field(
        description="Lista dostępnych składników, np. ['kurczak', 'ryż']"
    )
    max_time_mins: int | None = Field(
        default=None,
        description="Maksymalny czas przygotowania w minutach (opcjonalnie)",
    )

    @field_validator("ingredients", mode="before")
    @classmethod
    def _validate_ingredients(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("Pole 'ingredients' musi być listą tekstów.")
        if not all(isinstance(item, str) for item in value):
            raise ValueError("Każdy element 'ingredients' musi być tekstem.")
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError(
                "Pole 'ingredients' musi zawierać co najmniej jeden składnik."
            )
        return cleaned

    @field_validator("max_time_mins", mode="before")
    @classmethod
    def _validate_max_time(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                "Pole 'max_time_mins' musi być dodatnią liczbą całkowitą."
            )
        return value


class GetRecipeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recipe_id: str = Field(description="Unikalne ID przepisu, np. 'recipe_1'")

    @field_validator("recipe_id", mode="before")
    @classmethod
    def _validate_recipe_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Pole 'recipe_id' musi być niepustym tekstem.")
        return value.strip()


class ListMealPlanInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AddToMealPlanInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    day: DayOfWeek = Field(
        description="Dzień tygodnia po polsku, np. 'poniedziałek', 'wtorek'"
    )
    recipe_id: str = Field(
        description="ID przepisu z bazy do dodania, np. 'recipe_4'"
    )

    @field_validator("day", mode="before")
    @classmethod
    def _validate_day(cls, value: Any) -> DayOfWeek:
        normalized = _normalize_day(value)
        if normalized is None:
            raise ValueError(
                "Pole 'day' musi być poprawnym dniem tygodnia "
                "(poniedziałek–niedziela)."
            )
        return normalized

    @field_validator("recipe_id", mode="before")
    @classmethod
    def _validate_recipe_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Pole 'recipe_id' musi być niepustym tekstem.")
        return value.strip()


class RemoveFromMealPlanInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    day: DayOfWeek = Field(
        description="Dzień tygodnia, z którego ma zostać usunięty obiad"
    )

    @field_validator("day", mode="before")
    @classmethod
    def _validate_day(cls, value: Any) -> DayOfWeek:
        normalized = _normalize_day(value)
        if normalized is None:
            raise ValueError(
                "Pole 'day' musi być poprawnym dniem tygodnia "
                "(poniedziałek–niedziela)."
            )
        return normalized


# ---------------------------------------------------------------------------
# 1. Read-only tools (control: validate name and typed arguments)
# ---------------------------------------------------------------------------


def search_recipes(
    ingredients: list[str], max_time_mins: int | None = None
) -> dict[str, Any]:
    """Szuka przepisów pasujących do składników i opcjonalnego limitu czasu.

    Zwraca posortowaną listę kandydatów (najmniej brakujących składników,
    najwięcej dopasowanych, najkrótszy czas).
    """
    recipes = _load_recipes()
    available = {_normalize_ingredient(i) for i in ingredients if i.strip()}
    if not available:
        return {
            "ok": False,
            "status": "validation_error",
            "error": "Brak poprawnych składników do wyszukania.",
            "recipes": [],
        }

    results: list[dict[str, Any]] = []
    for r in recipes:
        if max_time_mins is not None and r.get("time_minutes", 999) > max_time_mins:
            continue

        recipe_ingredients = r.get("ingredients", [])
        matched = [
            ing
            for ing in recipe_ingredients
            if _normalize_ingredient(ing) in available
        ]
        if not matched:
            continue

        missing = [
            ing
            for ing in recipe_ingredients
            if _normalize_ingredient(ing) not in available
        ]
        results.append(
            {
                "id": r["id"],
                "title": r["title"],
                "time_minutes": r["time_minutes"],
                "matched_ingredients": matched,
                "missing_ingredients": missing,
            }
        )

    results.sort(
        key=lambda item: (
            len(item["missing_ingredients"]),
            -len(item["matched_ingredients"]),
            item["time_minutes"],
        )
    )
    return {
        "ok": True,
        "status": "ok" if results else "not_found",
        "count": len(results),
        "recipes": results,
    }


def get_recipe(recipe_id: str) -> dict[str, Any]:
    """Zwraca pełne szczegóły danego przepisu na podstawie unikalnego ID."""
    cleaned_id = recipe_id.strip()
    for r in _load_recipes():
        if r["id"] == cleaned_id:
            return {"ok": True, "status": "ok", "recipe": r}
    return {
        "ok": False,
        "status": "not_found",
        "error": f"Przepis o ID '{cleaned_id}' nie został znaleziony.",
    }


def list_meal_plan() -> dict[str, Any]:
    """Zwraca listę aktualnie zaplanowanych obiadów z lokalnego planu tygodnia."""
    entries = _load_meal_plan()
    return {
        "ok": True,
        "status": "ok",
        "count": len(entries),
        "entries": entries,
    }


# ---------------------------------------------------------------------------
# 2. Reversible write tool (control: validate state before write and result)
# ---------------------------------------------------------------------------


def add_to_meal_plan(day: str, recipe_id: str) -> dict[str, Any]:
    """Dodaje przepis do planu obiadów na wskazany dzień bez nadpisywania.

    Sprawdza istnienie przepisu, pilnuje braku kolizji dla danego dnia
    (zwraca status 'already_exists') oraz weryfikuje zapisany stan pliku.
    """
    normalized_day = _normalize_day(day)
    if normalized_day is None:
        return {
            "ok": False,
            "status": "validation_error",
            "error": (
                f"Niepoprawny dzień tygodnia: '{day}'. "
                "Użyj nazwy od poniedziałek do niedziela."
            ),
        }

    recipe_lookup = get_recipe(recipe_id)
    if not recipe_lookup["ok"]:
        return {
            "ok": False,
            "status": "not_found",
            "error": recipe_lookup["error"],
        }

    recipe = recipe_lookup["recipe"]
    entries = _load_meal_plan()
    for existing in entries:
        if existing.get("day") == normalized_day:
            return {
                "ok": False,
                "status": "already_exists",
                "existing_entry": existing,
                "error": (
                    f"Na dzień '{normalized_day}' jest już zaplanowany obiad: "
                    f"'{existing['title']}' ({existing['recipe_id']}). "
                    "Nie nadpisano wpisu."
                ),
            }

    new_entry = {
        "day": normalized_day,
        "recipe_id": recipe["id"],
        "title": recipe["title"],
        "time_minutes": recipe["time_minutes"],
    }
    updated = [*entries, new_entry]
    _save_meal_plan(updated)

    # Walidacja zapisanego rezultatu (odczyt po zapisie)
    persisted = _load_meal_plan()
    if not any(
        e.get("day") == normalized_day and e.get("recipe_id") == recipe["id"]
        for e in persisted
    ):
        return {
            "ok": False,
            "status": "error",
            "error": "Nie udało się zweryfikować zapisu wpisu w planie obiadów.",
        }

    return {
        "ok": True,
        "status": "added",
        "entry": new_entry,
        "plan_count": len(persisted),
    }


# ---------------------------------------------------------------------------
# 3. Sensitive tool (control: application MUST obtain real user confirmation)
# ---------------------------------------------------------------------------


def remove_from_meal_plan(day: str) -> dict[str, Any]:
    """Usuwa zaplanowany obiad dla podanego dnia tygodnia (akcja wrażliwa).

    Warstwa aplikacji musi uzyskać jawne potwierdzenie użytkownika przed
    wywołaniem tej funkcji.
    """
    normalized_day = _normalize_day(day)
    if normalized_day is None:
        return {
            "ok": False,
            "status": "validation_error",
            "error": (
                f"Niepoprawny dzień tygodnia: '{day}'. "
                "Użyj nazwy od poniedziałek do niedziela."
            ),
        }

    entries = _load_meal_plan()
    removed = next((e for e in entries if e.get("day") == normalized_day), None)
    if removed is None:
        return {
            "ok": False,
            "status": "not_found",
            "error": f"Brak zaplanowanego obiadu na dzień '{normalized_day}'.",
        }

    remaining = [e for e in entries if e.get("day") != normalized_day]
    _save_meal_plan(remaining)

    # Walidacja usunięcia po zapisie
    persisted = _load_meal_plan()
    if any(e.get("day") == normalized_day for e in persisted):
        return {
            "ok": False,
            "status": "error",
            "error": "Nie udało się zweryfikować usunięcia wpisu z planu obiadów.",
        }

    return {
        "ok": True,
        "status": "deleted",
        "removed_entry": removed,
        "plan_count": len(persisted),
    }


# ---------------------------------------------------------------------------
# Central tool registry (single source of truth for agent & validation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    name: str
    fn: Callable[..., dict[str, Any]]
    input_model: type[BaseModel]
    permission: PermissionLevel
    description: str


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "search_recipes": ToolSpec(
        name="search_recipes",
        fn=search_recipes,
        input_model=SearchRecipesInput,
        permission="read_only",
        description=(
            "Szuka przepisów po składnikach oraz opcjonalnym limicie czasu. "
            "Zwraca posortowaną listę kandydatów z dopasowanymi i brakującymi "
            "składnikami."
        ),
    ),
    "get_recipe": ToolSpec(
        name="get_recipe",
        fn=get_recipe,
        input_model=GetRecipeInput,
        permission="read_only",
        description="Pobiera pełne szczegóły przepisu i instrukcję gotowania po ID.",
    ),
    "list_meal_plan": ToolSpec(
        name="list_meal_plan",
        fn=list_meal_plan,
        input_model=ListMealPlanInput,
        permission="read_only",
        description="Wyświetla aktualnie zaplanowane obiady na poszczególne dni.",
    ),
    "add_to_meal_plan": ToolSpec(
        name="add_to_meal_plan",
        fn=add_to_meal_plan,
        input_model=AddToMealPlanInput,
        permission="reversible_write",
        description=(
            "Dodaje wybrany przepis (recipe_id) do planu obiadów na dany dzień "
            "tygodnia bez nadpisywania istniejących wpisów."
        ),
    ),
    "remove_from_meal_plan": ToolSpec(
        name="remove_from_meal_plan",
        fn=remove_from_meal_plan,
        input_model=RemoveFromMealPlanInput,
        permission="sensitive",
        description=(
            "Usuwa zaplanowany obiad z podanego dnia tygodnia. Akcja wrażliwa — "
            "aplikacja zawsze wymaga rzeczywistego potwierdzenia użytkownika."
        ),
    ),
}
