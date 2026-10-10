import json
from pathlib import Path

from agent_project.llm import LocalClient
from agent_project.tracing import append_trace
from agent_project.tools import search_recipes, get_recipe

# Schemat narzędzi w standardzie OpenAI (tego spodziewa się model Qwen)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_recipes",
            "description": "Szuka przepisów po podanych składnikach oraz opcjonalnym limicie czasu. Zwraca listę pasujących przepisów (id, tytuł, czas).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ingredients": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Lista dostępnych składników, np. ['kurczak', 'ryż']"
                    },
                    "max_time_mins": {
                        "type": "integer",
                        "description": "Maksymalny czas przygotowania w minutach (opcjonalnie)"
                    }
                },
                "required": ["ingredients"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_recipe",
            "description": "Pobiera szczegóły przepisu, w tym pełne instrukcje gotowania, na podstawie unikalnego ID przepisu.",
            "parameters": {
                "type": "object",
                "properties": {
                    "recipe_id": {
                        "type": "string",
                        "description": "Unikalne ID przepisu, np. 'recipe_1'"
                    }
                },
                "required": ["recipe_id"]
            }
        }
    }
]

def run_agent(user_query: str):
    client = LocalClient(model="qwen2.5:3b", max_tokens=1024)
    trace_file = Path("traces/run.jsonl")
    
    # Wyczyszczenie pliku logów przed nowym uruchomieniem
    if trace_file.exists():
        trace_file.unlink()
        
    print("="*50)
    print("ZAPYTANIE: ", user_query)
    print("="*50)

    # Inicjalizacja historii rozmowy z instrukcją systemową
    messages = [
        {
            "role": "system",
            "content": "Jesteś asystentem - Planerem Obiadu. Twoim zadaniem jest znalezienie i polecenie idealnego przepisu. "
                       "Zawsze najpierw używaj narzędzia 'search_recipes', aby przeszukać bazę. "
                       "Następnie wywołaj 'get_recipe', aby poznać szczegóły przepisu, który wybrałeś. "
                       "Na koniec podaj użytkownikowi pełną instrukcję jak przygotować posiłek w oparciu o zebrane dane. "
                       "Jeśli w bazie nie ma nic odpowiedniego, poinformuj o tym."
        },
        {
            "role": "user",
            "content": user_query
        }
    ]

    # Pętla Agenta (zabezpieczona limitem 12 kroków zapobiegającym zapętleniu)
    for step in range(12):
        print(f"\n[Krok {step + 1}] Agent myśli...")
        
        # 1. Pobranie decyzji z modelu
        response = client.complete(messages=messages, tools=TOOLS)
        
        # 2. Zapisz Trace z działania kroku do logów
        append_trace(trace_file, f"step_{step}_complete", response)
        
        # 3. Dodaj odpowiedź asystenta do historii
        model_msg = {"role": "assistant"}
        if response["text"]:
            model_msg["content"] = response["text"]
            print(f"\nModel mówi: {response['text']}")
        else:
            model_msg["content"] = ""
            
        if response["tool_calls"]:
            model_msg["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": call["arguments"]
                    }
                }
                for call in response["tool_calls"]
            ]
            
        messages.append(model_msg)

        # 4. Sprawdzenie, czy model chce wywołać jakieś narzędzie
        if not response.get("tool_calls"):
            print("\n[KONIEC] Agent nie potrzebuje już narzędzi, zadanie zakończone.")
            break
            
        # 5. Wykonanie wywołanych narzędzi
        for tool_call in response["tool_calls"]:
            tool_name = tool_call["name"]
            tool_id = tool_call["id"]
            
            try:
                # Zamiana stringa JSON z modelem na pythonowy słownik
                args = json.loads(tool_call["arguments"])
                print(f" ---> Wywołuję narzędzie: {tool_name} z argumentami {args}")
                
                if tool_name == "search_recipes":
                    result = search_recipes(**args)
                elif tool_name == "get_recipe":
                    result = get_recipe(**args)
                else:
                    result = {"error": f"Nieznane narzędzie: {tool_name}"}
            except Exception as e:
                result = {"error": str(e)}
                
            # Zapisz wynik użycia narzędzia do historii, aby model to zobaczył
            tool_response_msg = {
                "role": "tool",
                "tool_call_id": tool_id,
                "content": json.dumps(result, ensure_ascii=False)
            }
            messages.append(tool_response_msg)
            
            # Zapisz również do logów (evidence)
            append_trace(trace_file, f"step_{step}_tool_{tool_name}_result", result)

    else:
        print("\n[UWAGA] Pętla osiągnęła limit 12 iteracji. Bezpiecznik przerwał działanie.")

if __name__ == "__main__":
    # Testowy scenariusz sprawdzający poprawność działania programu
    test_query = "Wróciłem zmęczony z pracy. Mam tylko makaron, pomidory i cebulę, a chcę zjeść coś ciepłego w maksymalnie 20 minut. Co możesz mi zaproponować z bazy?"
    run_agent(test_query)
