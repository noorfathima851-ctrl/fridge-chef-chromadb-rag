import ollama
from pydantic import BaseModel

MODEL = "gemma3:1b"

# Enforce clean structured output from the LLM
class RecipeSuggestion(BaseModel):
    dish_name: str
    ingredients_used: list[str]
    instructions: str
    source_note: str

# --- MODE 1: PURE LLM (Closed-Book) ---
def ask_pure_llm(fridge_items: str) -> RecipeSuggestion:
    prompt = (
        f"I have these items in my fridge: {fridge_items}. "
        "Suggest one quick dish I can make."
    )
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=RecipeSuggestion.model_json_schema(),
        options={"temperature": 0.2},
    )
    return RecipeSuggestion.model_validate_json(response.message.content)

# --- MODE 2: SIMPLE RAG (Open-Book) ---
def retrieve_matching_recipes(fridge_items: str, file_path: str = "pantry_recipes.txt") -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        recipes = f.read().strip().split("\n\n")

    user_words = {item.strip().lower() for item in fridge_items.split(",")}
    matched = [
        block for block in recipes
        if any(word in block.lower() for word in user_words)
    ]
    return "\n\n".join(matched) if matched else "NO_MATCHING_RECIPE"

def ask_rag_chef(fridge_items: str) -> RecipeSuggestion:
    retrieved_context = retrieve_matching_recipes(fridge_items)

    prompt = (
        "You are a strict kitchen assistant. Answer ONLY using the Recipe Book below. "
        "If no recipe matches, set dish_name to 'No match in recipe book'.\n\n"
        f"=== RECIPE BOOK ===\n{retrieved_context}\n\n"
        f"=== FRIDGE ITEMS ===\n{fridge_items}"
    )
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=RecipeSuggestion.model_json_schema(),
        options={"temperature": 0.0},
    )
    return RecipeSuggestion.model_validate_json(response.message.content)

if __name__ == "__main__":
    my_fridge = "bread, boiled potato, curd"

    print("=== 1. PURE LLM RESULT (General Memory) ===")
    llm_out = ask_pure_llm(my_fridge)
    print(f"Dish: {llm_out.dish_name}")
    print(f"Steps: {llm_out.instructions}\n")

    print("=== 2. RAG RESULT (Grounded in pantry_recipes.txt) ===")
    rag_out = ask_rag_chef(my_fridge)
    print(f"Dish: {rag_out.dish_name}")
    print(f"Steps: {rag_out.instructions}")
    print(f"Source: {rag_out.source_note}")