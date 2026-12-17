import chromadb
import ollama
from pydantic import BaseModel
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
MODEL = "gemma3:1b"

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

# --- MODE 2: SEMANTIC RAG WITH CHROMADB (Open-Book) ---
def build_vector_store(file_path: str = "pantry_recipes.txt"):
    with open(file_path, "r", encoding="utf-8") as f:
        recipes = [block.strip() for block in f.read().strip().split("\n\n") if block.strip()]

    ollama_ef = OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name="nomic-embed-text",
    )
    client = chromadb.Client()
    collection = client.get_or_create_collection(
        name="pantry_recipes",
        embedding_function=ollama_ef,
    )

    if collection.count() == 0:
        collection.add(
            documents=recipes,
            ids=[f"recipe_{i}" for i in range(len(recipes))],
        )
    return collection

def retrieve_matching_recipes(
    fridge_items: str,
    file_path: str = "pantry_recipes.txt",
    max_distance: float = 0.44,
) -> str:
    collection = build_vector_store(file_path)
    results = collection.query(query_texts=[fridge_items], n_results=1)

    docs = results["documents"][0]
    distances = results["distances"][0]

    # Only return a recipe if it is semantically close enough
    if not docs or distances[0] > max_distance:
        return "NO_MATCHING_RECIPE"
    return docs[0]

def ask_rag_chef(fridge_items: str) -> RecipeSuggestion:
    retrieved_context = retrieve_matching_recipes(fridge_items)

    # Handle no-match deterministically in Python so the 1B LLM doesn't get confused
    if retrieved_context == "NO_MATCHING_RECIPE":
        return RecipeSuggestion(
            dish_name="No match in recipe book",
            ingredients_used=[],
            instructions="No matching recipe was found in pantry_recipes.txt.",
            source_note="No match",
        )

    prompt = (
        "Extract the dish_name, ingredients_used, and instructions directly from the Recipe Book below.\n\n"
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
    my_fridge = "dairy and oats"  # Semantic query (no exact keyword needed!)

    print("=== 1. PURE LLM RESULT (General Memory) ===")
    llm_out = ask_pure_llm(my_fridge)
    print(f"Dish: {llm_out.dish_name}")
    print(f"Steps: {llm_out.instructions}\n")

    print("=== 2. SEMANTIC RAG RESULT (ChromaDB + pantry_recipes.txt) ===")
    rag_out = ask_rag_chef(my_fridge)
    print(f"Dish: {rag_out.dish_name}")
    print(f"Steps: {rag_out.instructions}")
    print(f"Source: {rag_out.source_note}")