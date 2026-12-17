\# Fridge Chef: Pure LLM vs. RAG



A lightweight local Python project that compares an ungrounded \*\*Pure LLM\*\* (closed-book memory) against a \*\*Retrieval-Augmented Generation (RAG)\*\* pipeline (open-book retrieval) using the exact same input ingredients.



Built with \*\*Ollama\*\* (`gemma3:1b`) and \*\*Pydantic\*\* for structured JSON output—runs locally on CPU with no API keys required.



\---



\## Project Structure



```text

fridge-chef-llm-vs-rag/

├── pantry\_recipes.txt   # Local custom recipe book (private knowledge base)

├── chef\_compare.py      # Side-by-side runner for Pure LLM vs. RAG

└── README.md

