"""A support agent that answers from the tickets and knowledge base.

It does not guess: it searches the local vector store first, then
answers using only what it found, and says which ticket or article
the answer came from.

Usage:
    python build_index.py   (once, before the first run)
    python agent.py "How do I fix the VPN connection?"
"""

import sys

from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings

from pathlib import Path

DB_DIR = Path(__file__).parent / "chroma_db"


def get_store():
    if not DB_DIR.exists():
        print("Run python build_index.py first")
        sys.exit(1)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return Chroma(
        persist_directory=str(DB_DIR),
        embedding_function=embeddings,
        collection_name="support",
    )


store = get_store()


@tool
def search_support(query: str) -> str:
    """Search past support tickets and knowledge base articles."""
    results = store.similarity_search(query, k=4)
    if not results:
        return "No matching tickets or articles found."
    parts = []
    for doc in results:
        source = doc.metadata.get("source", "unknown")
        kind = doc.metadata.get("type", "document")
        parts.append(f"[{kind}: {source}]\n{doc.page_content}")
    return "\n\n".join(parts)


# Temperature 0 keeps the answers steady, so the model calls the
# tool instead of guessing.
agent = create_agent(
    model=ChatOllama(model="llama3.1", temperature=0),
    tools=[search_support],
    system_prompt=(
        "You are a support agent. Always call the search_support tool "
        "before answering, with no other text first. Only use what the "
        "tool returns. Say which ticket ID or article name the answer "
        "came from, using only the sources the tool returned. If the "
        "tool returns nothing useful, say so plainly and do not guess."
    ),
)


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else "How do I fix the VPN connection?"
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
