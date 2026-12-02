# RAG support agent

I built this as my third agent project. It answers support questions by looking things up first, instead of guessing.

The idea is simple. I have a small set of support tickets and a few knowledge base articles, the same data from my MCP support tools project. This agent turns them into a searchable vector store, and when someone asks a question it searches that store and answers from what it finds. It also says which ticket or article the answer came from, so you can check it yourself.

## What it does

- You ask a question, for example "How do I fix the VPN connection?"
- The agent searches the tickets and articles for the best matches.
- It answers using only what it found. If nothing matches, it says so instead of making something up.

## Stack

- LangGraph and LangChain for the agent
- Ollama, running locally, for chat (llama3.1) and embeddings (nomic-embed-text)
- Chroma as the vector store, saved locally in `chroma_db`
- Streamlit for the web chat page

Everything runs on my own machine. No API keys, no cloud.

## How to run it

Make sure Ollama is installed and running, then pull the embedding model:

```bash
ollama pull nomic-embed-text
```

Set up a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Build the search index (do this once, and again if the tickets or articles change):

```bash
python build_index.py
```

Ask a question:

```bash
python agent.py "How do I fix the VPN connection?"
```

You can leave the question out and it will ask the VPN question by default.

## Web chat

There is also a chat page for the agent:

```bash
streamlit run app.py
```

It opens in your browser at http://localhost:8501. Ask questions there instead of the terminal, and the agent remembers the conversation, so you can ask follow-up questions.

## What I learned

- How retrieval works in practice: split the data into documents, embed them, store them, and search by meaning instead of keywords.
- Why the agent needs a clear instruction to cite its source and to say when it found nothing. Without that it will happily answer from nothing.
- That the embedding model matters as much as the chat model. The chat model only sees what the search brings back, so a bad search means a bad answer.
- How a chat page keeps the conversation in memory, so follow-up questions work. The page remembers the messages and sends the whole conversation to the agent each time.
