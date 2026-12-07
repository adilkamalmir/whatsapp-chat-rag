# WhatsApp Chat RAG

A local Retrieval-Augmented Generation (RAG) pipeline for searching and asking questions about exported WhatsApp group chats using [Ollama](https://ollama.com/).

Everything runs locally on your machine—no chat data leaves your computer.

## Features

- **WhatsApp Export Parser**: Cleans invisible formatting/bidi characters, handles multi-line messages, and filters out media placeholders and system events.
- **Conversation-Aware Chunking**: Groups messages into overlapping time-windowed chunks (30-minute gaps, max 15 messages or 2,400 characters) while preserving timestamps and participants.
- **Hybrid Retrieval**: Combines dense vector search (via Ollama embeddings) and lexical search (`BM25Okapi`) using Reciprocal Rank Fusion (RRF).
- **Local Q&A**: Supports both one-off questions (`ask`, with optional `--sender` filtering and `--sources`) and interactive chat (`chat`).

## Prerequisites

- **Python 3.10+**
- **[Ollama](https://ollama.com/)** installed and running locally

Pull the default embedding and chat models (or use your own via `--embed-model` and `--model`):

```bash
ollama pull nomic-embed-text
ollama pull qwen3.5:4b
```

## Setup

1. Clone this repository and create a virtual environment:

   ```bash
   git clone https://github.com/adilkamalmir/whatsapp-chat-rag.git
   cd whatsapp-chat-rag
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## How to Export Your WhatsApp Chat

1. Open the WhatsApp group chat on your phone.
2. Tap the group name to open **Group Info**.
3. Select **Export Chat** → **Without Media**.
4. Unzip the downloaded archive and place `_chat.txt` inside a `data/` directory in the project root:

   ```text
   whatsapp-chat-rag/
   ├── data/
   │   └── _chat.txt
   └── rag.py
   ```

> **Note:** `rag.py` expects timestamps in the format `[YYYY-MM-DD, H:MM:SS AM/PM] Sender: Message` (standard iOS/macOS WhatsApp export format). If your export uses a different locale/date format, adjust `MESSAGE_LINE_RE` and `datetime.strptime` in `rag.py`.

## Usage

### 1. Build the Index

Parse, chunk, and embed your chat export (creates `chunks.json` and `embeddings.npy`, both gitignored):

```bash
python rag.py index
```

You can also pass a custom file path or embedding model:

```bash
python rag.py index --chat path/to/_chat.txt --embed-model nomic-embed-text
```

### 2. Ask a Single Question

```bash
python rag.py ask "When did people talk about the weekend trip?"
```

Useful flags:

- `--sources`: Print the retrieved chat excerpts used to answer.
- `--sender "Alice"`: Restrict retrieval to chunks where a participant's name matches.
- `--top-k 8`: Number of chunks to retrieve (default: `6`).
- `--model <name>`: Override the chat model (default: `qwen3.5:4b`).
- `--embed-model <name>`: Override the embedding model (default: `nomic-embed-text`).
- `--think`: Enable thinking mode for supported models.

### 3. Interactive Chat

Start a multi-turn Q&A session:

```bash
python rag.py chat
```

Optional flags: `--model`, `--embed-model`, `--top-k`, and `--sources`. Type `exit`, `quit`, or `q` to leave.
