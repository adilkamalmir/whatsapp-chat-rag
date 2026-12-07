#!/usr/bin/env python3
"""Local RAG pipeline for exported WhatsApp group chats using Ollama."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import ollama
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CHAT_PATH = BASE_DIR / "data" / "_chat.txt"
CHUNKS_PATH = BASE_DIR / "chunks.json"
EMBEDDINGS_PATH = BASE_DIR / "embeddings.npy"

DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_CHAT_MODEL = "qwen3.5:4b"

# Invisible bidi/formatting chars WhatsApp inserts around timestamps and @mentions
INVISIBLE_CHARS_RE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
NBSP_RE = re.compile(r"[\u202f\xa0]")

# Matches e.g. "[2026-11-24, 11:43:10 AM] ~ Alice: Hello"
MESSAGE_LINE_RE = re.compile(
    r"^\[(\d{4}-\d{2}-\d{2}),\s*(\d{1,2}:\d{2}:\d{2}\s*[AP]M)\]\s*([^:]+?):\s*(.*)$"
)

EDITED_SUFFIX_RE = re.compile(r"\s*<This message was edited>$")

NOISE_EXACT = {
    "",
    "image omitted",
    "video omitted",
    "audio omitted",
    "document omitted",
    "sticker omitted",
    "gif omitted",
    "contact card omitted",
    "this message was deleted",
    "you deleted this message",
}

SYSTEM_PATTERNS = (
    "messages and calls are end-to-end encrypted",
    "requested to join.",
    "joined from the community.",
    "created the group:",
    "changed this group",
    "reset this group's invite link",
    "turned on admin approval",
    "turned on send for admin review",
    "changed the settings",
    "you added ",
    "added ",
    " left",
    " removed ",
)


@dataclass
class Message:
    timestamp: datetime
    sender: str
    text: str


@dataclass
class Chunk:
    id: int
    start_time: str
    end_time: str
    participants: list[str]
    message_count: int
    text: str


def clean_line(raw: str) -> str:
    """Strip invisible WhatsApp bidi markers and normalize non-breaking spaces."""
    text = INVISIBLE_CHARS_RE.sub("", raw)
    return NBSP_RE.sub(" ", text).rstrip("\r\n")


def is_noise_message(sender: str, text: str) -> bool:
    """Return True for media placeholders, deleted notices, and group admin events."""
    lowered = text.strip().lower()
    if lowered in NOISE_EXACT:
        return True
    return any(pat in lowered for pat in SYSTEM_PATTERNS)


def parse_whatsapp_chat(path: Path) -> list[Message]:
    """Parse an exported WhatsApp _chat.txt file into cleaned Message objects."""
    messages: list[Message] = []
    current: Message | None = None

    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = clean_line(raw_line)
            match = MESSAGE_LINE_RE.match(line)
            if match:
                if current is not None and not is_noise_message(current.sender, current.text):
                    messages.append(current)

                date_str, time_str, raw_sender, body = match.groups()
                ts = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %I:%M:%S %p")
                sender = raw_sender.removeprefix("~ ").strip()
                body = EDITED_SUFFIX_RE.sub("", body).strip()
                current = Message(timestamp=ts, sender=sender, text=body)
            elif current is not None:
                # Continuation of a multi-line message
                cont = EDITED_SUFFIX_RE.sub("", line).strip()
                if cont:
                    current.text = f"{current.text}\n{cont}" if current.text else cont

    if current is not None and not is_noise_message(current.sender, current.text):
        messages.append(current)

    return messages


def format_message(msg: Message) -> str:
    return f"[{msg.timestamp.strftime('%Y-%m-%d %H:%M')}] {msg.sender}: {msg.text}"


def chunk_messages(
    messages: list[Message],
    gap_minutes: int = 30,
    max_messages: int = 15,
    max_chars: int = 2400,
    overlap_messages: int = 2,
) -> list[Chunk]:
    """Group messages into conversation windows by time gaps and size limits."""
    if not messages:
        return []

    chunks: list[Chunk] = []
    window: list[Message] = []

    def flush(msgs: list[Message]) -> None:
        if not msgs:
            return
        chunks.append(
            Chunk(
                id=len(chunks),
                start_time=msgs[0].timestamp.isoformat(timespec="minutes"),
                end_time=msgs[-1].timestamp.isoformat(timespec="minutes"),
                participants=sorted({m.sender for m in msgs}),
                message_count=len(msgs),
                text="\n".join(format_message(m) for m in msgs),
            )
        )

    for msg in messages:
        if not window:
            window.append(msg)
            continue

        gap = (msg.timestamp - window[-1].timestamp).total_seconds() / 60.0
        projected_chars = sum(len(format_message(m)) + 1 for m in window) + len(format_message(msg))

        if gap > gap_minutes:
            flush(window)
            window = [msg]
        elif len(window) >= max_messages or projected_chars > max_chars:
            flush(window)
            # Keep a small overlap so ongoing threads stay connected across chunks
            window = window[-overlap_messages:] + [msg] if overlap_messages > 0 else [msg]
        else:
            window.append(msg)

    flush(window)
    return chunks


def embed_texts(texts: list[str], model: str, batch_size: int = 32) -> np.ndarray:
    """Compute L2-normalized embeddings via Ollama in batches."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = ollama.embed(model=model, input=batch)
        vectors.extend(resp["embeddings"])

    arr = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def build_index(chat_path: Path, embed_model: str) -> None:
    if not chat_path.exists():
        sys.exit(f"Chat file not found: {chat_path}")

    messages = parse_whatsapp_chat(chat_path)
    chunks = chunk_messages(messages)
    print(f"Parsed {len(messages)} messages -> {len(chunks)} conversation chunks.")
    print(f"Embedding chunks with '{embed_model}'...")

    embeddings = embed_texts([c.text for c in chunks], model=embed_model)
    CHUNKS_PATH.write_text(json.dumps([asdict(c) for c in chunks], indent=2), encoding="utf-8")
    np.save(EMBEDDINGS_PATH, embeddings)
    print(f"Saved index to {CHUNKS_PATH.name} and {EMBEDDINGS_PATH.name} (shape {embeddings.shape}).")


def load_index() -> tuple[list[Chunk], np.ndarray, BM25Okapi]:
    if not CHUNKS_PATH.exists() or not EMBEDDINGS_PATH.exists():
        sys.exit("Index not found. Run `python rag.py index` first.")

    raw_chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    chunks = [Chunk(**item) for item in raw_chunks]
    embeddings = np.load(EMBEDDINGS_PATH)
    tokenized = [re.findall(r"\w+", c.text.lower()) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    return chunks, embeddings, bm25


def retrieve(
    query: str,
    chunks: list[Chunk],
    embeddings: np.ndarray,
    bm25: BM25Okapi,
    embed_model: str,
    top_k: int = 6,
    sender_filter: str | None = None,
) -> list[Chunk]:
    """Hybrid dense + BM25 retrieval combined with Reciprocal Rank Fusion (RRF)."""
    candidate_indices = [
        i
        for i, c in enumerate(chunks)
        if not sender_filter or any(sender_filter.lower() in p.lower() for p in c.participants)
    ]
    if not candidate_indices:
        return []

    q_vec = embed_texts([query], model=embed_model)[0]
    dense_scores = embeddings @ q_vec
    dense_ranked = sorted(candidate_indices, key=lambda i: float(dense_scores[i]), reverse=True)

    q_tokens = re.findall(r"\w+", query.lower())
    bm25_scores = bm25.get_scores(q_tokens)
    bm25_ranked = sorted(candidate_indices, key=lambda i: float(bm25_scores[i]), reverse=True)

    rrf_k = 60
    fused: dict[int, float] = {}
    for rank, idx in enumerate(dense_ranked[: top_k * 3]):
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
    for rank, idx in enumerate(bm25_ranked[: top_k * 3]):
        if bm25_scores[idx] > 0:
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)

    top_indices = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
    return [chunks[i] for i in top_indices]


def answer_question(
    query: str,
    chunks: list[Chunk],
    embeddings: np.ndarray,
    bm25: BM25Okapi,
    embed_model: str,
    chat_model: str,
    top_k: int,
    sender_filter: str | None,
    show_sources: bool,
    think: bool = False,
) -> None:
    hits = retrieve(
        query=query,
        chunks=chunks,
        embeddings=embeddings,
        bm25=bm25,
        embed_model=embed_model,
        top_k=top_k,
        sender_filter=sender_filter,
    )
    if not hits:
        print("No matching chat excerpts found.")
        return

    context = "\n\n---\n\n".join(
        f"[Excerpt {idx + 1} | {c.start_time} to {c.end_time}]\n{c.text}"
        for idx, c in enumerate(hits)
    )

    system_prompt = (
        "You are a helpful assistant answering questions about a WhatsApp group chat. "
        "Answer strictly using the provided chat excerpts. "
        "Cite senders and dates/times when relevant. If the excerpts don't contain "
        "enough information to answer, say so clearly."
    )
    user_prompt = f"Chat Excerpts:\n{context}\n\nQuestion: {query}"

    stream = ollama.chat(
        model=chat_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        think=think,
        stream=True,
    )
    for part in stream:
        print(part["message"]["content"], end="", flush=True)
    print()

    if show_sources:
        print("\n--- Retrieved Excerpts ---")
        for idx, c in enumerate(hits, 1):
            print(f"\n[{idx}] {c.start_time} .. {c.end_time} ({c.message_count} msgs)")
            print(c.text[:400] + ("..." if len(c.text) > 400 else ""))


def interactive_chat(
    chunks: list[Chunk],
    embeddings: np.ndarray,
    bm25: BM25Okapi,
    embed_model: str,
    chat_model: str,
    top_k: int,
    show_sources: bool,
    think: bool = False,
) -> None:
    print(f"WhatsApp RAG ready ({len(chunks)} chunks, model={chat_model}). Type 'exit' to quit.\n")
    while True:
        try:
            query = input("Ask> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query or query.lower() in {"exit", "quit", "q"}:
            break
        answer_question(
            query=query,
            chunks=chunks,
            embeddings=embeddings,
            bm25=bm25,
            embed_model=embed_model,
            chat_model=chat_model,
            top_k=top_k,
            sender_filter=None,
            show_sources=show_sources,
        )
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local WhatsApp Group Chat RAG with Ollama")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Parse, chunk, and embed the WhatsApp chat")
    p_index.add_argument("--chat", type=Path, default=DEFAULT_CHAT_PATH)
    p_index.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)

    p_ask = sub.add_parser("ask", help="Ask a single question")
    p_ask.add_argument("question")
    p_ask.add_argument("--model", default=DEFAULT_CHAT_MODEL)
    p_ask.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    p_ask.add_argument("--top-k", type=int, default=6)
    p_ask.add_argument("--sender", default=None, help="Filter chunks by participant name")
    p_ask.add_argument("--sources", action="store_true", help="Print retrieved excerpts")
    p_ask.add_argument("--think", action="store_true", help="Enable model thinking mode")

    p_chat = sub.add_parser("chat", help="Interactive Q&A session")
    p_chat.add_argument("--model", default=DEFAULT_CHAT_MODEL)
    p_chat.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    p_chat.add_argument("--top-k", type=int, default=6)
    p_chat.add_argument("--sources", action="store_true", help="Print retrieved excerpts")

    args = parser.parse_args()

    if args.command == "index":
        build_index(args.chat, args.embed_model)
    elif args.command == "ask":
        chunks, embeddings, bm25 = load_index()
        answer_question(
            query=args.question,
            chunks=chunks,
            embeddings=embeddings,
            bm25=bm25,
            embed_model=args.embed_model,
            chat_model=args.model,
            top_k=args.top_k,
            sender_filter=args.sender,
            show_sources=args.sources,
            think=args.think,
        )
    elif args.command == "chat":
        chunks, embeddings, bm25 = load_index()
        interactive_chat(
            chunks=chunks,
            embeddings=embeddings,
            bm25=bm25,
            embed_model=args.embed_model,
            chat_model=args.model,
            top_k=args.top_k,
            show_sources=args.sources,
        )


if __name__ == "__main__":
    main()
