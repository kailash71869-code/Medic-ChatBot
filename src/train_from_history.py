"""Extract clean medical Q&A pairs from all users' chat history for retrieval-based learning & fine-tuning export."""

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.medical_answer import is_junk_chunk

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for",
    "and", "or", "with", "what", "how", "why", "when", "where", "can", "could", "should",
    "would", "do", "does", "did", "i", "me", "my", "you", "your", "it", "this", "that",
    "please", "tell", "about", "explain", "give", "good", "best", "some", "any", "have",
    "has", "had", "got",
}

REFUSAL_MARKERS = (
    "only answer **medical and health-related**",
    "please ask only medical-related questions",
    "couldn't find a reliable summary",
    "i don't know",
    "i do not know",
    "sorry, the assistant encountered",
    "you're welcome",
    "take care!",
    "i'm **medic-chatbot**, your medical reference assistant",
    "hello! i'm **medic-chatbot**",
    "medical reference details",
)

PII_REDACT_REGEX = re.compile(
    r"([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+|\+?\d[\d\s\-().]{7,15}\d)"
)

_learned_lock = threading.Lock()
_learned_state: dict = {
    "pairs": [],
    "last_trained_at": None,
    "source_chats": 0,
    "skipped_turns": 0,
}


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in STOP_WORDS}


def _is_good_qa_pair(question: str, answer: str) -> bool:
    q = (question or "").strip()
    a = (answer or "").strip()
    if len(q.split()) < 2 or len(a.split()) < 15:
        return False
    a_lower = a.lower()
    if any(marker in a_lower for marker in REFUSAL_MARKERS):
        return False
    if a.endswith("?"):
        return False
    if is_junk_chunk(a):
        return False
    # Avoid memorizing repetitive gibberish like "I don't know. I don't know."
    words = a_lower.split()
    if len(set(words)) / max(len(words), 1) < 0.35:
        return False
    return True


def _redact_pii(text: str) -> str:
    return PII_REDACT_REGEX.sub("[redacted]", text).strip()


def extract_clean_qa_pairs(history_data: dict) -> tuple[list[dict], int, int]:
    """Return (deduplicated_pairs, total_chats_scanned, skipped_turns)."""
    pairs_by_key: dict[str, dict] = {}
    skipped = 0

    for chat_session in history_data.values():
        messages = chat_session.get("messages", [])
        if not isinstance(messages, list):
            continue
        for i in range(len(messages) - 1):
            cur = messages[i]
            nxt = messages[i + 1]
            if cur.get("role") != "user" or nxt.get("role") != "assistant":
                continue
            q = _redact_pii(str(cur.get("content", "")))
            a = _redact_pii(str(nxt.get("content", "")))
            if not _is_good_qa_pair(q, a):
                skipped += 1
                continue
            tokens = _tokenize(q)
            if not tokens:
                skipped += 1
                continue
            norm_key = " ".join(sorted(tokens))
            existing = pairs_by_key.get(norm_key)
            # Keep the richer/newer answer for identical questions
            if existing is None or len(a) > len(existing["answer"]):
                pairs_by_key[norm_key] = {
                    "question": q,
                    "answer": a,
                    "tokens": sorted(tokens),
                }

    return list(pairs_by_key.values()), len(history_data), skipped


def train_from_history_file(
    history_file: Path,
    export_file: Path,
    upsert_pinecone: bool = False,
) -> dict:
    """Build in-memory learned Q&A index and write JSONL dataset from all users' history."""
    if history_file.exists():
        try:
            history_data = json.loads(history_file.read_text(encoding="utf-8"))
            if not isinstance(history_data, dict):
                history_data = {}
        except (json.JSONDecodeError, OSError):
            history_data = {}
    else:
        history_data = {}

    pairs, chat_count, skipped = extract_clean_qa_pairs(history_data)

    export_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {"instruction": p["question"], "output": p["answer"]},
            ensure_ascii=False,
        )
        for p in pairs
    ]
    export_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    now_ms = int(time.time() * 1000)
    with _learned_lock:
        _learned_state.update(
            {
                "pairs": pairs,
                "last_trained_at": now_ms,
                "source_chats": chat_count,
                "skipped_turns": skipped,
            }
        )

    upserted = 0
    if upsert_pinecone and pairs:
        from dotenv import load_dotenv
        from langchain_core.documents import Document
        from langchain_pinecone import PineconeVectorStore
        from src.helper import download_hugging_face_embeddings

        load_dotenv(BASE_DIR / ".env")
        index_name = (os.environ.get("PINECONE_INDEX_NAME") or "medical-chatbot").strip()
        embeddings = download_hugging_face_embeddings()
        vs = PineconeVectorStore.from_existing_index(index_name=index_name, embedding=embeddings)
        docs = [
            Document(
                page_content=f"Q: {p['question']}\nA: {p['answer']}",
                metadata={"source": "learned_user_history"},
            )
            for p in pairs
        ]
        vs.add_documents(docs)
        upserted = len(docs)

    return {
        "learned_pairs": len(pairs),
        "source_chats": chat_count,
        "skipped_turns": skipped,
        "export_file": str(export_file),
        "upserted_to_pinecone": upserted,
        "last_trained_at": now_ms,
    }


def get_training_stats(export_file: Path) -> dict:
    with _learned_lock:
        return {
            "learned_pairs": len(_learned_state["pairs"]),
            "source_chats": _learned_state["source_chats"],
            "skipped_turns": _learned_state["skipped_turns"],
            "last_trained_at": _learned_state["last_trained_at"],
            "export_file": str(export_file),
            "export_exists": export_file.exists(),
        }


def find_learned_answer(question: str, min_similarity: float = 0.72) -> str | None:
    """Return a high-confidence answer previously verified in user chat history."""
    q_tokens = _tokenize(question)
    if not q_tokens:
        return None
    with _learned_lock:
        pairs = list(_learned_state["pairs"])
    best_score = 0.0
    best_answer = None
    for pair in pairs:
        p_tokens = set(pair["tokens"])
        if not p_tokens:
            continue
        inter = len(q_tokens & p_tokens)
        union = len(q_tokens | p_tokens)
        score = inter / union if union else 0.0
        if score > best_score:
            best_score = score
            best_answer = pair["answer"]
    return best_answer if best_score >= min_similarity else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build learned medical Q&A dataset from chat_history.json")
    parser.add_argument(
        "--history",
        default=os.environ.get("HISTORY_FILE", str(BASE_DIR / "chat_history.json")),
        help="Path to chat_history.json",
    )
    parser.add_argument(
        "--out",
        default=os.environ.get("LEARNED_QA_FILE", str(BASE_DIR / "learned_medical_qa.jsonl")),
        help="Output JSONL file",
    )
    parser.add_argument(
        "--upsert-pinecone",
        action="store_true",
        help="Also upsert clean learned Q&A pairs into Pinecone",
    )
    args = parser.parse_args()
    result = train_from_history_file(
        Path(args.history),
        Path(args.out),
        upsert_pinecone=args.upsert_pinecone,
    )
    print(json.dumps(result, indent=2))
