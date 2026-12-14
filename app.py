import json
import logging
import os
from pathlib import Path
import re
import warnings

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
warnings.filterwarnings("ignore")
logging.getLogger("urllib3").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

from flask import Flask, render_template, jsonify, request
from waitress import serve
from src.helper import download_hugging_face_embeddings, load_llm
from src.store_index import store_index
from src.prompt import system_prompt
from langchain_pinecone import PineconeVectorStore
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from dotenv import load_dotenv

app = Flask(
    __name__,
    template_folder="frontpage/dist",
    static_folder="frontpage/dist/assets",
    static_url_path="/assets",
)

load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
if PINECONE_API_KEY:
    os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

embeddings = download_hugging_face_embeddings()

index_name = "medical-chatbot"

docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 2})

llm = load_llm(temperature=0.3, max_new_tokens=500)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ]
)

question_answer_chain = create_stuff_documents_chain(llm, prompt)

NON_MEDICAL_MSG = "I am a medical bot. Please ask only medical-related questions."
MEDICAL_HINTS = (
    "fever", "cold", "cough", "pain", "ache", "headache", "acne", "dengue", "malaria",
    "diabetes", "blood", "pressure", "hypertension", "infection", "virus", "bacteria",
    "medicine", "tablet", "drug", "pill", "dose", "cure", "treat", "treatment", "symptom",
    "disease", "illness", "sick", "doctor", "hospital", "cancer", "heart", "lung", "skin",
    "allergy", "asthma", "stomach", "liver", "kidney", "brain", "nerve", "vitamin",
    "antibiotic", "vaccine", "injury", "wound", "burn", "fracture", "anxiety", "depression",
    "sleep", "throat", "ear", "eye", "tooth", "dental", "pregnant", "pregnancy", "health",
    "medical", "diagnos", "therapy", "rash", "swelling", "vomit", "nausea", "diarrhea",
)


def is_medical_query(msg: str, top_score: float) -> bool:
    lower = msg.lower()
    if any(word in lower for word in MEDICAL_HINTS):
        return True
    return top_score >= 0.42


def clean_medical_text(text: str) -> str:
    text = re.sub(r"GALE ENCYCLOPEDIA OF MEDICINE\s*\d*", "", text)
    text = re.sub(r"GEM\s*-\s*\d+\s*to\s*\d+.*?Page\s*\d+", "", text)
    text = re.sub(r"\(Photograph by[^)]*\)", "", text)
    return " ".join(text.split())


def run_rag_with_history(msg: str, chat_history: list) -> str:
    last_user_msg = ""
    for m in reversed(chat_history):
        if isinstance(m, HumanMessage):
            last_user_msg = m.content
            break
    search_query = f"{last_user_msg} {msg}".strip() if last_user_msg else msg

    docs_with_scores = docsearch.similarity_search_with_score(search_query, k=3)
    docs = [doc for doc, _ in docs_with_scores]
    for doc in docs:
        doc.page_content = clean_medical_text(doc.page_content)
    top_score = docs_with_scores[0][1] if docs_with_scores else 0.0

    if not is_medical_query(search_query, top_score):
        return NON_MEDICAL_MSG

    llm_docs = docs[:2]
    answer = clean_medical_text(
        str(question_answer_chain.invoke({"input": msg, "chat_history": chat_history, "context": llm_docs}))
    )

    if (
        not answer
        or "i don't know" in answer.lower()
        or answer.endswith("?")
        or len(answer.split()) < 20
    ) and docs:
        passages = []
        for d in docs[:2]:
            cleaned = clean_medical_text(d.page_content)
            if cleaned and cleaned not in passages:
                passages.append(cleaned[:320].rsplit(" ", 1)[0] + "...")
        details = "\n\n".join(passages)
        if answer and "i don't know" not in answer.lower() and not answer.endswith("?"):
            return f"{answer}\n\nMedical Reference Details:\n{details}\n\nNote: Always consult a qualified doctor for a proper diagnosis and treatment plan."
        return f"Medical Reference Details:\n{details}\n\nNote: Always consult a qualified doctor for a proper diagnosis and treatment plan."
    return answer

HISTORY_FILE = Path("chat_history.json")


def load_all_history() -> dict:
    if not HISTORY_FILE.exists():
        return {}
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_all_history(data: dict) -> None:
    HISTORY_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def to_langchain_messages(turns: list) -> list:
    messages = []
    for turn in turns[-4:]:
        role = turn.get("role")
        content = turn.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/history", methods=["GET"])
def get_history():
    data = load_all_history()
    session_id = request.args.get("session_id")
    if session_id:
        return jsonify(data.get(session_id, {"id": session_id, "title": "New chat", "messages": []}))
    sessions = list(data.values())
    sessions.reverse()
    return jsonify(sessions)


@app.route("/history/<session_id>", methods=["DELETE"])
def delete_history(session_id):
    data = load_all_history()
    if session_id in data:
        del data[session_id]
        save_all_history(data)
    return jsonify({"deleted": session_id})


@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form.get("msg")
    session_id = request.form.get("session_id")
    if not msg:
        json_data = request.get_json(silent=True) or {}
        msg = json_data.get("msg") or request.args.get("msg", "")
        session_id = session_id or json_data.get("session_id") or request.args.get("session_id")
    msg = msg.strip()
    if not msg:
        return "Please enter a question.", 400

    session_id = session_id or "default"
    all_history = load_all_history()
    session = all_history.get(
        session_id,
        {
            "id": session_id,
            "title": msg[:36] + ("..." if len(msg) > 36 else ""),
            "messages": [],
        },
    )
    if not session.get("messages"):
        session["title"] = msg[:36] + ("..." if len(msg) > 36 else "")

    chat_history = to_langchain_messages(session["messages"])
    answer = run_rag_with_history(msg, chat_history)

    session["messages"].append({"role": "user", "content": msg})
    session["messages"].append({"role": "assistant", "content": answer})
    all_history[session_id] = session
    save_all_history(all_history)

    return answer


if __name__ == "__main__":
    print("Medic-ChatBot running at http://localhost:8080", flush=True)
    serve(app, host="0.0.0.0", port=8080)