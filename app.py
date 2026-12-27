import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
import uuid
import warnings
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
warnings.filterwarnings("ignore")
logging.getLogger("urllib3").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

from flask import Flask, Response, jsonify, render_template, request, send_from_directory, session as flask_session
from werkzeug.security import check_password_hash, generate_password_hash
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_pinecone import PineconeVectorStore
from waitress import serve

from src.cache import ANSWER_CACHE_TTL, cache
from src.helper import (
    download_hugging_face_embeddings,
    get_active_model_info,
)
from src.llm_router import LLMRequest, build_default_router
from src.medical_answer import (
    SUPPORTED_LANGUAGES,
    clean_pdf_chunk,
    detect_requested_language,
    filter_clean_sentences,
    find_care_guide,
    format_care_guide,
    is_junk_chunk,
    search_medical_web,
    strip_language_instruction,
    translate_markdown,
)
from src.train_from_history import (
    find_learned_answer,
    get_training_stats,
    train_from_history_file,
)

FRONTEND_DIST = BASE_DIR / "frontpage" / "dist"
HISTORY_FILE = Path(os.environ.get("HISTORY_FILE", str(BASE_DIR / "chat_history.json")))
USERS_FILE = Path(os.environ.get("USERS_FILE", str(BASE_DIR / "users.json")))
LEARNED_QA_FILE = Path(os.environ.get("LEARNED_QA_FILE", str(BASE_DIR / "learned_medical_qa.jsonl")))
INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "medical-chatbot")


def _load_or_create_secret_key() -> str:
    env_key = os.environ.get("SECRET_KEY", "").strip()
    if env_key:
        return env_key
    secret_file = USERS_FILE.parent / ".session_secret"
    try:
        if secret_file.exists():
            saved = secret_file.read_text(encoding="utf-8").strip()
            if saved:
                return saved
        secret_file.parent.mkdir(parents=True, exist_ok=True)
        generated = secrets.token_hex(32)
        secret_file.write_text(generated, encoding="utf-8")
        return generated
    except OSError:
        return secrets.token_hex(32)


app = Flask(
    __name__,
    template_folder=str(FRONTEND_DIST),
    static_folder=str(FRONTEND_DIST / "assets"),
    static_url_path="/assets",
)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SECRET_KEY"] = _load_or_create_secret_key()
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=30)

logger = logging.getLogger("medic_chatbot")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

history_lock = threading.Lock()
users_lock = threading.Lock()
rag_lock = threading.Lock()

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_STRIP_REGEX = re.compile(r"[\s\-().]+")
PHONE_VALID_REGEX = re.compile(r"^\+?\d{7,15}$")


def normalize_identifier(raw: str) -> tuple[str | None, str | None, str | None]:
    """Return (canonical_key, kind, display_value) for an email or phone number."""
    value = str(raw or "").strip()
    if not value:
        return None, None, None
    if "@" in value:
        lowered = value.lower()
        if EMAIL_REGEX.match(lowered):
            return f"email:{lowered}", "email", lowered
        return None, None, None
    cleaned = PHONE_STRIP_REGEX.sub("", value)
    if PHONE_VALID_REGEX.match(cleaned):
        return f"phone:{cleaned}", "phone", cleaned
    return None, None, None


_rag_state: dict = {
    "initialized": False,
    "initializing": False,
    "error": None,
    "docsearch": None,
    "router": build_default_router(temperature=0.3, max_new_tokens=600),
    "model_info": get_active_model_info(),
}

NON_MEDICAL_MSG = (
    "I'm **Medic-ChatBot**, and I only answer **medical and health-related** questions — "
    "such as symptoms, diseases, treatments, medicines, nutrition, or first aid.\n\n"
    "Please ask a medical question (in English or any language you prefer), and I'll be glad to help!"
)

# Explicit non-medical blocklist ensures off-topic questions like "what is docker" are always rejected
NON_MEDICAL_REGEX = re.compile(
    r"\b("
    r"docker|kubernetes|k8s|container|containers|dockerfile|devops|ci/cd|cicd|jenkins|terraform|"
    r"python|javascript|typescript|java|golang|rust|ruby|php|swift|kotlin|html|css|sql|nosql|"
    r"mongodb|postgres|mysql|redis|react|angular|vue|nextjs|nodejs|django|flask|fastapi|"
    r"git|github|gitlab|bitbucket|linux|ubuntu|debian|windows|macos|android|ios|api|rest|graphql|"
    r"vscode|programming|coding|software|hardware|laptop|computer|cpu|gpu|ram|ssd|wifi|router|"
    r"blockchain|bitcoin|crypto|ethereum|nft|chatgpt|openai|machine\s+learning|algorithm|"
    r"football|soccer|cricket|basketball|tennis|fifa|ipl|movie|movies|netflix|song|songs|music|"
    r"actor|actress|celebrity|game|games|gaming|pubg|minecraft|gta|playstation|xbox|"
    r"president|prime\s+minister|election|politics|parliament|stock\s+market|forex|loan|tax|"
    r"weather|temperature\s+today|forecast|capital\s+of|history\s+of\s+war|math|algebra|calculus|"
    r"poem|story|joke|jokes|essay|resume|interview\s+questions|car|bike|motorcycle|flight|hotel"
    r")\b",
    re.IGNORECASE,
)

# Only genuine pronoun/medical follow-ups inherit the previous medical turn
STRICT_FOLLOWUP_PATTERN = re.compile(
    r"\b(it|that|this|those|these|them|its|above|previous|more\s+details?|explain\s+more|"
    r"how\s+to\s+(cure|treat|prevent|manage)|what\s+about\s+(kids|children|adults|pregnancy)|"
    r"side\s+effects?|dosage|repeat|say\s+(it|that)\s+again)\b",
    re.IGNORECASE,
)

GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|hii+|good\s+(morning|afternoon|evening)|greetings|yo)\b[\s!.?]*$",
    re.IGNORECASE,
)
THANKS_PATTERN = re.compile(
    r"^\s*(thanks|thank\s+you|ty|appreciate\s+it|ok(ay)?\s+thanks?)\b[\s!.?]*$",
    re.IGNORECASE,
)
BYE_PATTERN = re.compile(
    r"^\s*(bye|goodbye|see\s+you|take\s+care)\b[\s!.?]*$",
    re.IGNORECASE,
)
IDENTITY_PATTERN = re.compile(
    r"\b(who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|help\s+me)\b",
    re.IGNORECASE,
)

# Word-boundary patterns prevent false positives like "ear" in "year"/"learn"/"weather"
# or "pain" in "paint", "ache" in "teacher", "pill" in "pillow".
MEDICAL_REGEX = re.compile(
    r"\b("
    r"fever|fevers|cold|colds|cough|coughs|coughing|flu|influenza|pain|pains|painful|"
    r"ache|aches|aching|headache|headaches|migraine|acne|pimple|pimples|dengue|malaria|"
    r"typhoid|cholera|tuberculosis|diabetes|diabetic|insulin|glucose|blood|pressure|"
    r"hypertension|hypotension|cholesterol|infection|infections|infected|virus|viral|"
    r"bacteria|bacterial|fungal|fungus|parasite|medicine|medicines|medication|medications|"
    r"tablet|tablets|drug|drugs|pill|pills|dose|dosage|cure|cures|cured|treat|treated|"
    r"treatment|treatments|symptom|symptoms|disease|diseases|disorder|syndrome|condition|"
    r"illness|sick|sickness|doctor|doctors|physician|hospital|clinic|nurse|patient|cancer|"
    r"tumor|tumour|heart|cardiac|chest|lung|lungs|pulmonary|skin|dermatitis|eczema|psoriasis|"
    r"allergy|allergies|allergic|asthma|stomach|gastric|ulcer|liver|hepatic|kidney|renal|"
    r"brain|neuro\w*|nerve|nerves|spine|joint|joints|arthritis|bone|bones|muscle|muscles|"
    r"vitamin|vitamins|nutrient|mineral|deficiency|antibiotic|antibiotics|vaccine|vaccines|"
    r"vaccination|immuniz\w*|injury|injuries|wound|wounds|cut|bruise|burn|burns|sunburn|"
    r"fracture|sprain|anxiety|depression|mental|stress|sleep|insomnia|throat|tonsils|sinus|"
    r"ear|ears|earache|eye|eyes|vision|tooth|teeth|dental|gum|gums|pregnant|pregnancy|"
    r"prenatal|period|menstru\w*|health|healthy|medical|diagnos\w*|therapy|therapies|rash|"
    r"rashes|itch|itching|swelling|swollen|vomit|vomiting|nausea|nauseous|diarrhea|diarrhoea|"
    r"constipation|dehydration|dizziness|dizzy|fatigue|tiredness|weakness|bleeding|anemia|"
    r"anaemia|thyroid|stroke|seizure|epilepsy|covid|coronavirus|pneumonia|bronchitis|"
    r"hepatitis|jaundice|appendicitis|hernia|kidney\s+stone|gallstone|cpr|first\s+aid|"
    r"side\s+effect|prescription|paracetamol|ibuprofen|aspirin|acetaminophen|amoxicillin|"
    r"alzheimer\w*|parkinson\w*|autism|adhd|obesity|bmi|diet|nutrition|surgery|surgical|"
    r"biopsy|scan|mri|xray|x-ray|ecg|ekg|pulse|oxygen|breathing|breathless|shortness\s+of\s+breath"
    r")\b",
    re.IGNORECASE,
)


def init_rag() -> None:
    """Initialize embeddings, Pinecone vector store, and LLM once (thread-safe)."""
    if _rag_state["initialized"]:
        return
    with rag_lock:
        if _rag_state["initialized"]:
            return

        pinecone_api_key = os.environ.get("PINECONE_API_KEY")
        if not pinecone_api_key:
            raise RuntimeError("PINECONE_API_KEY is not set in environment or .env")
        os.environ["PINECONE_API_KEY"] = pinecone_api_key

        logger.info("Loading embedding model...")
        embeddings = download_hugging_face_embeddings()

        logger.info("Connecting to Pinecone index '%s'...", INDEX_NAME)
        docsearch = PineconeVectorStore.from_existing_index(
            index_name=INDEX_NAME,
            embedding=embeddings,
        )

        router = _rag_state["router"]
        model_info = router.active_info()
        logger.info("Warming up LLM router (active: %s)...", model_info["label"])
        router.warmup()
        model_info = router.active_info()

        _rag_state.update(
            {
                "initialized": True,
                "initializing": False,
                "error": None,
                "docsearch": docsearch,
                "model_info": model_info,
            }
        )
        logger.info("RAG pipeline ready (active: %s).", model_info["label"])


def start_rag_warmup() -> None:
    """Warm up learned history memory, embeddings, Pinecone, and LLM in background."""
    def _warmup() -> None:
        try:
            train_from_history_file(HISTORY_FILE, LEARNED_QA_FILE, upsert_pinecone=False)
        except Exception:
            logger.exception("Learned history warmup warning.")
        _rag_state["initializing"] = True
        try:
            init_rag()
        except Exception as exc:
            _rag_state["initializing"] = False
            _rag_state["error"] = str(exc)
            logger.exception("Background RAG warmup failed — will retry on first medical question.")

    t = threading.Thread(target=_warmup, name="rag-warmup", daemon=True)
    t.start()


def get_conversational_reply(msg: str) -> str | None:
    stripped = msg.strip()
    if GREETING_PATTERN.match(stripped):
        return (
            "Hello! I'm **Medic-ChatBot**, your medical reference assistant. "
            "Ask me about symptoms, conditions, treatments, or medications — how can I help you today?"
        )
    if THANKS_PATTERN.match(stripped):
        return "You're welcome! Let me know if you have any other medical or health-related questions."
    if BYE_PATTERN.match(stripped):
        return "Take care! Feel free to come back anytime with your health questions."
    if IDENTITY_PATTERN.search(stripped) and not MEDICAL_REGEX.search(stripped):
        return (
            "I'm **Medic-ChatBot**, an AI medical assistant grounded in medical reference texts. "
            "You can ask me about:\n\n"
            "- **Conditions & diseases** (what they are and why they occur)\n"
            "- **Common symptoms** and warning signs\n"
            "- **Treatments, medications, and preventive care**\n\n"
            "Note: I provide reference information only and do not replace a qualified doctor."
        )
    return None


def is_medical_query(msg: str, top_score: float, has_medical_history: bool) -> bool:
    if NON_MEDICAL_REGEX.search(msg) and not MEDICAL_REGEX.search(msg):
        return False
    if MEDICAL_REGEX.search(msg):
        return True
    if find_care_guide(msg):
        return True
    if has_medical_history and STRICT_FOLLOWUP_PATTERN.search(msg):
        return True
    # Stricter threshold avoids unrelated terms (like "docker") matching heart/medical passages
    return top_score >= 0.56


def clean_pdf_text(text: str) -> str:
    return clean_pdf_chunk(text)


def clean_answer_text(text: str) -> str:
    text = re.sub(r"GALE ENCYCLOPEDIA OF MEDICINE\s*\d*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"GEM\s*-\s*\d+\s*to\s*\d+.*?Page\s*\d+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\(Photograph by[^)]*\)", "", text, flags=re.IGNORECASE)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.replace("\r\n", "\n").split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def is_low_quality_answer(answer: str) -> bool:
    if not answer:
        return True
    lower = answer.lower().strip()
    if any(
        phrase in lower
        for phrase in (
            "i don't know",
            "i do not know",
            "cannot determine",
            "not mentioned in the context",
            "context does not",
        )
    ):
        return True
    if answer.endswith("?"):
        return True
    if is_junk_chunk(answer):
        return True
    words = answer.split()
    if len(words) < 12:
        return True
    unique_ratio = len(set(w.lower().strip(".,!?;:") for w in words)) / max(len(words), 1)
    if len(words) >= 8 and unique_ratio < 0.35:
        return True
    return False


def format_chatgpt_fallback(msg: str, docs: list, web_result: tuple[str, str] | None, partial_answer: str = "") -> str:
    """Always return a clean, ChatGPT-like structured medical answer — never addresses/citations."""
    guide = find_care_guide(msg)
    web_summary = web_result[0] if web_result else ""

    if guide:
        extra = ""
        if web_summary:
            extra = web_summary
        elif partial_answer and not is_low_quality_answer(partial_answer):
            extra = partial_answer
        return format_care_guide(guide, extra_summary=extra)

    sections: list[str] = []
    main_text = ""
    if partial_answer and not is_low_quality_answer(partial_answer):
        main_text = partial_answer
    elif web_summary:
        main_text = web_summary
    else:
        for doc in docs:
            cleaned = filter_clean_sentences(doc.page_content, max_sentences=4)
            if cleaned and not is_junk_chunk(cleaned):
                main_text = cleaned
                break

    if not main_text:
        return (
            "I couldn't find a reliable summary for that exact term right now. "
            "Try asking with the condition or symptom name (for example: *What helps a headache?* or *Symptoms of dengue*).\n\n"
            "> **Note:** Always consult a qualified healthcare professional for a proper diagnosis and treatment plan."
        )

    sections.append(main_text)
    if web_summary and web_summary not in main_text:
        sections.append(web_summary)
    sections.append(
        "> **Note:** Always consult a qualified doctor or pharmacist for a proper diagnosis, safe dosing, and personalized treatment plan."
    )
    return "\n\n".join(sections)


def _answer_cache_key(msg: str, lang: str = "en", scope: str = "auto") -> str:
    return f"answer:{scope}:{lang}::" + " ".join(msg.lower().split())


def _get_cached_answer(msg: str, lang: str = "en", scope: str = "auto") -> str | None:
    value = cache.get_json(_answer_cache_key(msg, lang, scope))
    return value if isinstance(value, str) else None


def _set_cached_answer(msg: str, answer: str, lang: str = "en", scope: str = "auto") -> None:
    cache.set_json(_answer_cache_key(msg, lang, scope), answer, ANSWER_CACHE_TTL)


def _finalize_language(text: str, target_lang: str, is_local: bool) -> str:
    if not target_lang or target_lang == "en":
        return text
    if is_local:
        return translate_markdown(text, target_lang)
    return text


def run_rag_with_meta(
    msg: str,
    chat_history: list,
    preferred_lang: str = "en",
    mode: str = "auto",
) -> tuple[str, dict]:
    """Run RAG via the flexible multi-provider LLM router and return (answer, meta)."""
    target_lang = detect_requested_language(msg, preferred_lang)
    clean_msg = strip_language_instruction(msg)
    requested_mode = (mode or "auto").strip().lower()

    conversational = get_conversational_reply(clean_msg)
    if conversational:
        return _finalize_language(conversational, target_lang, is_local=True), {
            "provider": "conversational",
            "fallback_used": False,
        }

    # Immediately reject clearly non-medical topics (e.g. "what is docker") before any RAG/model work
    if NON_MEDICAL_REGEX.search(clean_msg) and not MEDICAL_REGEX.search(clean_msg):
        return _finalize_language(NON_MEDICAL_MSG, target_lang, is_local=True), {
            "provider": "policy-filter",
            "fallback_used": False,
        }

    router = _rag_state["router"]
    primary = router.primary_provider(requested_mode)
    prefer_local_fastpath = primary is None or primary.is_local
    cache_scope = "local" if prefer_local_fastpath else primary.name

    # Fast path: serve structured ChatGPT-style care guides instantly in local/offline mode
    guide = find_care_guide(clean_msg)
    if guide and prefer_local_fastpath:
        cached = _get_cached_answer(clean_msg, target_lang, scope="local")
        if cached:
            return cached, {"provider": "cache", "fallback_used": False}
        answer = format_care_guide(guide)
        answer = _finalize_language(answer, target_lang, is_local=True)
        _set_cached_answer(clean_msg, answer, target_lang, scope="local")
        return answer, {"provider": "care-guide", "fallback_used": False}

    if not chat_history:
        cached = _get_cached_answer(clean_msg, target_lang, scope=cache_scope)
        if cached:
            return cached, {"provider": "cache", "fallback_used": False}
        if prefer_local_fastpath:
            learned = find_learned_answer(clean_msg)
            if learned:
                answer = _finalize_language(learned, target_lang, is_local=True)
                _set_cached_answer(clean_msg, answer, target_lang, scope="local")
                return answer, {"provider": "learned", "fallback_used": False}

    init_rag()
    docsearch = _rag_state["docsearch"]
    router = _rag_state["router"]

    last_user_msg = ""
    has_medical_history = False
    for m in reversed(chat_history):
        if isinstance(m, HumanMessage):
            content_text = m.content if isinstance(m.content, str) else str(m.content)
            if not last_user_msg:
                last_user_msg = content_text
            if MEDICAL_REGEX.search(content_text) or find_care_guide(content_text):
                has_medical_history = True

    is_followup = bool(last_user_msg) and bool(STRICT_FOLLOWUP_PATTERN.search(clean_msg))
    search_query = f"{last_user_msg} {clean_msg}".strip() if is_followup else clean_msg

    # For follow-up queries like "explain in Tamil" when previous msg was medical, answer about previous topic
    effective_msg = search_query if is_followup and not MEDICAL_REGEX.search(clean_msg) else clean_msg

    docs_with_scores = docsearch.similarity_search_with_score(effective_msg, k=5)
    raw_docs = [doc for doc, _ in docs_with_scores]
    top_score = float(docs_with_scores[0][1]) if docs_with_scores else 0.0

    if not is_medical_query(clean_msg, top_score, has_medical_history):
        return _finalize_language(NON_MEDICAL_MSG, target_lang, is_local=True), {
            "provider": "policy-filter",
            "fallback_used": False,
        }

    # Keep only clean prose chunks (strictly drop addresses, phone numbers, book lists)
    clean_docs: list[Document] = []
    cleaned_texts: list[str] = []
    for doc in raw_docs:
        cleaned = clean_pdf_chunk(doc.page_content)
        if cleaned and not is_junk_chunk(cleaned):
            doc.page_content = filter_clean_sentences(cleaned, max_sentences=5) or cleaned
            clean_docs.append(doc)
            cleaned_texts.append(doc.page_content)
        if len(clean_docs) >= 2:
            break

    web_result = search_medical_web(effective_msg)

    context_parts = cleaned_texts[:2]
    chain_docs = list(clean_docs[:2])
    if web_result:
        context_parts.insert(0, web_result[0])
        chain_docs.insert(0, Document(page_content=web_result[0]))
    context_text = "\n\n".join(context_parts)

    lang_name = SUPPORTED_LANGUAGES.get(target_lang, "English")
    lang_instruction = (
        f"Respond ONLY in {lang_name}. Keep medical terms clear and natural in {lang_name}."
        if target_lang != "en"
        else "Respond in clear, natural English."
    )

    llm_request = LLMRequest(
        question=effective_msg,
        context_text=context_text,
        docs=chain_docs,
        chat_history=chat_history,
        language_instruction=lang_instruction,
    )

    try:
        result = router.generate(llm_request, mode=requested_mode)
        answer = clean_answer_text(result.text)
        used_provider = result.provider
        is_local = result.is_local
        fallback_used = result.fallback_used
        failed_providers = result.failed_providers
    except Exception:
        logger.exception("All LLM providers failed — serving structured care-guide/web fallback.")
        answer = ""
        used_provider = "care-guide-fallback"
        is_local = True
        fallback_used = True
        failed_providers = []

    if is_low_quality_answer(answer):
        final = format_chatgpt_fallback(effective_msg, clean_docs, web_result, partial_answer="")
    elif len(answer.split()) < 22:
        final = format_chatgpt_fallback(effective_msg, clean_docs, web_result, partial_answer=answer)
    elif is_local:
        final = (
            f"{answer}\n\n"
            "> **Note:** Always consult a qualified doctor or pharmacist for a proper diagnosis and treatment plan."
        )
    else:
        final = answer

    final = _finalize_language(final, target_lang, is_local=is_local)
    # Cache only non-fallback answers so a temporary outage never shadows the primary provider.
    if not chat_history and not fallback_used:
        result_scope = "local" if is_local else used_provider
        _set_cached_answer(clean_msg, final, target_lang, scope=result_scope)

    return final, {
        "provider": used_provider,
        "fallback_used": fallback_used,
        "failed_providers": failed_providers,
    }


def run_rag_with_history(
    msg: str,
    chat_history: list,
    preferred_lang: str = "en",
    mode: str = "auto",
) -> str:
    answer, _ = run_rag_with_meta(msg, chat_history, preferred_lang=preferred_lang, mode=mode)
    return answer


def _atomic_write_json(target: Path, data: dict) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            json.dump(data, tmp_file, indent=2, ensure_ascii=False)
        os.replace(tmp_path, target)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def load_all_history() -> dict:
    if not HISTORY_FILE.exists():
        return {}
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        logger.warning("Failed to read chat history; starting fresh.")
        return {}


def save_all_history(data: dict) -> None:
    """Atomically write chat history JSON so concurrent threads cannot corrupt it."""
    _atomic_write_json(HISTORY_FILE, data)


def load_users() -> dict:
    if not USERS_FILE.exists():
        return {}
    try:
        data = json.loads(USERS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        logger.warning("Failed to read users file; starting fresh.")
        return {}


def save_users(data: dict) -> None:
    _atomic_write_json(USERS_FILE, data)


def public_user(record: dict) -> dict:
    email = record.get("email") or ""
    phone = record.get("phone") or ""
    return {
        "id": record["id"],
        "name": record["name"],
        "email": email,
        "phone": phone,
        "identifier": email or phone or record.get("identifier", ""),
    }


def get_current_user() -> dict | None:
    uid = flask_session.get("user_id")
    if not uid:
        return None
    with users_lock:
        users = load_users()
    for record in users.values():
        if record.get("id") == uid:
            return public_user(record)
    return None


def session_belongs_to_user(chat_session: dict, user_id: str | None) -> bool:
    owner = chat_session.get("owner_id")
    if user_id:
        return owner == user_id
    return owner is None


def to_langchain_messages(turns: list) -> list:
    messages = []
    for turn in turns[-6:]:
        role = turn.get("role")
        content = str(turn.get("content", ""))
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def make_title(text: str) -> str:
    clean = " ".join(text.split())
    return clean[:42] + ("..." if len(clean) > 42 else "")


def sort_sessions(data: dict) -> list:
    sessions = list(data.values())
    # Preserve reverse insertion order as tie-breaker for legacy entries lacking updated_at.
    indexed = list(enumerate(sessions))
    indexed.sort(
        key=lambda item: (item[1].get("updated_at", 0), item[0]),
        reverse=True,
    )
    return [s for _, s in indexed]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    router = _rag_state["router"]
    return jsonify(
        {
            "status": "ok",
            "rag_ready": _rag_state["initialized"],
            "initializing": _rag_state["initializing"],
            "rag_error": _rag_state["error"],
            "model": router.active_info(),
            "llm": router.status(),
            "cache": cache.status(),
        }
    )


@app.route("/auth/me", methods=["GET"])
def auth_me():
    return jsonify({"user": get_current_user()})


@app.route("/auth/signup", methods=["POST"])
def auth_signup():
    payload = request.get_json(silent=True) or {}
    name = str(payload.get("name", "")).strip()
    raw_identifier = (
        payload.get("identifier")
        or payload.get("email")
        or payload.get("phone")
        or ""
    )
    password = str(payload.get("password", ""))

    key, kind, display_val = normalize_identifier(str(raw_identifier))
    if not name or len(name) < 2:
        return jsonify({"error": "Please enter your name (at least 2 characters)."}), 400
    if not key or not kind or not display_val:
        return jsonify({"error": "Please enter a valid email address or phone number."}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters."}), 400

    with users_lock:
        users = load_users()
        # Check both new canonical key and legacy raw email key
        if key in users or (kind == "email" and display_val in users):
            label = "email address" if kind == "email" else "phone number"
            return jsonify({"error": f"An account with this {label} already exists."}), 409
        record = {
            "id": f"usr_{uuid.uuid4().hex[:12]}",
            "name": name[:60],
            "email": display_val if kind == "email" else "",
            "phone": display_val if kind == "phone" else "",
            "identifier": display_val,
            "password_hash": generate_password_hash(password),
            "created_at": int(time.time() * 1000),
        }
        users[key] = record
        save_users(users)

    flask_session.permanent = True
    flask_session["user_id"] = record["id"]
    return jsonify({"user": public_user(record)}), 201


@app.route("/auth/login", methods=["POST"])
def auth_login():
    payload = request.get_json(silent=True) or {}
    raw_identifier = (
        payload.get("identifier")
        or payload.get("email")
        or payload.get("phone")
        or ""
    )
    password = str(payload.get("password", ""))

    if not str(raw_identifier).strip() or not password:
        return jsonify({"error": "Please enter your email or phone number and password."}), 400

    key, kind, display_val = normalize_identifier(str(raw_identifier))
    if not key or not display_val:
        return jsonify({"error": "Please enter a valid email address or phone number."}), 400

    with users_lock:
        users = load_users()
        record = users.get(key) or (users.get(display_val) if kind == "email" else None)

    if not record or not check_password_hash(record.get("password_hash", ""), password):
        return jsonify({"error": "Invalid credentials. Check your email/phone and password."}), 401

    flask_session.permanent = True
    flask_session["user_id"] = record["id"]
    return jsonify({"user": public_user(record)})


@app.route("/auth/logout", methods=["POST"])
def auth_logout():
    flask_session.pop("user_id", None)
    return jsonify({"ok": True})


def _check_admin_access():
    """Localhost-only unless ADMIN_KEY is configured in environment."""
    configured_key = os.environ.get("ADMIN_KEY", "").strip()
    if configured_key:
        provided = request.headers.get("X-Admin-Key") or request.args.get("key", "")
        if provided != configured_key:
            return jsonify({"error": "Unauthorized"}), 401
        return None
    remote = request.remote_addr or ""
    if remote not in ("127.0.0.1", "::1", "localhost"):
        return jsonify({"error": "Admin view is restricted to localhost unless ADMIN_KEY is set."}), 403
    return None


@app.route("/admin/users", methods=["GET"])
def admin_list_users():
    """Return registered users (never password hashes). Localhost-only unless ADMIN_KEY is set."""
    denied = _check_admin_access()
    if denied is not None:
        return denied

    with users_lock:
        users = load_users()
    with history_lock:
        history = load_all_history()

    chat_counts: dict[str, int] = {}
    for chat_session in history.values():
        owner = chat_session.get("owner_id")
        if owner:
            chat_counts[owner] = chat_counts.get(owner, 0) + 1

    items = []
    for record in users.values():
        pub = public_user(record)
        pub["created_at"] = record.get("created_at", 0)
        pub["chat_count"] = chat_counts.get(record["id"], 0)
        items.append(pub)
    items.sort(key=lambda u: u.get("created_at", 0), reverse=True)
    return jsonify({"count": len(items), "users": items})


@app.route("/admin/training-stats", methods=["GET"])
def admin_training_stats():
    denied = _check_admin_access()
    if denied is not None:
        return denied
    return jsonify(get_training_stats(LEARNED_QA_FILE))


@app.route("/admin/train-history", methods=["POST"])
def admin_train_history():
    """Extract clean medical Q&As from all users' history and update learned memory + JSONL export."""
    denied = _check_admin_access()
    if denied is not None:
        return denied
    payload = request.get_json(silent=True) or {}
    upsert_pinecone = bool(payload.get("upsert_pinecone", False))
    try:
        stats = train_from_history_file(HISTORY_FILE, LEARNED_QA_FILE, upsert_pinecone=upsert_pinecone)
        # Clear cached answers (Redis or memory) so newly learned entries take effect right away
        cache.delete_prefix("answer:")
        return jsonify(stats)
    except Exception:
        logger.exception("Failed to train from chat history")
        return jsonify({"error": "Training from history failed. Check server logs."}), 500


@app.route("/languages", methods=["GET"])
def get_languages():
    return jsonify(
        [{"code": code, "name": name} for code, name in SUPPORTED_LANGUAGES.items()]
    )


@app.route("/history", methods=["GET"])
def get_history():
    user = get_current_user()
    user_id = user["id"] if user else None
    with history_lock:
        data = load_all_history()
    session_id = request.args.get("session_id")
    if session_id:
        found = data.get(session_id)
        if found and session_belongs_to_user(found, user_id):
            return jsonify(found)
        return jsonify(
            {"id": session_id, "title": "New chat", "messages": [], "updated_at": 0}
        )
    scoped = {
        sid: s for sid, s in data.items() if session_belongs_to_user(s, user_id)
    }
    return jsonify(sort_sessions(scoped))


@app.route("/history/<session_id>", methods=["PATCH"])
def rename_history(session_id: str):
    payload = request.get_json(silent=True) or {}
    new_title = str(payload.get("title", "")).strip()
    if not new_title:
        return jsonify({"error": "Title cannot be empty."}), 400
    user = get_current_user()
    user_id = user["id"] if user else None
    with history_lock:
        data = load_all_history()
        existing = data.get(session_id)
        if not existing or not session_belongs_to_user(existing, user_id):
            return jsonify({"error": "Session not found."}), 404
        existing["title"] = new_title[:80]
        existing["updated_at"] = int(time.time() * 1000)
        save_all_history(data)
        return jsonify(existing)


@app.route("/history/<session_id>", methods=["DELETE"])
def delete_history(session_id: str):
    user = get_current_user()
    user_id = user["id"] if user else None
    with history_lock:
        data = load_all_history()
        existing = data.get(session_id)
        if existing and session_belongs_to_user(existing, user_id):
            del data[session_id]
            save_all_history(data)
    return jsonify({"deleted": session_id})


@app.route("/history", methods=["DELETE"])
def clear_all_history():
    user = get_current_user()
    user_id = user["id"] if user else None
    with history_lock:
        data = load_all_history()
        remaining = {
            sid: s for sid, s in data.items() if not session_belongs_to_user(s, user_id)
        }
        save_all_history(remaining)
    return jsonify({"cleared": True})


@app.route("/get", methods=["GET", "POST"])
def chat():
    client_ip = request.remote_addr or "unknown"
    if not cache.allow_request(f"chat:{client_ip}", limit=60, window_seconds=60):
        return "Too many requests. Please wait a moment and try again.", 429

    msg = request.form.get("msg")
    session_id = request.form.get("session_id")
    regenerate = request.form.get("regenerate") == "true"
    preferred_lang = request.form.get("language") or "en"
    mode = request.form.get("mode") or "auto"

    if not msg:
        json_data = request.get_json(silent=True) or {}
        msg = json_data.get("msg") or request.args.get("msg", "")
        session_id = session_id or json_data.get("session_id") or request.args.get("session_id")
        preferred_lang = json_data.get("language") or request.args.get("language") or preferred_lang
        mode = json_data.get("mode") or request.args.get("mode") or mode
        if "regenerate" in json_data:
            regenerate = bool(json_data.get("regenerate"))

    msg = str(msg or "").strip()
    if not msg:
        return "Please enter a question.", 400

    session_id = str(session_id or "default").strip()[:100]
    preferred_lang = str(preferred_lang or "en").strip()
    mode = str(mode or "auto").strip().lower()
    if mode not in ("auto", "local", "private", "cloud", "gemini"):
        mode = "auto"
    user = get_current_user()
    user_id = user["id"] if user else None

    with history_lock:
        all_history = load_all_history()
        existing = all_history.get(session_id)
        if existing and not session_belongs_to_user(existing, user_id):
            return "You do not have access to this chat session.", 403
        if not existing:
            existing = {
                "id": session_id,
                "owner_id": user_id,
                "title": make_title(msg),
                "messages": [],
                "updated_at": int(time.time() * 1000),
            }
        prior_turns = list(existing.get("messages", []))
        if regenerate and len(prior_turns) >= 2 and prior_turns[-1].get("role") == "assistant":
            prior_turns = prior_turns[:-2]
        chat_history = to_langchain_messages(prior_turns)

    try:
        answer, meta = run_rag_with_meta(
            msg,
            chat_history,
            preferred_lang=preferred_lang,
            mode=mode,
        )
    except Exception:
        logger.exception("Error while generating medical response")
        return "Sorry, the assistant encountered a backend error. Please check your API keys and server logs.", 500

    now_ms = int(time.time() * 1000)
    with history_lock:
        all_history = load_all_history()
        chat_session = all_history.get(session_id)
        if chat_session and not session_belongs_to_user(chat_session, user_id):
            return "You do not have access to this chat session.", 403
        if not chat_session:
            chat_session = {
                "id": session_id,
                "owner_id": user_id,
                "title": make_title(msg),
                "messages": [],
                "updated_at": now_ms,
            }
        if regenerate and len(chat_session["messages"]) >= 2 and chat_session["messages"][-1].get("role") == "assistant":
            chat_session["messages"] = chat_session["messages"][:-2]
        if not chat_session.get("messages"):
            chat_session["title"] = make_title(msg)
        chat_session["messages"].append({"role": "user", "content": msg})
        chat_session["messages"].append({"role": "assistant", "content": answer})
        chat_session["updated_at"] = now_ms
        all_history[session_id] = chat_session
        save_all_history(all_history)

    resp = Response(answer, mimetype="text/plain; charset=utf-8")
    resp.headers["X-LLM-Provider"] = str(meta.get("provider", "unknown"))
    resp.headers["X-LLM-Fallback"] = "true" if meta.get("fallback_used") else "false"
    return resp


@app.route("/<path:filename>")
def static_root_files(filename: str):
    dist_root = FRONTEND_DIST.resolve()
    target = (dist_root / filename).resolve()
    if target.is_file() and target.is_relative_to(dist_root):
        return send_from_directory(str(dist_root), filename)
    return render_template("index.html")


if __name__ == "__main__":
    default_port = "7860" if os.environ.get("SPACE_ID") else "8080"
    port = int(os.environ.get("PORT", default_port))
    start_rag_warmup()
    print(f"Medic-ChatBot running at http://localhost:{port} (warming up AI models in background)", flush=True)
    serve(app, host="0.0.0.0", port=port)
