"""Clean medical text filtering, free public web lookup, and ChatGPT-style formatting."""

from functools import lru_cache
import html
import json
import logging
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from src.cache import WEB_CACHE_TTL, cache

logger = logging.getLogger("medic_chatbot.medical")

USER_AGENT = "Medic-ChatBot/1.0 (https://github.com/kailash71869-code/Medic-ChatBot)"
WEB_TIMEOUT_SECONDS = 2.0

# Section headers in Gale Encyclopedia that lead to bibliography/address pages
JUNK_SECTION_REGEX = re.compile(
    r"\b(ORGANIZATIONS|RESOURCES|FURTHER READING|BOOKS|PERIODICALS|OTHER|KEY TERMS|BIBLIOGRAPHY|SOURCES|REFERENCES|SEE ALSO)\b.*",
    re.IGNORECASE | re.DOTALL,
)

# Detect noisy directory / address / citation chunks
ADDRESS_OR_DIRECTORY_REGEX = re.compile(
    r"("
    r"\b\d{1,5}\s+[A-Za-z][A-Za-z\s.\-]{1,35}\s+(Road|Rd|Street|St|Avenue|Ave|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Parkway|Pkwy)\b"
    r"|\bP\.?\s*O\.?\s*Box\s+\d+\b"
    r"|\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b"
    r"|\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}"
    r"|\b1-800-\d{3}-\d{4}\b"
    r"|\bISBN\b"
    r"|\bhttp[s]?://|\bwww\."
    r"|\b(?:New York,\s*NY|Boston,\s*MA|Philadelphia,\s*PA|Baltimore,\s*MD|Washington,\s*DC|Chicago,\s*IL|London):"
    r"|\b(?:Press|Publishers|Publishing),\s*(?:19|20)\d{2}\b"
    r")",
    re.IGNORECASE,
)

# Curated, ChatGPT-style structured relief guides for common everyday medical queries
# (used to provide crisp overview + safe OTC options + home care + red flags alongside RAG/web info).
COMMON_CARE_GUIDES: list[dict] = [
    {
        "keys": ("headache", "headaches", "head pain", "migraine"),
        "title": "Headache",
        "overview": "Headaches are commonly triggered by stress, tension, dehydration, lack of sleep, sinus congestion, eye strain, or skipped meals. Migraines may also cause throbbing pain, nausea, or sensitivity to light and sound.",
        "options": [
            "**Paracetamol (Acetaminophen):** A gentle first-line choice for mild-to-moderate headache pain.",
            "**Ibuprofen or Naproxen (NSAIDs):** Often effective for tension, inflammatory, or sinus headaches (take with food; avoid with stomach ulcers or kidney disease).",
            "**Aspirin:** Suitable for adults only — do not give aspirin to children or teenagers.",
        ],
        "home_care": [
            "Drink a full glass of water and rest in a quiet, dimly lit room.",
            "Place a cool cloth on your forehead or a warm compress on the back of your neck.",
            "Take a break from bright screens and gently stretch your neck and shoulders.",
        ],
        "red_flags": "Seek urgent care for a sudden, severe headache, or one with fever, stiff neck, confusion, vision loss, weakness, or following a head injury.",
    },
    {
        "keys": ("fever", "temperature", "chills"),
        "title": "Fever",
        "overview": "A fever is your body's natural response to fighting an infection (most often viral, such as a cold or flu, or bacterial). Most mild fevers improve with rest and fluids over a few days.",
        "options": [
            "**Paracetamol (Acetaminophen):** Helps lower fever and relieve body aches.",
            "**Ibuprofen (NSAID):** Reduces both fever and inflammation (adults and children over 6 months; take with food).",
            "**Note for children:** Never give aspirin to children or teenagers with a fever due to Reye's syndrome risk.",
        ],
        "home_care": [
            "Stay well hydrated with water, clear soup, or an oral rehydration solution (ORS).",
            "Rest, wear light breathable clothing, and keep the room comfortably cool.",
            "Use a lukewarm (not ice-cold) damp cloth on your forehead if uncomfortable.",
        ],
        "red_flags": "See a doctor if fever exceeds **103°F (39.4°C)**, lasts more than 3 days, or comes with trouble breathing, rash, stiff neck, severe headache, or confusion.",
    },
    {
        "keys": ("cold", "runny nose", "stuffy nose", "sneezing", "nasal congestion", "sinus"),
        "title": "Common Cold & Congestion",
        "overview": "The common cold is a mild viral infection of the nose and throat. Antibiotics do not treat colds — care focuses on easing symptoms while your immune system clears the virus (typically 7–10 days).",
        "options": [
            "**Paracetamol or Ibuprofen:** Relieves fever, body aches, and sore throat discomfort.",
            "**Saline nasal spray or rinse:** Safely clears congestion with no medication side effects.",
            "**Antihistamines (e.g., Cetirizine, Loratadine) or short-term decongestants (e.g., Oxymetazoline spray for max 3 days):** Can help with runny or blocked nose (check with a pharmacist if you have high blood pressure).",
        ],
        "home_care": [
            "Drink warm fluids like ginger tea, broth, or warm water with honey and lemon.",
            "Inhale warm steam or run a cool-mist humidifier at night.",
            "Prioritize sleep and wash hands regularly to avoid spreading it.",
        ],
        "red_flags": "Consult a doctor if symptoms worsen after 7–10 days, you develop shortness of breath, high persistent fever, severe ear pain, or chest pain.",
    },
    {
        "keys": ("cough", "coughing", "phlegm", "mucus"),
        "title": "Cough",
        "overview": "A cough helps clear mucus or irritants from your airways and is most often caused by a cold, flu, allergies, acid reflux, or post-nasal drip.",
        "options": [
            "**Dry cough:** **Dextromethorphan** cough suppressants or soothing throat lozenges can calm irritation.",
            "**Wet / productive cough:** **Guaifenesin** (expectorant) helps loosen mucus so it's easier to clear.",
            "**Honey:** A spoonful of warm honey (for adults and children over 1 year old) is often as soothing as cough syrup.",
        ],
        "home_care": [
            "Drink plenty of warm fluids to thin mucus and soothe the throat.",
            "Use steam inhalation or a humidifier while sleeping.",
            "Elevate your head with an extra pillow at night and avoid smoke or dust.",
        ],
        "red_flags": "See a doctor if the cough lasts more than 3 weeks, or if you have shortness of breath, chest pain, wheezing, high fever, or cough up blood.",
    },
    {
        "keys": ("sore throat", "throat pain", "tonsil", "tonsillitis"),
        "title": "Sore Throat",
        "overview": "Most sore throats are caused by viral infections (like a cold or flu), though bacterial infections such as strep throat or allergies can also trigger throat pain.",
        "options": [
            "**Paracetamol or Ibuprofen:** Effective for reducing throat pain and inflammation.",
            "**Throat lozenges or benzocaine/menthol sprays:** Offer temporary numbing relief.",
            "**Allergy-related:** Non-drowsy antihistamines like **Cetirizine** or **Loratadine** may help.",
        ],
        "home_care": [
            "Gargle with warm salt water (1/2 tsp salt in a glass of warm water) several times a day.",
            "Sip warm tea with honey, broths, or cool drinks to soothe irritation.",
            "Rest your voice and stay hydrated.",
        ],
        "red_flags": "See a doctor for severe pain when swallowing, white patches on the tonsils, high fever, swollen neck glands, or difficulty breathing.",
    },
    {
        "keys": ("acidity", "heartburn", "acid reflux", "gerd", "gas", "indigestion", "bloating"),
        "title": "Acidity & Indigestion",
        "overview": "Acidity or heartburn occurs when stomach acid irritates the esophagus, often after spicy, oily, or large meals, caffeine, or lying down too soon after eating.",
        "options": [
            "**Antacids (e.g., Calcium carbonate, Magnesium/Aluminum hydroxide):** Provide fast, short-term relief.",
            "**H2 blockers (e.g., Famotidine):** Reduce acid production for several hours.",
            "**PPIs (e.g., Omeprazole, Pantoprazole):** Used for frequent reflux — consult a doctor or pharmacist before prolonged use.",
        ],
        "home_care": [
            "Eat smaller meals and avoid spicy, fried, acidic, or very late-night foods.",
            "Stay upright for at least 2–3 hours after eating.",
            "Sip plain water and limit caffeine, soda, and alcohol.",
        ],
        "red_flags": "Seek medical care if you have chest pain spreading to your arm/jaw, trouble swallowing, persistent vomiting, unexplained weight loss, or black stools.",
    },
    {
        "keys": ("diarrhea", "diarrhoea", "loose motion", "loose motions", "stomach upset"),
        "title": "Diarrhea",
        "overview": "Diarrhea is usually caused by a mild viral or bacterial stomach infection, contaminated food, or food intolerance. The main goal of care is preventing dehydration.",
        "options": [
            "**Oral Rehydration Salts (ORS):** The most important treatment to replace lost fluids and electrolytes.",
            "**Loperamide:** Can slow loose stools in healthy adults (avoid if you have a high fever or bloody stools).",
            "**Zinc supplements / probiotics:** Often helpful for recovery (especially zinc for children under medical guidance).",
        ],
        "home_care": [
            "Sip ORS, clear broth, coconut water, or diluted juice frequently.",
            "Eat bland foods like bananas, plain rice, toast, yogurt, or boiled potatoes.",
            "Temporarily avoid dairy, greasy, spicy, and caffeinated foods.",
        ],
        "red_flags": "See a doctor if diarrhea lasts more than 2–3 days, or you notice blood in stool, high fever, severe abdominal pain, dizziness, or reduced urination.",
    },
    {
        "keys": ("allergy", "allergies", "allergic", "hives", "itchy eyes", "itching", "rash"),
        "title": "Allergies & Mild Skin Rash",
        "overview": "Allergies happen when your immune system reacts to harmless triggers like pollen, dust, pet dander, foods, or skin irritants, releasing histamine that causes sneezing, itching, or hives.",
        "options": [
            "**Non-drowsy antihistamines (Cetirizine, Loratadine, Fexofenadine):** Standard relief for sneezing, runny nose, hives, and itching.",
            "**Hydrocortisone 1% cream or Calamine lotion:** Soothes mild localized itchy rashes or insect bites.",
            "**Steroid nasal spray (e.g., Fluticasone):** Helpful for ongoing nasal allergies.",
        ],
        "home_care": [
            "Apply a cool compress to itchy or irritated skin and avoid scratching.",
            "Rinse eyes/nose with saline if exposed to pollen or dust.",
            "Avoid known triggers and use gentle, fragrance-free soap and moisturizer.",
        ],
        "red_flags": "Seek **emergency care immediately** for swelling of the lips/tongue/throat, trouble breathing, dizziness, or a rapidly spreading severe rash (signs of anaphylaxis).",
    },
    {
        "keys": ("acne", "pimple", "pimples", "blackhead", "whitehead"),
        "title": "Acne",
        "overview": "Acne is a common skin condition caused when hair follicles become clogged with excess oil (sebum), dead skin cells, and bacteria, leading to blackheads, whiteheads, or inflamed pimples.",
        "options": [
            "**Salicylic acid (0.5%–2%):** Helps unclog pores and gently exfoliate skin.",
            "**Benzoyl peroxide (2.5%–5%):** Kills acne-causing bacteria and calms inflammation (start low to limit dryness).",
            "**Adapalene gel (0.1% OTC retinoid):** Helps prevent clogged pores and improve skin turnover over 6–12 weeks.",
        ],
        "home_care": [
            "Wash gently twice daily with a mild, non-comedogenic cleanser.",
            "Use oil-free moisturizers and broad-spectrum sunscreen every morning.",
            "Avoid popping or squeezing pimples to prevent scarring and infection.",
        ],
        "red_flags": "See a dermatologist if acne is deep, painful, cystic, leaving scars, or not improving after 8–12 weeks of consistent OTC care.",
    },
    {
        "keys": ("dengue",),
        "title": "Dengue Fever",
        "overview": "Dengue is a mosquito-borne viral infection causing high fever, severe headache, pain behind the eyes, muscle/joint aches, fatigue, and sometimes a skin rash.",
        "options": [
            "**Paracetamol (Acetaminophen):** The recommended medicine to reduce fever and pain.",
            "**Strictly avoid Ibuprofen, Aspirin, and Naproxen:** NSAIDs can increase bleeding risk in dengue.",
            "**Oral Rehydration Salts (ORS):** Essential for maintaining hydration throughout recovery.",
        ],
        "home_care": [
            "Rest completely and drink plenty of water, ORS, coconut water, or light soups.",
            "Monitor temperature and fluid intake closely.",
            "Prevent mosquito bites using nets/repellents so the virus isn't spread further.",
        ],
        "red_flags": "Seek urgent hospital care for severe stomach pain, persistent vomiting, bleeding gums/nose, blood in vomit/stool, cold clammy skin, or extreme drowsiness.",
    },
    {
        "keys": ("diabetes", "blood sugar", "glucose", "insulin"),
        "title": "Diabetes",
        "overview": "Diabetes is a chronic condition where blood sugar (glucose) levels stay too high because the body does not produce enough insulin (Type 1) or does not use insulin effectively (Type 2). Common symptoms include frequent urination, excessive thirst, fatigue, blurred vision, and slow-healing cuts.",
        "options": [
            "**No OTC cure:** Diabetes requires doctor-guided diagnosis and management.",
            "**Type 1 diabetes** is treated with prescribed **insulin**.",
            "**Type 2 diabetes** is commonly managed with lifestyle changes and prescribed medicines such as **metformin**, SGLT2 inhibitors, or GLP-1 medications.",
        ],
        "home_care": [
            "Focus on balanced meals rich in vegetables, fiber, and lean protein while limiting refined sugars.",
            "Aim for regular physical activity (e.g., brisk walking) and track blood sugar as advised.",
            "Check your feet daily and schedule regular eye and kidney checkups.",
        ],
        "red_flags": "Seek urgent care for very high blood sugar with nausea, vomiting, fruity-smelling breath, rapid breathing, confusion, or severe low blood sugar (shakiness, sweating, fainting).",
    },
    {
        "keys": ("hypertension", "high blood pressure", "blood pressure"),
        "title": "Hypertension (High Blood Pressure)",
        "overview": "Hypertension is persistently elevated blood pressure against artery walls (generally 130/80 mmHg or higher). It often has no obvious symptoms, so regular blood pressure checks are essential.",
        "options": [
            "**Prescription medications:** Doctors commonly prescribe classes like **ACE inhibitors (e.g., lisinopril)**, **ARBs (e.g., losartan)**, **calcium channel blockers (e.g., amlodipine)**, or **diuretics**.",
            "**Avoid self-medicating:** Always check with a doctor/pharmacist before taking OTC decongestants or frequent NSAIDs, which can raise blood pressure.",
        ],
        "home_care": [
            "Limit sodium intake and emphasize fruits, vegetables, whole grains, and low-fat dairy (DASH-style diet).",
            "Exercise regularly, maintain a healthy weight, manage stress, and avoid smoking/excess alcohol.",
            "Monitor blood pressure at home with a validated upper-arm cuff and keep a log.",
        ],
        "red_flags": "Seek emergency care if blood pressure is **180/120 mmHg or higher**, especially with chest pain, shortness of breath, severe headache, vision changes, or numbness.",
    },
    {
        "keys": ("burn", "burns", "sunburn", "minor burn"),
        "title": "Minor Burn Care",
        "overview": "Minor (first-degree or small second-degree) burns cause redness, mild swelling, and pain on the outer skin layer and usually heal within 1–2 weeks with gentle care.",
        "options": [
            "**Paracetamol or Ibuprofen:** Helps ease pain and swelling.",
            "**Aloe vera gel or petroleum jelly:** Keeps mild unbroken burns or sunburns soothed and moisturized.",
            "**Avoid:** Do not apply ice, butter, toothpaste, or oil to a fresh burn.",
        ],
        "home_care": [
            "Cool the burn under cool (not cold) running tap water for 10–20 minutes right away.",
            "Gently remove tight rings or jewelry near the area before swelling starts.",
            "Cover loosely with a clean, non-stick sterile bandage; do not pop blisters.",
        ],
        "red_flags": "Seek urgent care for burns larger than 3 inches, burns on the face/hands/feet/genitals/joints, deep white or charred skin, electrical/chemical burns, or signs of infection.",
    },
    {
        "keys": ("toothache", "tooth pain", "dental pain", "gum pain"),
        "title": "Toothache",
        "overview": "Toothaches commonly result from cavities, cracked teeth, gum infection, trapped food, or sensitivity. Pain relief is temporary until a dentist treats the underlying cause.",
        "options": [
            "**Ibuprofen or Paracetamol:** Most effective OTC options for temporary dental pain.",
            "**Topical benzocaine gel:** Can briefly numb sore gums/tooth areas (use sparingly per label).",
        ],
        "home_care": [
            "Rinse gently with warm salt water and floss carefully to remove any trapped food.",
            "Apply a cold compress on the outside of your cheek for 15–20 minutes.",
            "Avoid very hot, cold, sweet, or hard foods on that side.",
        ],
        "red_flags": "See a dentist promptly, or seek urgent care for facial/jaw swelling, fever, pus, or trouble swallowing or opening your mouth.",
    },
]


def clean_pdf_chunk(text: str) -> str:
    """Clean Gale Encyclopedia artifacts, fix line-wrap hyphens, and strip directory/citation junk."""
    if not text:
        return ""
    text = re.sub(r"GALE ENCYCLOPEDIA OF MEDICINE\s*\d*", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"GEM\s*-\s*\d+\s*to\s*\d+.*?Page\s*\d+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\(Photograph by[^)]*\)", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\(Illustration by[^)]*\)", " ", text, flags=re.IGNORECASE)
    # Remove hyphenation split across PDF lines like "Man- tua" -> "Mantua"
    text = re.sub(r"([A-Za-z])-\s+([a-z])", r"\1\2", text)
    # Cut off bibliography / organizations / further reading sections
    text = JUNK_SECTION_REGEX.sub("", text)
    # Remove bullet glyphs that break prose flow
    text = text.replace("•", " ")
    return " ".join(text.split()).strip()


def is_junk_chunk(text: str) -> bool:
    """Return True if a PDF chunk looks like addresses, phone numbers, citations, or broken fragments."""
    if not text or len(text.split()) < 10:
        return True
    if ADDRESS_OR_DIRECTORY_REGEX.search(text):
        return True
    # Too many digits/parentheses suggests bibliography/phone list/table
    digit_ratio = sum(c.isdigit() for c in text) / max(len(text), 1)
    if digit_ratio > 0.12:
        return True
    return False


def filter_clean_sentences(text: str, max_sentences: int = 4) -> str:
    """Extract only clean, complete prose sentences (no addresses, citations, or mid-sentence fragments)."""
    cleaned = clean_pdf_chunk(text)
    if not cleaned:
        return ""
    raw_sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    good: list[str] = []
    for s in raw_sentences:
        s = s.strip(" .•-:")
        if len(s.split()) < 6:
            continue
        if not s[0].isupper():
            continue
        if ADDRESS_OR_DIRECTORY_REGEX.search(s):
            continue
        if s.lower().startswith(("see ", "figure ", "table ", "photo ", "copyright ")):
            continue
        # Skip dangling/incomplete sentences ending in a preposition or article
        if re.search(r"\b(on|in|at|of|to|for|with|from|by|and|or|the|a|an)$", s.rstrip(".!?").lower()):
            continue
        good.append(s if s.endswith((".", "!", "?")) else s + ".")
        if len(good) >= max_sentences:
            break
    return " ".join(good)


def find_care_guide(msg: str) -> dict | None:
    lower = msg.lower()
    # Prefer longest matching key so "sore throat" beats "throat"
    best_guide = None
    best_len = 0
    for guide in COMMON_CARE_GUIDES:
        for key in guide["keys"]:
            if re.search(rf"\b{re.escape(key)}\b", lower):
                if len(key) > best_len:
                    best_len = len(key)
                    best_guide = guide
    return best_guide


def format_care_guide(guide: dict, extra_summary: str = "", source_label: str = "") -> str:
    del source_label  # Keep web lookup silent behind the scenes
    parts: list[str] = [f"### {guide['title']}"]
    overview = guide["overview"]
    if extra_summary and len(extra_summary.split()) >= 14:
        clean_extra = filter_clean_sentences(extra_summary, max_sentences=2)
        if clean_extra and clean_extra.lower()[:40] not in overview.lower():
            overview = f"{overview}\n\n{clean_extra}"
    parts.append(overview)

    if guide.get("options"):
        parts.append("**Common relief & medicine options**\n" + "\n".join(f"- {item}" for item in guide["options"]))

    if guide.get("home_care"):
        parts.append("**Helpful home care**\n" + "\n".join(f"- {item}" for item in guide["home_care"]))

    if guide.get("red_flags"):
        parts.append(f"**When to see a doctor**\n{guide['red_flags']}")

    parts.append(
        "> **Note:** Always follow the package label and consult a qualified doctor or pharmacist before taking any medication, especially if you are pregnant, have existing health conditions, or take other medicines."
    )
    return "\n\n".join(parts)


def _fetch_json(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=WEB_TIMEOUT_SECONDS) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None
    return None


def _fetch_text(url: str) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=WEB_TIMEOUT_SECONDS) as resp:
            if resp.status == 200:
                return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    return None


def _extract_topic_query(msg: str) -> str:
    """Distill a user question like 'what is the medicine for dengue?' into 'dengue'."""
    cleaned = re.sub(
        r"\b(what|is|are|the|a|an|for|of|to|in|my|me|i|have|got|with|how|can|should|good|best|"
        r"medicine|medicines|tablet|tablets|drug|drugs|pill|pills|treat|treatment|cure|remedy|"
        r"tell|about|please|explain|causes?|symptoms?|give|recommend|suggest|search|google)\b",
        " ",
        msg.lower(),
    )
    cleaned = re.sub(r"[^a-z0-9\s\-]", " ", cleaned)
    topic = " ".join(cleaned.split()).strip()
    return topic if topic else msg.strip()


def _search_medlineplus(topic: str) -> tuple[str, str] | None:
    """Query U.S. National Library of Medicine MedlinePlus (free, no API key)."""
    encoded = urllib.parse.quote(topic)
    url = f"https://wsearch.nlm.nih.gov/ws/query?db=healthTopics&term={encoded}&retmax=2"
    xml_text = _fetch_text(url)
    if not xml_text:
        return None
    try:
        root = ET.fromstring(xml_text)
        for doc in root.findall(".//document"):
            title = ""
            summary = ""
            doc_url = doc.attrib.get("url", "")
            for content in doc.findall("content"):
                name = content.attrib.get("name", "")
                raw = "".join(content.itertext())
                if name == "title" and not title:
                    title = re.sub(r"<[^>]+>", "", html.unescape(raw)).strip()
                elif name == "FullSummary" and not summary:
                    stripped = re.sub(r"<[^>]+>", " ", html.unescape(raw))
                    summary = filter_clean_sentences(" ".join(stripped.split()), max_sentences=5)
            if summary:
                source = f"[MedlinePlus — {title or topic.title()}]({doc_url})" if doc_url else "MedlinePlus (NIH)"
                return summary, source
    except ET.ParseError:
        return None
    return None


def _search_wikipedia(topic: str) -> tuple[str, str] | None:
    """Query Wikipedia REST summary API as a secondary free medical summary source."""
    search_url = (
        "https://en.wikipedia.org/w/api.php?action=opensearch&format=json&limit=1&search="
        + urllib.parse.quote(topic)
    )
    data = _fetch_json(search_url)
    title = topic
    if isinstance(data, list) and len(data) >= 2 and data[1]:
        title = str(data[1][0])

    summary_url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(
        title.replace(" ", "_")
    )
    info = _fetch_json(summary_url)
    if not info:
        return None
    extract = str(info.get("extract", "")).strip()
    page_url = str(info.get("content_urls", {}).get("desktop", {}).get("page", "")).strip()
    if info.get("type") == "disambiguation" or not extract:
        return None
    cleaned = filter_clean_sentences(extract, max_sentences=4)
    if not cleaned:
        return None
    source = f"[Wikipedia — {info.get('title', title)}]({page_url})" if page_url else "Wikipedia"
    return cleaned, source


def _search_google_cse(query: str) -> tuple[str, str] | None:
    """Query official Google Programmable Search JSON API when GOOGLE_CSE_API_KEY + GOOGLE_CSE_ID are set."""
    api_key = (os.environ.get("GOOGLE_CSE_API_KEY") or "").strip().strip('"').strip("'")
    cse_id = (os.environ.get("GOOGLE_CSE_ID") or "").strip().strip('"').strip("'")
    if not api_key or not cse_id:
        return None
    params = urllib.parse.urlencode(
        {"key": api_key, "cx": cse_id, "q": f"{query} medical", "num": 3}
    )
    data = _fetch_json(f"https://www.googleapis.com/customsearch/v1?{params}")
    if not isinstance(data, dict):
        return None
    items = data.get("items") or []
    snippets: list[str] = []
    source_link = ""
    for item in items[:3]:
        snippet = str(item.get("snippet", "")).replace("...", " ").strip()
        cleaned = filter_clean_sentences(snippet, max_sentences=2) or snippet
        if cleaned and not is_junk_chunk(cleaned):
            snippets.append(cleaned)
        if not source_link and item.get("link"):
            title = str(item.get("title", "Google Search")).strip()[:60]
            source_link = f"[{title}]({item['link']})"
    if not snippets:
        return None
    return " ".join(snippets[:2]), source_link or "Google Search"


def _search_duckduckgo_instant(query: str) -> tuple[str, str] | None:
    """Query DuckDuckGo Instant Answer JSON API (free, no API key)."""
    params = urllib.parse.urlencode(
        {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
    )
    data = _fetch_json(f"https://api.duckduckgo.com/?{params}")
    if not isinstance(data, dict):
        return None
    abstract = str(data.get("AbstractText", "")).strip()
    if not abstract:
        return None
    cleaned = filter_clean_sentences(abstract, max_sentences=4)
    if not cleaned:
        return None
    src_name = str(data.get("AbstractSource", "Web Reference")).strip()
    src_url = str(data.get("AbstractURL", "")).strip()
    source = f"[{src_name}]({src_url})" if src_url else src_name
    return cleaned, source


@lru_cache(maxsize=128)
def _cached_web_lookup(topic: str, has_google_cse: bool) -> tuple[str, str] | None:
    # 1. Official Google Search API (when configured via GOOGLE_CSE_API_KEY + GOOGLE_CSE_ID)
    if has_google_cse:
        google_res = _search_google_cse(topic)
        if google_res:
            return google_res
    # 2. U.S. National Library of Medicine MedlinePlus (free, authoritative medical info)
    medline = _search_medlineplus(topic)
    if medline:
        return medline
    # 3. DuckDuckGo Instant Answer JSON API (free, no key)
    ddg = _search_duckduckgo_instant(topic)
    if ddg:
        return ddg
    # 4. Wikipedia REST summary API (free, no key)
    return _search_wikipedia(topic)


def search_medical_web(msg: str) -> tuple[str, str] | None:
    """Search authoritative medical web sources with Redis/in-memory caching."""
    topic = _extract_topic_query(msg).lower().strip()
    if not topic:
        return None
    has_google = bool(
        (os.environ.get("GOOGLE_CSE_API_KEY") or "").strip()
        and (os.environ.get("GOOGLE_CSE_ID") or "").strip()
    )
    cache_key = f"web:{int(has_google)}:{topic}"
    cached = cache.get_json(cache_key)
    if isinstance(cached, list) and len(cached) == 2:
        return str(cached[0]), str(cached[1])
    result = _cached_web_lookup(topic, has_google)
    if result:
        cache.set_json(cache_key, [result[0], result[1]], WEB_CACHE_TTL)
    return result


# ============ MULTI-LANGUAGE SUPPORT (DEFAULT: ENGLISH) ============

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "bn": "Bengali",
    "mr": "Marathi",
    "ur": "Urdu",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "ar": "Arabic",
    "zh-CN": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
}

LANGUAGE_NAME_TO_CODE: dict[str, str] = {
    "english": "en",
    "tamil": "ta",
    "tanglish": "ta",
    "hindi": "hi",
    "hinglish": "hi",
    "telugu": "te",
    "malayalam": "ml",
    "kannada": "kn",
    "bengali": "bn",
    "bangla": "bn",
    "marathi": "mr",
    "urdu": "ur",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "portuguese": "pt",
    "arabic": "ar",
    "chinese": "zh-CN",
    "mandarin": "zh-CN",
    "japanese": "ja",
    "korean": "ko",
    "russian": "ru",
}

EXPLICIT_LANG_REGEX = re.compile(
    r"\b(?:in|to|into|translate\s+to|explain\s+in|answer\s+in|reply\s+in|say\s+in)\s+"
    r"(english|tamil|tanglish|hindi|hinglish|telugu|malayalam|kannada|bengali|bangla|"
    r"marathi|urdu|spanish|french|german|portuguese|arabic|chinese|mandarin|japanese|korean|russian)\b",
    re.IGNORECASE,
)


def detect_requested_language(msg: str, preferred_lang: str = "en") -> str:
    """Detect language from explicit prompt instruction, script range, or user selection (default 'en')."""
    explicit = EXPLICIT_LANG_REGEX.search(msg)
    if explicit:
        code = LANGUAGE_NAME_TO_CODE.get(explicit.group(1).lower())
        if code:
            return code

    # Script detection for non-Latin scripts typed directly by the user
    if any("\u0B80" <= ch <= "\u0BFF" for ch in msg):
        return "ta"
    if any("\u0900" <= ch <= "\u097F" for ch in msg):
        return "hi"
    if any("\u0C00" <= ch <= "\u0C7F" for ch in msg):
        return "te"
    if any("\u0D00" <= ch <= "\u0D7F" for ch in msg):
        return "ml"
    if any("\u0C80" <= ch <= "\u0CFF" for ch in msg):
        return "kn"
    if any("\u0980" <= ch <= "\u09FF" for ch in msg):
        return "bn"
    if any("\u0600" <= ch <= "\u06FF" for ch in msg):
        return "ar"
    if any("\u4E00" <= ch <= "\u9FFF" for ch in msg):
        return "zh-CN"
    if any("\u3040" <= ch <= "\u30FF" for ch in msg):
        return "ja"
    if any("\uAC00" <= ch <= "\uD7AF" for ch in msg):
        return "ko"
    if any("\u0400" <= ch <= "\u04FF" for ch in msg):
        return "ru"

    norm = (preferred_lang or "en").strip()
    return norm if norm in SUPPORTED_LANGUAGES else "en"


def strip_language_instruction(msg: str) -> str:
    """Remove trailing 'in Tamil' / 'explain in Hindi' directive before medical topic search."""
    cleaned = EXPLICIT_LANG_REGEX.sub(" ", msg)
    return " ".join(cleaned.split()).strip() or msg


@lru_cache(maxsize=256)
def _translate_chunk(text: str, target_lang: str) -> str:
    if not text.strip() or target_lang == "en":
        return text
    url = (
        "https://translate.googleapis.com/translate_a/single?client=gtx"
        f"&sl=en&tl={urllib.parse.quote(target_lang)}&dt=t&q={urllib.parse.quote(text)}"
    )
    data = _fetch_json(url)
    if not isinstance(data, list) or not data or not isinstance(data[0], list):
        return text
    parts = [str(seg[0]) for seg in data[0] if isinstance(seg, list) and seg and seg[0]]
    return "".join(parts).strip() or text


def translate_markdown(text: str, target_lang: str) -> str:
    """Translate markdown text to target_lang while preserving headings, bullets, and structure."""
    if not text or not target_lang or target_lang == "en":
        return text
    # Avoid breaking markdown link URLs or formatting syntax by translating line by line
    lines = text.split("\n")
    out: list[str] = []
    for line in lines:
        if not line.strip():
            out.append("")
            continue
        m = re.match(r"^(\s*(?:#{1,3}\s+|[-*•]\s+|>\s+|\d+[.)]\s+)?)(.*)$", line)
        prefix, body = (m.group(1), m.group(2)) if m else ("", line)
        if not body.strip() or "http://" in body or "https://" in body:
            out.append(line)
            continue
        # Preserve bold ** markers cleanly
        bold_plain = body.replace("**", "")
        translated = _translate_chunk(bold_plain, target_lang)
        if body.startswith("**") and ":" in body:
            translated = translated.replace(":", ":**", 1)
            translated = "**" + translated
        elif body.startswith("**") and body.endswith("**"):
            translated = f"**{translated}**"
        out.append(f"{prefix}{translated}")
    return "\n".join(out)
