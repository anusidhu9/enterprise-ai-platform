"""Deterministic, dependency-light NLP utilities.

These functions serve two purposes:

1. They power the offline ``MockProvider`` so every feature works without an
   API key (extractive summarisation, keyword/entity extraction, sentiment,
   question answering by sentence ranking).
2. They give the services *deterministic* signals that are more reliable than
   an LLM for pattern-shaped data (emails, money, dates, phone numbers). The
   extraction service merges these with LLM output ("hybrid extraction").
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

STOP_WORDS = set(ENGLISH_STOP_WORDS) | {
    "also", "would", "could", "may", "might", "shall", "will", "one", "two", "new",
    "per", "via", "etc", "use", "used", "using", "make", "made", "get", "including",
}

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}|\n(?=\s*[-*•\d]+[.)]?\s)")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]+")

MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)

PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "url": re.compile(r"\bhttps?://[^\s<>\"')]+|\bwww\.[^\s<>\"')]+"),
    "phone": re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\d{3,4}[\s.-]\d{3,4}(?:[\s.-]\d{2,4})?(?!\w)"),
    "money": re.compile(
        r"(?:[$€£¥]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|thousand|[MBK])\b)?)"
        r"|(?:\b\d[\d,]*(?:\.\d+)?\s?(?:USD|EUR|GBP|INR|dollars|euros|pounds)\b)",
        re.IGNORECASE,
    ),
    "percentage": re.compile(r"\b\d+(?:\.\d+)?\s?%|\b\d+(?:\.\d+)?\s?percent\b", re.IGNORECASE),
    "date": re.compile(
        rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}"
        rf"|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}"
        rf"|(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"
        rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTHS})\.?,?\s+\d{{4}}"
        rf"|(?:{MONTHS})\.?\s+\d{{4}}"
        rf"|Q[1-4]\s+\d{{4}})\b"
    ),
}

ORG_SUFFIX = re.compile(
    r"\b((?:[A-Z][\w&.-]*\s){0,4}[A-Z][\w&.-]*\s(?:Inc|Corp|Corporation|LLC|Ltd|Limited|Group|"
    r"Company|Co|Bank|Technologies|Systems|Solutions|Partners|Holdings|Industries|University|"
    r"Institute|Agency|Labs|Foundation|Associates)\b\.?)"
)
PERSON_TITLE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sir|Madam)\.?\s+((?:[A-Z][a-z]+\s?){1,3})")
PERSON_ROLE = re.compile(
    r"\b([A-Z][a-z]+\s[A-Z][a-z]+)(?:,\s?|\s\()(?:the\s)?(?:CEO|CFO|CTO|COO|VP|Director|Manager|"
    r"Head|Lead|President|Chair|Engineer|Analyst|Officer|Founder|Partner)"
)
PERSON_VERB = re.compile(
    r"\b([A-Z][a-z]+\s[A-Z][a-z]+)\s(?:said|says|stated|noted|announced|reported|confirmed|"
    r"approved|presented|will|agreed|asked|led|owns|joined)\b"
)
LOCATIONS = {
    "New York", "London", "Paris", "Berlin", "Tokyo", "Singapore", "Sydney", "Toronto",
    "San Francisco", "Seattle", "Chicago", "Boston", "Austin", "Mumbai", "Delhi", "Bangalore",
    "Dubai", "Hong Kong", "Amsterdam", "Dublin", "Zurich", "Madrid", "Los Angeles", "Vancouver",
    "United States", "USA", "United Kingdom", "UK", "Canada", "Germany", "France", "India",
    "Japan", "China", "Australia", "Brazil", "Mexico", "Spain", "Italy", "Netherlands",
    "Europe", "Asia", "North America", "EMEA", "APAC", "LATAM",
}

POSITIVE = {
    "good", "great", "excellent", "positive", "growth", "increase", "improved", "improve",
    "strong", "success", "successful", "profit", "gain", "happy", "pleased", "satisfied",
    "efficient", "exceeded", "record", "win", "benefit", "opportunity", "approve", "approved",
    "delighted", "love", "fast", "reliable", "innovative", "outstanding", "ahead", "best",
}
NEGATIVE = {
    "bad", "poor", "negative", "decline", "decrease", "loss", "risk", "issue", "problem",
    "fail", "failed", "failure", "delay", "delayed", "late", "concern", "complaint", "angry",
    "disappointed", "slow", "broken", "error", "outage", "urgent", "critical", "behind",
    "worse", "worst", "unhappy", "churn", "missed", "shortfall", "breach", "unacceptable",
}
ACTION_CUES = re.compile(
    r"\b(will|must|need to|needs to|should|action item|todo|to-do|follow up|follow-up|"
    r"please|assign(?:ed)? to|responsible for|deadline|due by|by (?:monday|tuesday|wednesday|"
    r"thursday|friday|eod|end of)|next step)\b",
    re.IGNORECASE,
)
URGENT_CUES = re.compile(r"\b(urgent|asap|immediately|critical|outage|down|escalat\w*|blocker)\b", re.I)


# ---------------------------------------------------------------- basics ---

def split_sentences(text: str) -> list[str]:
    parts = [p.strip(" \t-*•") for p in _SENTENCE_RE.split(text or "")]
    return [re.sub(r"\s+", " ", p) for p in parts if len(p.split()) >= 3]


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOP_WORDS and len(w) > 2]


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) for providers without usage data."""
    return max(1, round(len(text or "") / 4))


def truncate_words(text: str, max_words: int) -> str:
    tokens = text.split()
    return text if len(tokens) <= max_words else " ".join(tokens[:max_words]).rstrip(",;:") + "..."


# ------------------------------------------------------------- keywords ---

def extract_keywords(text: str, top_k: int = 10) -> list[str]:
    """Top unigrams/bigrams by TF-IDF over the document's sentences."""
    sentences = split_sentences(text) or [text]
    if not content_words(text):
        return []
    try:
        vec = TfidfVectorizer(stop_words=list(STOP_WORDS), ngram_range=(1, 2), min_df=1,
                              token_pattern=r"(?u)\b[A-Za-z][A-Za-z\-]{2,}\b")
        matrix = vec.fit_transform(sentences)
    except ValueError:
        return []
    scores = np.asarray(matrix.sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    ranked = [terms[i] for i in scores.argsort()[::-1]]
    chosen: list[str] = []
    for term in ranked:
        # Skip a unigram that is already covered by a chosen bigram, and vice versa.
        if any(term in c or c in term for c in chosen):
            continue
        chosen.append(term)
        if len(chosen) >= top_k:
            break
    return chosen


# ------------------------------------------------------------ summaries ---

def rank_sentences(text: str) -> list[tuple[int, str, float]]:
    """Score sentences by TF-IDF centrality plus a lead-position bonus."""
    sentences = split_sentences(text)
    if len(sentences) <= 1:
        return [(i, s, 1.0) for i, s in enumerate(sentences)]
    try:
        vec = TfidfVectorizer(stop_words=list(STOP_WORDS))
        matrix = vec.fit_transform(sentences)
    except ValueError:
        return [(i, s, 1.0) for i, s in enumerate(sentences)]
    centroid = np.asarray(matrix.mean(axis=0)).ravel()
    sims = matrix @ centroid
    n = len(sentences)
    out = []
    for i, s in enumerate(sentences):
        position_bonus = 0.15 * (1 - i / n)
        length_penalty = 0.0 if 6 <= len(s.split()) <= 45 else 0.1
        out.append((i, s, float(sims[i]) + position_bonus - length_penalty))
    return out


def summarize(text: str, max_sentences: int = 3) -> str:
    ranked = rank_sentences(text)
    if not ranked:
        return truncate_words(text.strip(), 60)
    top = sorted(sorted(ranked, key=lambda r: r[2], reverse=True)[:max_sentences])
    return " ".join(s for _, s, _ in top)


def key_points(text: str, max_points: int = 5) -> list[str]:
    ranked = sorted(rank_sentences(text), key=lambda r: r[2], reverse=True)
    points: list[str] = []
    for _, sentence, _ in ranked:
        if all(_overlap(sentence, p) < 0.6 for p in points):
            points.append(truncate_words(sentence, 35))
        if len(points) >= max_points:
            break
    return points


def _overlap(a: str, b: str) -> float:
    wa, wb = set(content_words(a)), set(content_words(b))
    return len(wa & wb) / max(1, min(len(wa), len(wb)))


# ------------------------------------------------------------- entities ---

def _unique(items: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    for item in items:
        item = item.strip().rstrip(".,;:")
        if item and item.lower() not in seen:
            seen[item.lower()] = item
    return list(seen.values())


def find_patterns(text: str) -> dict[str, list[str]]:
    found = {name: _unique(p.findall(text or "")) for name, p in PATTERNS.items()}
    # A phone regex also matches dates like 2026-01-15: drop overlaps.
    found["phone"] = [p for p in found["phone"] if not PATTERNS["date"].fullmatch(p.strip())
                      and sum(c.isdigit() for c in p) >= 7]
    return found


def extract_entities(text: str) -> dict[str, list[str]]:
    text = text or ""
    patterns = find_patterns(text)
    orgs = _unique([m.strip() for m in ORG_SUFFIX.findall(text)])
    people = _unique(PERSON_TITLE.findall(text) + PERSON_ROLE.findall(text) + PERSON_VERB.findall(text))
    people = [p for p in people if not any(p in o for o in orgs) and p not in LOCATIONS]
    locations = sorted({loc for loc in LOCATIONS if re.search(rf"\b{re.escape(loc)}\b", text)})
    return {
        "people": people[:15],
        "organizations": orgs[:15],
        "locations": locations[:15],
        "dates": patterns["date"][:20],
        "monetary_values": patterns["money"][:20],
        "percentages": patterns["percentage"][:20],
        "emails": patterns["email"][:20],
        "phone_numbers": patterns["phone"][:20],
        "urls": patterns["url"][:20],
    }


def key_value_pairs(text: str) -> dict[str, str]:
    """Parse ``Label: value`` lines, common in invoices, forms and tickets."""
    pairs: dict[str, str] = {}
    for line in (text or "").splitlines():
        m = re.match(r"^\s*([A-Za-z][A-Za-z0-9 #/&()._-]{1,40}?)\s*[:=]\s*(.+?)\s*$", line)
        if m and len(m.group(2)) <= 200:
            pairs.setdefault(m.group(1).strip().lower(), m.group(2).strip())
    return pairs


# ------------------------------------------------------- classification ---

def sentiment(text: str) -> tuple[str, float]:
    tokens = words(text)
    pos = sum(t in POSITIVE for t in tokens)
    neg = sum(t in NEGATIVE for t in tokens)
    if pos + neg == 0:
        return "neutral", 0.0
    score = (pos - neg) / (pos + neg)
    label = "positive" if score > 0.2 else "negative" if score < -0.2 else "neutral"
    return label, round(score, 3)


def action_items(text: str, max_items: int = 8) -> list[str]:
    items = [s for s in split_sentences(text) if ACTION_CUES.search(s)]
    return _unique([truncate_words(s, 30) for s in items])[:max_items]


def urgency(text: str) -> str:
    hits = len(URGENT_CUES.findall(text or ""))
    return "high" if hits >= 2 else "medium" if hits == 1 else "low"


def classify(text: str, categories: list[str]) -> tuple[str, float]:
    """Pick the category whose name/keywords best match the text."""
    if not categories:
        return "uncategorized", 0.0
    tokens = Counter(content_words(text))
    scores = []
    for cat in categories:
        cat_words = content_words(cat.replace("_", " ").replace("/", " "))
        score = sum(tokens[w] + sum(v for k, v in tokens.items() if k.startswith(w[:5]) and k != w)
                    for w in cat_words)
        scores.append(score)
    best = int(np.argmax(scores))
    total = sum(scores)
    confidence = round(scores[best] / total, 2) if total else round(1 / len(categories), 2)
    return categories[best], confidence


# ------------------------------------------------------ question answer ---

@dataclass
class Passage:
    index: int
    text: str
    score: float


def best_passages(question: str, text: str, top_k: int = 3) -> list[Passage]:
    """Rank sentences of ``text`` by TF-IDF similarity to ``question``."""
    sentences = split_sentences(text)
    if not sentences or not content_words(question):
        return []
    try:
        vec = TfidfVectorizer(stop_words=list(STOP_WORDS), ngram_range=(1, 2), sublinear_tf=True)
        matrix = vec.fit_transform(sentences + [question])
    except ValueError:
        return []
    sims = (matrix[:-1] @ matrix[-1].T).toarray().ravel()
    order = sims.argsort()[::-1][:top_k]
    return [Passage(int(i), sentences[i], float(sims[i])) for i in order if sims[i] > 0]


# ------------------------------------------------------------ rewriting ---

_FILLER = re.compile(
    r"\b(very|really|basically|actually|just|quite|simply|literally|in order to|"
    r"at this point in time|due to the fact that|it is important to note that)\b\s*",
    re.IGNORECASE,
)
_CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "don't": "do not", "doesn't": "does not",
    "isn't": "is not", "aren't": "are not", "we're": "we are", "it's": "it is",
    "i'm": "I am", "they're": "they are", "you're": "you are", "didn't": "did not",
    "wasn't": "was not", "couldn't": "could not", "shouldn't": "should not", "let's": "let us",
}
_INFORMAL = {
    "gonna": "going to", "wanna": "want to", "asap": "as soon as possible", "fyi": "for your information",
    "thx": "thank you", "pls": "please", "btw": "by the way", "info": "information", "stuff": "items",
    "guys": "everyone", "kinda": "somewhat", "lots of": "many", "a lot of": "many", "get back to": "respond to",
}
_SIMPLE = {
    "utilize": "use", "facilitate": "help", "leverage": "use", "approximately": "about",
    "commence": "start", "terminate": "end", "subsequently": "later", "endeavor": "try",
    "demonstrate": "show", "sufficient": "enough", "additional": "more", "numerous": "many",
    "prior to": "before", "in the event that": "if", "with regard to": "about",
}


def _replace_map(text: str, mapping: dict[str, str]) -> str:
    for src, dst in mapping.items():
        text = re.sub(rf"\b{re.escape(src)}\b",
                      lambda m, d=dst: d[0].upper() + d[1:] if m.group(0)[0].isupper() else d,
                      text, flags=re.IGNORECASE)
    return text


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text or "").strip()
    text = re.sub(r"\b(\w+)( \1\b)+", r"\1", text, flags=re.IGNORECASE)  # repeated words
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,.;:!?])(?=[A-Za-z])", r"\1 ", text)
    # Capitalise sentence starts.
    text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    text = re.sub(r"\bi\b", "I", text)
    if text and text[-1] not in ".!?":
        text += "."
    return text


def rewrite(text: str, style: str) -> str:
    style = (style or "").lower()
    out = clean_text(text)
    if style in {"formal", "professional", "persuasive", "executive"}:
        out = _replace_map(out, _INFORMAL)
        out = _replace_map(out, _CONTRACTIONS)
        out = out.replace("!", ".")
    if style in {"concise", "executive", "simple", "simplify"}:
        out = _FILLER.sub("", out)
    if style in {"simple", "simplify", "friendly", "casual"}:
        out = _replace_map(out, _SIMPLE)
    if style == "concise":
        sentences = split_sentences(out)
        if len(sentences) > 3:
            out = summarize(out, max(2, len(sentences) // 2))
    return clean_text(out)
