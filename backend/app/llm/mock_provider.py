"""Offline LLM provider for demos, development and tests.

The mock does not return canned strings: every output is computed from the
request using the local NLP toolkit (TF-IDF summarisation, sentence ranking,
regex/heuristic entity recognition, lexicon sentiment, key-value parsing).
Quality is naturally below a frontier model, but the outputs are genuinely
derived from the input and always satisfy the requested JSON schema, so every
workflow in the platform can be exercised end-to-end without an API key.
"""

from __future__ import annotations

import ast
import json
import operator
import re
import time
from collections.abc import Callable
from typing import Any

from app.llm import local_nlp as nlp
from app.llm.base import LLMProvider, LLMRequest, LLMResponse


class MockProvider(LLMProvider):
    name = "mock"
    local = True

    def __init__(self, model: str = "mock-local-nlp-1") -> None:
        self.model = model
        self._schema_builders: dict[str, Callable[[LLMRequest], dict[str, Any]]] = {
            "entity_extraction": self._entity_extraction,
            "document_analysis": self._document_analysis,
            "document_answer": self._document_answer,
            "structured_summary": self._structured_summary,
            "classification": self._classification,
            "custom_extraction": self._custom_extraction,
            "dataset_insights": self._dataset_insights,
        }

    # ------------------------------------------------------------ entry ---
    def complete(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        data: dict[str, Any] | None = None
        if request.json_schema is not None:
            builder = self._schema_builders.get(request.schema_name or "", self._generic_json)
            data = builder(request)
            text = json.dumps(data, ensure_ascii=False)
        else:
            text = self._text_for_task(request)

        prompt_chars = len(request.system) + sum(len(m.content) for m in request.messages)
        return LLMResponse(
            text=text,
            data=data,
            provider=self.name,
            model=self.model,
            input_tokens=nlp.estimate_tokens("x" * prompt_chars),
            output_tokens=nlp.estimate_tokens(text),
            tokens_estimated=True,
            latency_ms=(time.perf_counter() - start) * 1000,
            stop_reason="end_turn",
        )

    def _text_for_task(self, request: LLMRequest) -> str:
        h = request.hints
        if request.task == "generate":
            return compose_content(h)
        if request.task == "rewrite":
            return nlp.rewrite(h.get("text", self._last_user(request)), h.get("style", "professional"))
        if request.task == "summarize":
            return self._summary_text(h.get("text", self._last_user(request)), h.get("length", "medium"))
        if request.task == "answer":
            return self._answer_text(h.get("question", self._last_user(request)), h.get("text", ""))
        if request.task == "analyze":
            return self._analysis_text(h)
        return self._chat(request)

    # ---------------------------------------------------------- helpers ---
    @staticmethod
    def _last_user(request: LLMRequest) -> str:
        for msg in reversed(request.messages):
            if msg.role == "user":
                return msg.content
        return ""

    @staticmethod
    def _summary_text(text: str, length: str) -> str:
        n = {"short": 2, "medium": 4, "long": 7}.get(length, 4)
        summary = nlp.summarize(text, n)
        points = nlp.key_points(text, 3 if length == "short" else 5)
        bullets = "\n".join(f"- {p}" for p in points if p not in summary)
        return summary + (f"\n\nKey points:\n{bullets}" if bullets else "")

    @staticmethod
    def _answer_text(question: str, text: str) -> str:
        passages = nlp.best_passages(question, text, top_k=3)
        if not passages or passages[0].score < 0.05:
            return ("I could not find information in the provided content that answers this "
                    "question.")
        ordered = sorted(passages, key=lambda p: p.index)
        return "Based on the content: " + " ".join(p.text for p in ordered)

    @staticmethod
    def _analysis_text(h: dict[str, Any]) -> str:
        insights = build_dataset_insights(h.get("stats", {}))
        lines = [insights["headline"], ""]
        lines += [f"- {i['title']}: {i['detail']}" for i in insights["insights"]]
        if insights["recommendations"]:
            lines += ["", "Recommendations:"] + [f"- {r}" for r in insights["recommendations"]]
        return "\n".join(lines)

    # ------------------------------------------------------------- chat ---
    def _chat(self, request: LLMRequest) -> str:
        message = self._last_user(request).strip()
        lower = message.lower()
        history = [m for m in request.messages[:-1]]
        doc_text = request.hints.get("document_text")

        if doc_text:
            return self._answer_text(message, doc_text)
        if re.fullmatch(r"(hi|hello|hey|good (morning|afternoon|evening))[!. ]*", lower):
            return ("Hello! I'm your enterprise AI assistant (running in offline demo mode). "
                    "I can summarise text, draft emails, rewrite content, extract entities and "
                    "keep track of our conversation. What would you like to work on?")
        if re.search(r"what can you do|help me with|your capabilities|how can you help", lower):
            return ("Here is what I can help with:\n- Summarise long text (\"summarize: ...\")\n"
                    "- Draft emails (\"draft an email about ...\")\n- Rewrite text in a tone "
                    "(\"make this formal: ...\")\n- Extract people, organisations, dates and amounts\n"
                    "- Answer questions about a document attached to the conversation\n"
                    "- Recall what we discussed earlier in this conversation")
        if re.search(r"what did i (ask|say)|earlier|previous(ly)?|recap|so far", lower) and history:
            user_turns = [m.content for m in history if m.role == "user"]
            topics = nlp.extract_keywords(" ".join(user_turns), 5)
            recap = "\n".join(f"{i + 1}. {nlp.truncate_words(t, 20)}" for i, t in enumerate(user_turns[-5:]))
            return (f"So far you asked me about:\n{recap}\n\nMain topics: {', '.join(topics) or 'n/a'}.")
        expr = re.fullmatch(r"(?:what is|calculate|compute)?\s*([\d\s+\-*/().%]+)\??", lower)
        if expr and re.search(r"\d\s*[+\-*/%]\s*\d", expr.group(1)):
            value = _safe_eval(expr.group(1))
            if value is not None:
                return f"{expr.group(1).strip()} = {value:,.4g}"

        payload = _payload_after_instruction(message) or _previous_long_text(history)
        if re.search(r"\b(summari[sz]e|tl;?dr|summary)\b", lower) and payload:
            return "Summary:\n" + self._summary_text(payload, "medium")
        if re.search(r"\b(rewrite|rephrase|make (this|it)|improve|polish)\b", lower) and payload:
            style = next((s for s in ("formal", "concise", "friendly", "simple", "persuasive")
                          if s in lower), "professional")
            return f"Here is a {style} version:\n\n" + nlp.rewrite(payload, style)
        if re.search(r"\b(extract|entities|who|which companies)\b", lower) and payload:
            ents = {k: v for k, v in nlp.extract_entities(payload).items() if v}
            if ents:
                return "I found:\n" + "\n".join(f"- {k.replace('_', ' ').title()}: {', '.join(v)}"
                                                for k, v in ents.items())
        if re.search(r"\b(draft|write|compose)\b.*\b(email|mail|message)\b", lower):
            topic = re.sub(r".*\b(about|regarding|on|for)\b", "", message, count=1, flags=re.I).strip(" .?")
            return compose_content({"content_type": "email", "topic": topic or "the matter discussed",
                                    "tone": "professional"})

        # Context-aware fallback: connect the message to earlier turns.
        keywords = nlp.extract_keywords(message, 4)
        earlier = nlp.extract_keywords(" ".join(m.content for m in history if m.role == "user"), 4)
        refers_back = re.search(r"\b(it|that|this|those|them)\b", lower) and earlier
        lines = []
        if refers_back:
            lines.append(f"Continuing our discussion about {', '.join(earlier[:2])}:")
        if keywords:
            lines.append(f"Your message focuses on {', '.join(keywords)}.")
        if len(message.split()) > 40:
            lines.append("Key points I picked out:\n" + "\n".join(f"- {p}" for p in nlp.key_points(message, 3)))
        lines.append("I'm running in offline demo mode, so open-ended reasoning is limited. Try asking me "
                     "to summarise, rewrite, extract or draft something, or switch the provider to "
                     "Claude in Settings for full conversational answers.")
        return "\n\n".join(lines)

    # --------------------------------------------------- schema builders ---
    @staticmethod
    def _text(request: LLMRequest) -> str:
        return request.hints.get("text") or MockProvider._last_user(request)

    def _entity_extraction(self, request: LLMRequest) -> dict[str, Any]:
        text = self._text(request)
        return {
            "summary": nlp.summarize(text, 2),
            "entities": nlp.extract_entities(text),
            "topics": nlp.extract_keywords(text, 6),
            "key_points": nlp.key_points(text, 5),
            "important_dates": dated_events(text),
        }

    def _document_analysis(self, request: LLMRequest) -> dict[str, Any]:
        text = self._text(request)
        label, _ = nlp.sentiment(text)
        risk_sentences = [s for s in nlp.split_sentences(text)
                          if re.search(r"\b(risk|concern|issue|delay|threat|exposure|penalt|breach|liabilit)", s, re.I)]
        first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        title = first_line if 3 <= len(first_line.split()) <= 14 else request.hints.get("filename", "Document")
        return {
            "title": title.strip("# "),
            "document_type": guess_document_type(text),
            "summary": nlp.summarize(text, 4),
            "key_points": nlp.key_points(text, 6),
            "topics": nlp.extract_keywords(text, 8),
            "entities": nlp.extract_entities(text),
            "important_dates": dated_events(text),
            "action_items": nlp.action_items(text),
            "risks": [nlp.truncate_words(s, 30) for s in risk_sentences[:5]],
            "sentiment": label,
        }

    def _document_answer(self, request: LLMRequest) -> dict[str, Any]:
        question = request.hints.get("question", self._last_user(request))
        passages = nlp.best_passages(question, request.hints.get("text", ""), top_k=3)
        if not passages or passages[0].score < 0.05:
            return {"answer": "The document does not appear to contain information that answers this question.",
                    "supporting_quotes": [], "confidence": "low", "answerable": False}
        best = passages[0].score
        ordered = sorted(passages, key=lambda p: p.index)
        return {
            "answer": " ".join(p.text for p in ordered),
            "supporting_quotes": [p.text for p in passages],
            "confidence": "high" if best > 0.35 else "medium" if best > 0.15 else "low",
            "answerable": True,
        }

    def _structured_summary(self, request: LLMRequest) -> dict[str, Any]:
        text = self._text(request)
        decisions = [s for s in nlp.split_sentences(text)
                     if re.search(r"\b(decided|agreed|approved|will move|chose|selected|resolved)\b", s, re.I)]
        questions = [s for s in nlp.split_sentences(text) if s.endswith("?")]
        first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "Summary")
        return {
            "title": nlp.truncate_words(first_line.strip("# "), 12),
            "tldr": nlp.summarize(text, 2),
            "key_points": nlp.key_points(text, 5),
            "decisions": [nlp.truncate_words(d, 30) for d in decisions[:5]],
            "action_items": nlp.action_items(text, 6),
            "open_questions": [nlp.truncate_words(q, 30) for q in questions[:5]],
        }

    def _classification(self, request: LLMRequest) -> dict[str, Any]:
        text = self._text(request)
        categories = request.hints.get("categories") or ["general"]
        category, confidence = nlp.classify(text, categories)
        label, score = nlp.sentiment(text)
        level = nlp.urgency(text)
        terms = [w for w in nlp.content_words(text) if any(w.startswith(c[:5]) for c in nlp.content_words(category))]
        rationale = (f"Matched {len(terms)} term(s) related to '{category}'"
                     f"{' (' + ', '.join(sorted(set(terms))[:4]) + ')' if terms else ''}; "
                     f"sentiment score {score:+.2f}; urgency cues: {level}.")
        return {"category": category, "confidence": confidence, "sentiment": label,
                "urgency": level, "rationale": rationale}

    def _custom_extraction(self, request: LLMRequest) -> dict[str, Any]:
        text = self._text(request)
        fields = request.hints.get("fields", [])
        return {f["name"]: extract_custom_field(text, f) for f in fields}

    def _dataset_insights(self, request: LLMRequest) -> dict[str, Any]:
        return build_dataset_insights(request.hints.get("stats", {}))

    def _generic_json(self, request: LLMRequest) -> dict[str, Any]:
        return _fill_schema(request.json_schema or {}, self._text(request))


# ====================================================== content composer ===

TONES: dict[str, dict[str, str]] = {
    "professional": {"greet": "Hello {name},", "open": "I am writing regarding {topic}.",
                     "close": "Please let me know if you have any questions.", "sign": "Best regards,"},
    "formal": {"greet": "Dear {name},", "open": "I am writing to inform you about {topic}.",
               "close": "I would be grateful for your consideration of the above.", "sign": "Yours sincerely,"},
    "friendly": {"greet": "Hi {name},", "open": "Hope you're doing well! I wanted to share a quick update on {topic}.",
                 "close": "Let me know what you think - happy to chat anytime.", "sign": "Cheers,"},
    "persuasive": {"greet": "Hello {name},", "open": "I'd like to make the case for {topic}, which presents a clear opportunity for us.",
                   "close": "I'm confident this is the right move and would welcome the chance to discuss next steps.",
                   "sign": "Kind regards,"},
    "concise": {"greet": "Hi {name},", "open": "Quick note on {topic}.", "close": "Thanks.", "sign": "Regards,"},
    "enthusiastic": {"greet": "Hi {name},", "open": "I'm excited to share news about {topic}!",
                     "close": "Thanks so much - looking forward to what's next!", "sign": "Best,"},
    "empathetic": {"greet": "Dear {name},", "open": "Thank you for your patience regarding {topic}. I understand how important this is.",
                   "close": "Please don't hesitate to reach out if there is anything else we can do.", "sign": "Warm regards,"},
}


def _points_from_hints(h: dict[str, Any]) -> list[str]:
    points = [p.strip() for p in h.get("key_points", []) if p and p.strip()]
    if not points and h.get("context"):
        points = nlp.key_points(h["context"], 4) or [nlp.truncate_words(h["context"], 40)]
    return points


def _sentence(point: str) -> str:
    point = point.strip().rstrip(".")
    return point[0].upper() + point[1:] + "." if point else ""


def compose_content(h: dict[str, Any]) -> str:
    """Assemble business content from structured inputs (offline generation)."""
    ctype = (h.get("content_type") or "email").lower()
    tone_key = (h.get("tone") or "professional").lower()
    tone = TONES.get(tone_key, TONES["professional"])
    topic = (h.get("topic") or "the project update").strip().rstrip(".")
    audience = h.get("audience") or "the team"
    points = _points_from_hints(h)
    length = h.get("length", "medium")
    sender = h.get("sender_name") or "[Your Name]"
    recipient = h.get("recipient_name") or ("Team" if "team" in audience.lower() else "there")

    if ctype == "email":
        body = [f"Subject: {topic[0].upper() + topic[1:]}", "", tone["greet"].format(name=recipient), "",
                tone["open"].format(topic=topic)]
        if points:
            body += ["", "Key details:" if tone_key != "friendly" else "Here are the highlights:"]
            body += [f"- {_sentence(p)}" for p in points]
        if h.get("call_to_action"):
            body += ["", _sentence(h["call_to_action"])]
        body += ["", tone["close"], "", tone["sign"], sender]
        return "\n".join(body)

    if ctype == "social_post":
        tags = " ".join("#" + re.sub(r"\W", "", k.title()) for k in nlp.extract_keywords(topic + " " + " ".join(points), 3))
        lead = {"enthusiastic": "Big news!", "formal": "Announcement:", "friendly": "Exciting update!"}.get(tone_key, "Update:")
        text = f"{lead} {_sentence(topic)} " + " ".join(_sentence(p) for p in points[:3])
        return nlp.truncate_words(text, 60) + (f"\n\n{tags}" if tags else "")

    title = topic[0].upper() + topic[1:]
    if ctype in {"report", "proposal"}:
        findings = points or [f"{title} requires further analysis."]
        recs = [f"Prioritise {nlp.truncate_words(p.rstrip('.'), 12).lower()}" for p in findings[:3]]
        sections = [f"# {title}", "", f"Prepared for: {audience}", "",
                    "## Executive Summary",
                    f"This {ctype} covers {topic}. " + " ".join(_sentence(p) for p in findings[:2]), ""]
        if ctype == "proposal":
            sections += ["## Objective", f"To secure agreement from {audience} on {topic}.", ""]
        sections += ["## Key Findings" if ctype == "report" else "## Proposed Approach"]
        sections += [f"{i}. {_sentence(p)}" for i, p in enumerate(findings, 1)]
        if length != "short":
            sections += ["", "## Recommendations"] + [f"- {r}." for r in recs]
            sections += ["", "## Next Steps", "- Review this document with stakeholders.",
                         "- Confirm owners and timelines for each recommendation."]
        return "\n".join(sections)

    if ctype == "announcement":
        lines = [f"# {title}", "", tone["open"].format(topic=topic), ""]
        lines += [_sentence(p) for p in points]
        lines += ["", tone["close"]]
        return "\n".join(lines)

    # Generic / executive summary.
    source = h.get("context") or " ".join(points) or topic
    return f"# {title}\n\n" + nlp.summarize(source, 3) + "\n\n" + "\n".join(f"- {_sentence(p)}" for p in points)


# ======================================================= other builders ===

DOC_TYPES = {
    "invoice": r"\binvoice|amount due|bill to|payment terms\b",
    "contract": r"\bagreement|hereby|party|parties|terms and conditions|governing law\b",
    "meeting notes": r"\bmeeting|attendees|agenda|minutes|action items\b",
    "report": r"\breport|findings|analysis|quarter|results|revenue\b",
    "email": r"^(from|to|subject):",
    "resume": r"\bexperience|education|skills|employment\b",
    "policy": r"\bpolicy|employees must|compliance|procedure\b",
    "proposal": r"\bproposal|we propose|scope of work|deliverables\b",
}


def guess_document_type(text: str) -> str:
    scores = {name: len(re.findall(p, text, re.I | re.M)) for name, p in DOC_TYPES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general document"


def dated_events(text: str, limit: int = 10) -> list[dict[str, str]]:
    events = []
    for sentence in nlp.split_sentences(text):
        for date in nlp.PATTERNS["date"].findall(sentence):
            events.append({"date": date, "description": nlp.truncate_words(sentence, 25)})
    seen, unique = set(), []
    for e in events:
        if e["date"] not in seen:
            seen.add(e["date"])
            unique.append(e)
    return unique[:limit]


_FIELD_HINTS: dict[str, str] = {
    "email": "email", "mail": "email", "phone": "phone", "tel": "phone", "mobile": "phone",
    "date": "date", "deadline": "date", "due": "date", "amount": "money", "total": "money",
    "price": "money", "cost": "money", "budget": "money", "salary": "money", "fee": "money",
    "url": "url", "website": "url", "percent": "percentage", "rate": "percentage",
}


def extract_custom_field(text: str, field: dict[str, Any]) -> Any:
    """Heuristically extract a user-defined field (offline mode)."""
    name: str = field["name"]
    ftype: str = field.get("type", "string")
    label = name.replace("_", " ").lower()
    pairs = nlp.key_value_pairs(text)

    # 1. Exact or partial label match in "Label: value" lines.
    for key, value in pairs.items():
        if key == label or label in key or (len(key) > 3 and key in label):
            return _coerce(value, ftype)

    # 2. Pattern-based fields (email, dates, amounts...).
    entities = nlp.find_patterns(text)
    for hint, pattern_name in _FIELD_HINTS.items():
        if hint in label and entities.get(pattern_name):
            values = entities[pattern_name]
            return values if ftype == "list" else _coerce(values[0], ftype)
    ents = nlp.extract_entities(text)
    if any(k in label for k in ("company", "organization", "organisation", "vendor", "client", "customer")):
        if ents["organizations"]:
            return ents["organizations"] if ftype == "list" else ents["organizations"][0]
    if any(k in label for k in ("name", "person", "contact", "owner", "manager")) and ents["people"]:
        return ents["people"] if ftype == "list" else ents["people"][0]
    if any(k in label for k in ("location", "city", "country", "region")) and ents["locations"]:
        return ents["locations"] if ftype == "list" else ents["locations"][0]

    # 3. Most relevant sentence for the field's name + description.
    query = f"{label} {field.get('description', '')}"
    passages = nlp.best_passages(query, text, top_k=3)
    if ftype == "list":
        return [p.text for p in passages if p.score > 0.05]
    if ftype == "boolean":
        return bool(passages and passages[0].score > 0.1)
    if passages and passages[0].score > 0.05:
        return _coerce(passages[0].text, ftype)
    return None


def _coerce(value: str, ftype: str) -> Any:
    if ftype == "number":
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", value)
        return float(m.group(0).replace(",", "")) if m else None
    if ftype == "boolean":
        return value.strip().lower() in {"yes", "true", "y", "1", "approved", "signed"}
    if ftype == "list":
        return [v.strip() for v in re.split(r"[,;]", value) if v.strip()]
    return value


def build_dataset_insights(stats: dict[str, Any]) -> dict[str, Any]:
    """Turn computed dataset statistics into narrative insights (offline mode)."""
    rows, cols = stats.get("row_count", 0), stats.get("column_count", 0)
    insights: list[dict[str, str]] = []
    recs: list[str] = []

    missing = stats.get("missing", {})
    worst = sorted(((c, p) for c, p in missing.items() if p > 0), key=lambda x: -x[1])
    if worst:
        c, p = worst[0]
        insights.append({"title": "Data completeness",
                         "detail": f"{len(worst)} column(s) have missing values; '{c}' is the most affected ({p:.1f}% missing)."})
        if p > 5:
            recs.append(f"Investigate the data collection for '{c}' or impute its missing values before modelling.")
    else:
        insights.append({"title": "Data completeness", "detail": "No missing values were found in any column."})

    for corr in stats.get("top_correlations", [])[:2]:
        direction = "positive" if corr["correlation"] > 0 else "negative"
        insights.append({"title": f"Correlation: {corr['a']} vs {corr['b']}",
                         "detail": f"Strong {direction} relationship (r = {corr['correlation']:.2f})."})
    for trend in stats.get("trends", [])[:2]:
        insights.append({"title": f"Trend in {trend['column']}",
                         "detail": f"{trend['column']} is {trend['direction']} over {trend['over']} "
                                   f"({trend['pct_change']:+.1f}% from first to last period, R² = {trend['r2']:.2f})."})
        if trend["direction"] == "decreasing":
            recs.append(f"Review the drivers behind the decline in {trend['column']}.")
    anomalies = stats.get("anomalies", {})
    if anomalies.get("count"):
        insights.append({"title": "Anomalies",
                         "detail": f"{anomalies['count']} unusual row(s) ({anomalies['pct']:.1f}%) were flagged by an Isolation Forest."})
        recs.append("Review the flagged anomalous rows for data-entry errors or genuine outliers.")
    for seg in stats.get("segments", [])[:1]:
        insights.append({"title": f"Top {seg['dimension']} by {seg['metric']}",
                         "detail": f"'{seg['top']}' leads with {seg['top_share']:.1f}% of total {seg['metric']}."})
        if seg["top_share"] > 40:
            recs.append(f"High concentration in '{seg['top']}': assess dependency risk across {seg['dimension']}.")
    clusters = stats.get("clusters")
    if clusters:
        insights.append({"title": "Natural groupings",
                         "detail": f"K-means found {clusters['k']} clusters (silhouette {clusters['silhouette']:.2f})."})
    if not recs:
        recs.append("The dataset looks healthy; consider adding a time dimension to track trends.")
    headline = f"Analysed {rows:,} rows across {cols} columns: {len(insights)} notable findings."
    return {"headline": headline, "insights": insights, "recommendations": recs}


def _fill_schema(schema: dict[str, Any], text: str) -> Any:
    t = schema.get("type")
    if t == "object":
        return {k: _fill_schema(v, text) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        return []
    if t in ("number", "integer"):
        return 0
    if t == "boolean":
        return False
    if "enum" in schema:
        return schema["enum"][0]
    if "anyOf" in schema:
        return None
    return nlp.summarize(text, 1)


# ============================================================= utilities ===

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _safe_eval(expr: str) -> float | None:
    """Evaluate a plain arithmetic expression without ``eval``."""
    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("unsupported expression")
    try:
        return float(ev(ast.parse(expr.strip(), mode="eval").body))
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
        return None


def _payload_after_instruction(message: str) -> str:
    m = re.search(r"[:\n]\s*(.{40,})$", message, re.S)
    if m:
        return m.group(1).strip()
    quoted = re.search(r"[\"“](.{30,})[\"”]", message, re.S)
    return quoted.group(1) if quoted else ""


def _previous_long_text(history: list) -> str:
    for msg in reversed(history):
        if msg.role == "user" and len(msg.content.split()) > 40:
            return msg.content
    return ""
