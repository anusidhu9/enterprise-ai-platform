"""Built-in prompt templates.

These are seeded into the database on startup (see ``app.db.seed``) and appear
in the Prompt Library, where users can inspect, test and clone them. Services
call them by key through ``LLMGateway.run_template``.

Conventions
-----------
* Long user-supplied content is wrapped in XML-style tags so the model can tell
  instructions from data, and is never interpolated into the system prompt.
* Parameter names match the ``hints`` the offline mock provider reads, so the
  same template works with Claude and in offline demo mode.
"""

from __future__ import annotations

from app.prompts.models import PromptParameter as P
from app.prompts.models import PromptSpec

TONES = ["professional", "formal", "friendly", "persuasive", "concise", "enthusiastic", "empathetic"]
CONTENT_TYPES = ["email", "report", "proposal", "announcement", "social_post", "executive_summary"]
LENGTHS = ["short", "medium", "long"]
REWRITE_STYLES = ["professional", "formal", "concise", "friendly", "simple", "persuasive", "executive"]

_GROUNDING = (
    "Base every statement only on the content provided between the tags. If the content "
    "does not contain the information needed, say so instead of guessing."
)

BUILTIN_PROMPTS: list[PromptSpec] = [
    # ------------------------------------------------------- assistant ---
    PromptSpec(
        key="assistant.chat",
        name="AI Assistant",
        category="assistant",
        description="General-purpose business assistant with conversation memory and optional document context.",
        task="chat",
        system_prompt=(
            "You are an enterprise AI assistant that helps employees with writing, analysis and "
            "research. Be accurate, concise and well-structured; use Markdown lists and headings "
            "when they improve readability. If you are unsure, say so.\n"
            "{% if document_text %}\n"
            "The user has attached a document. Use it to answer questions about it and cite the "
            "relevant passage when you do. " + _GROUNDING + "\n"
            "<document>\n{{ document_text }}\n</document>\n"
            "{% endif %}"
        ),
        user_prompt="{{ message }}",
        parameters=[
            P(name="message", type="text", description="The user's message."),
            P(name="document_text", type="text", required=False,
              description="Optional document attached to the conversation."),
        ],
    ),
    # --------------------------------------------------------- content ---
    PromptSpec(
        key="content.generate",
        name="Business Content Generator",
        category="content",
        description="Drafts emails, reports, proposals, announcements and social posts from structured inputs.",
        task="generate",
        system_prompt=(
            "You are an expert business writer. Produce polished, ready-to-send content. "
            "Return only the content itself, with no preamble or commentary. Use Markdown "
            "headings for reports and proposals; start emails with a 'Subject:' line."
        ),
        user_prompt=(
            "Write a {{ length }} {{ content_type | replace('_', ' ') }} in a {{ tone }} tone.\n\n"
            "Topic: {{ topic }}\n"
            "Audience: {{ audience }}\n"
            "{% if recipient_name %}Recipient: {{ recipient_name }}\n{% endif %}"
            "{% if sender_name %}Sender: {{ sender_name }}\n{% endif %}"
            "{% if key_points %}\nKey points to cover:\n"
            "{% for point in key_points %}- {{ point }}\n{% endfor %}"
            "{% endif %}"
            "{% if call_to_action %}\nCall to action: {{ call_to_action }}\n{% endif %}"
            "{% if context %}\nBackground information:\n<context>\n{{ context }}\n</context>\n{% endif %}"
        ),
        parameters=[
            P(name="content_type", type="enum", options=CONTENT_TYPES, default="email"),
            P(name="topic", type="string", description="What the content is about."),
            P(name="tone", type="enum", options=TONES, default="professional"),
            P(name="audience", type="string", default="the team", required=False),
            P(name="length", type="enum", options=LENGTHS, default="medium"),
            P(name="key_points", type="list", required=False, description="One point per line."),
            P(name="recipient_name", type="string", required=False),
            P(name="sender_name", type="string", required=False),
            P(name="call_to_action", type="string", required=False),
            P(name="context", type="text", required=False, description="Optional background material."),
        ],
    ),
    PromptSpec(
        key="content.rewrite",
        name="Rewrite in Style",
        category="content",
        description="Rewrites text in a chosen style while preserving its meaning and facts.",
        task="rewrite",
        system_prompt=(
            "You are a professional editor. Rewrite the text in the requested style. Preserve "
            "every fact, figure and name. Return only the rewritten text."
        ),
        user_prompt="Rewrite the following text in a {{ style }} style.\n\n<text>\n{{ text }}\n</text>",
        parameters=[
            P(name="text", type="text"),
            P(name="style", type="enum", options=REWRITE_STYLES, default="professional"),
        ],
    ),
    PromptSpec(
        key="content.summarize",
        name="Summarize Text",
        category="content",
        description="Produces a prose summary followed by key points.",
        task="summarize",
        system_prompt="You summarise business content accurately. " + _GROUNDING,
        user_prompt=(
            "Write a {{ length }} summary of the text below, followed by a short 'Key points' "
            "bullet list.\n\n<text>\n{{ text }}\n</text>"
        ),
        parameters=[
            P(name="text", type="text"),
            P(name="length", type="enum", options=LENGTHS, default="medium"),
        ],
    ),
    # ------------------------------------------------------ extraction ---
    PromptSpec(
        key="extraction.entities",
        name="Entity & Key Information Extraction",
        category="extraction",
        description="Extracts people, organisations, locations, dates, amounts, topics and key points.",
        task="extract",
        system_prompt=(
            "You extract structured information from business text. Copy entity values exactly as "
            "they appear. Use empty lists when nothing of a kind is present. " + _GROUNDING
        ),
        user_prompt="Extract the key information from this text.\n\n<text>\n{{ text }}\n</text>",
        parameters=[P(name="text", type="text")],
    ),
    PromptSpec(
        key="extraction.custom",
        name="Custom Field Extraction",
        category="extraction",
        description="Extracts user-defined fields (name, type, description) into a JSON object.",
        task="extract",
        system_prompt=(
            "You extract specific fields from documents into JSON. Return null for a field whose "
            "value is not present. Never invent values. " + _GROUNDING
        ),
        user_prompt=(
            "Extract these fields:\n"
            "{% for field in fields %}- {{ field.name }} ({{ field.type | default('string') }})"
            "{% if field.description %}: {{ field.description }}{% endif %}\n{% endfor %}"
            "\n<text>\n{{ text }}\n</text>"
        ),
        parameters=[
            P(name="text", type="text"),
            P(name="fields", type="list", description="Field definitions: name, type, description."),
        ],
    ),
    PromptSpec(
        key="extraction.classify",
        name="Text Classification",
        category="extraction",
        description="Assigns one of the given categories plus sentiment and urgency.",
        task="classify",
        system_prompt=(
            "You classify business text. Choose exactly one category from the list provided. "
            "Confidence is a number between 0 and 1. Keep the rationale to one or two sentences."
        ),
        user_prompt=(
            "Categories: {{ categories | join(', ') }}\n\n"
            "Classify the following text.\n\n<text>\n{{ text }}\n</text>"
        ),
        parameters=[
            P(name="text", type="text"),
            P(name="categories", type="list", description="Allowed categories, one per line."),
        ],
    ),
    # ------------------------------------------------------- documents ---
    PromptSpec(
        key="documents.analyze",
        name="Document Analysis",
        category="documents",
        description="Full analysis of an uploaded document: summary, entities, dates, actions, risks.",
        task="analyze",
        system_prompt=(
            "You are a meticulous analyst reviewing business documents. Be specific and factual; "
            "quote figures exactly. " + _GROUNDING
        ),
        user_prompt=(
            "Analyse the document '{{ filename }}'.\n\n<document>\n{{ text }}\n</document>"
        ),
        parameters=[
            P(name="text", type="text"),
            P(name="filename", type="string", default="document", required=False),
        ],
    ),
    PromptSpec(
        key="documents.qa",
        name="Document Q&A",
        category="documents",
        description="Answers a question using only the given document, with supporting quotes.",
        task="answer",
        system_prompt=(
            "You answer questions about a document. Support the answer with short verbatim quotes. "
            "If the document does not answer the question, set answerable to false. " + _GROUNDING
        ),
        user_prompt="<document>\n{{ text }}\n</document>\n\nQuestion: {{ question }}",
        parameters=[
            P(name="text", type="text"),
            P(name="question", type="string"),
        ],
    ),
    PromptSpec(
        key="documents.structured_summary",
        name="Structured Summary",
        category="documents",
        description="TL;DR, key points, decisions, action items and open questions (ideal for meeting notes).",
        task="summarize",
        system_prompt="You turn business documents into structured summaries. " + _GROUNDING,
        user_prompt="Create a structured summary of this content.\n\n<text>\n{{ text }}\n</text>",
        parameters=[P(name="text", type="text")],
    ),
    # -------------------------------------------------------- analysis ---
    PromptSpec(
        key="analysis.insights",
        name="Dataset Insights",
        category="analysis",
        description="Turns computed dataset statistics into business insights and recommendations.",
        task="analyze",
        system_prompt=(
            "You are a senior data analyst. Interpret the pre-computed statistics; do not "
            "recompute or invent numbers. Highlight trends, outliers, data-quality issues and "
            "concrete, actionable recommendations."
        ),
        user_prompt=(
            "Dataset: {{ dataset_name }}\n"
            "{% if question %}Focus question: {{ question }}\n{% endif %}"
            "\n<statistics>\n{{ stats_json }}\n</statistics>"
        ),
        parameters=[
            P(name="dataset_name", type="string", default="dataset", required=False),
            P(name="stats_json", type="text", description="JSON statistics produced by the analysis engine."),
            P(name="question", type="string", required=False),
        ],
    ),
]
