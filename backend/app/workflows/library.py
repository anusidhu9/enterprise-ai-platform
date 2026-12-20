"""Built-in workflow definitions.

Seeded by ``app.db.seed.seed_workflows`` and upserted on every startup. Each is
validated through ``WorkflowSpec`` at import time, so a broken built-in fails
the test suite instead of a user's run.
"""

from __future__ import annotations

from typing import Any

from app.workflows.models import WorkflowSpec

_SPECS = [
    WorkflowSpec(
        name="Meeting Notes to Follow-up Email",
        description="Turns raw meeting notes into a structured summary and a ready-to-send "
                    "follow-up email listing the decisions and action items.",
        input_label="Meeting notes",
        steps=[
            {"id": "notes", "type": "structured_summary", "name": "Summarise the meeting",
             "input": "{{ input }}"},
            {"id": "email", "type": "generate", "name": "Draft the follow-up email",
             "input": "{{ steps.notes.tldr }}",
             "config": {"content_type": "email", "tone": "professional", "length": "medium",
                        "audience": "the meeting attendees",
                        "topic": "Follow-up: {{ steps.notes.title }}",
                        "key_points": "steps.notes.decisions + steps.notes.action_items",
                        "call_to_action": "Please confirm your action items and deadlines."}},
        ],
    ),
    WorkflowSpec(
        name="Support Ticket Triage",
        description="Classifies a customer message, extracts the key details, drafts an "
                    "empathetic reply and, for urgent tickets only, writes an escalation note.",
        input_label="Customer message",
        steps=[
            {"id": "triage", "type": "classify", "name": "Classify the ticket", "input": "{{ input }}",
             "config": {"categories": ["billing", "technical issue", "account access",
                                       "feature request", "complaint"]}},
            {"id": "details", "type": "extract_entities", "name": "Extract customer details",
             "input": "{{ input }}"},
            {"id": "escalation", "type": "summarize", "name": "Escalation note (urgent only)",
             "input": "{{ input }}", "when": "steps.triage.urgency == 'high'",
             "config": {"length": "short"}},
            {"id": "reply", "type": "generate", "name": "Draft the customer reply",
             "input": "{{ input }}",
             "config": {"content_type": "email", "tone": "empathetic", "length": "short",
                        "audience": "the customer",
                        "topic": "your {{ steps.triage.category }} request",
                        "key_points": "steps.details.key_points[:3]"}},
        ],
    ),
    WorkflowSpec(
        name="Contract Review",
        description="Pulls the key commercial terms out of a contract, answers the "
                    "termination question and writes a plain-language summary.",
        input_label="Contract text",
        steps=[
            {"id": "terms", "type": "extract_fields", "name": "Extract key terms", "input": "{{ input }}",
             "config": {"fields": [
                 {"name": "parties", "type": "list", "description": "Companies that are party to the agreement"},
                 {"name": "effective_date", "type": "date", "description": "Date the agreement starts"},
                 {"name": "term", "type": "string", "description": "Duration of the agreement"},
                 {"name": "total_value", "type": "string", "description": "Total contract value or fees"},
                 {"name": "governing_law", "type": "string", "description": "Governing law or jurisdiction"},
             ]}},
            {"id": "termination", "type": "answer", "name": "Check termination terms",
             "input": "{{ input }}",
             "config": {"question": "What are the termination conditions and any early termination penalty?"}},
            {"id": "summary", "type": "summarize", "name": "Plain-language summary",
             "input": "{{ input }}", "config": {"length": "short"}},
        ],
    ),
    WorkflowSpec(
        name="Content Repurposing",
        description="Condenses long-form content into an executive summary and a social "
                    "media post.",
        input_label="Article, report or blog post",
        steps=[
            {"id": "summary", "type": "summarize", "name": "Summarise", "input": "{{ input }}",
             "config": {"length": "medium"}},
            {"id": "executive", "type": "rewrite", "name": "Executive version",
             "config": {"style": "executive"}},
            {"id": "social", "type": "generate", "name": "Social media post",
             "input": "{{ steps.summary.text }}",
             "config": {"content_type": "social_post", "tone": "enthusiastic", "length": "short",
                        "audience": "our followers",
                        "topic": "{{ steps.summary.text | truncate(120) }}"}},
        ],
    ),
]

BUILTIN_WORKFLOWS: list[dict[str, Any]] = [spec.model_dump(mode="json") for spec in _SPECS]
