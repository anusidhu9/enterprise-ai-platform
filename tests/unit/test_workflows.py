import pytest
from pydantic import ValidationError

from app.llm.gateway import LLMGateway
from app.workflows.engine import execute
from app.workflows.library import BUILTIN_WORKFLOWS
from app.workflows.models import WorkflowSpec
from app.workflows.steps import STEP_TYPES, catalog

TEXT = (
    "The quarterly review covered revenue growth of 12% and a new pricing model. "
    "Anna Berg will finalise the pricing proposal by 30 March 2026. "
    "The team decided to pause the legacy product line. Budget for Q2 is $400,000."
)


def spec(*steps, name="Test"):
    return WorkflowSpec(name=name, steps=list(steps))


@pytest.fixture
def gateway(db_session):
    return LLMGateway(db_session)


# -------------------------------------------------------------- validation ---
def test_builtins_are_valid_and_catalog_lists_every_type():
    assert len(BUILTIN_WORKFLOWS) == 4
    for wf in BUILTIN_WORKFLOWS:
        WorkflowSpec.model_validate(wf)
    types = {entry["type"] for entry in catalog()}
    assert types == set(STEP_TYPES)
    assert all("properties" in entry["config_schema"] or entry["type"] in {"extract_entities", "structured_summary"}
               for entry in catalog())


def test_defaults_are_applied():
    step = spec({"id": "a", "type": "summarize"}).steps[0]
    assert step.input == "{{ previous.text }}" and step.name == "Summarize"
    assert step.config == {"length": "medium"}


@pytest.mark.parametrize("steps,match", [
    ([{"id": "a", "type": "translate"}], "unknown type 'translate'"),
    ([{"id": "a", "type": "summarize", "config": {"lenght": "short"}}], "invalid config"),
    ([{"id": "a", "type": "classify", "config": {"categories": ["only"]}}], "invalid config"),
    ([{"id": "a", "type": "generate", "config": {}}], "topic"),
    ([{"id": "a", "type": "summarize"}, {"id": "a", "type": "rewrite"}], "Duplicate step id"),
    ([{"id": "a", "type": "summarize", "input": "{{ steps.b.text }}"}, {"id": "b", "type": "summarize"}],
     "not an earlier step"),
    ([{"id": "a", "type": "summarize", "input": "{{ steps['a'].text }}"}], "not an earlier step"),
    ([{"id": "a", "type": "summarize", "input": "{{ secrets }}"}], "unknown variable"),
    ([{"id": "a", "type": "summarize", "input": "{{ input "}], "invalid template"),
    ([{"id": "a", "type": "summarize", "when": "input ==="}], "invalid expression"),
    ([{"id": "a", "type": "generate", "config": {"topic": "x", "key_points": "steps.zz.items"}}],
     "not an earlier step"),
    ([{"id": "a", "type": "prompt", "config": {"template_key": "content.rewrite",
                                               "params": {"style": "{{ nope }}"}}}], "unknown variable"),
    ([{"id": "Bad-Id", "type": "summarize"}], "string_pattern_mismatch|should match pattern"),
    ([], "at least 1"),
])
def test_invalid_definitions_are_rejected(steps, match):
    with pytest.raises(ValidationError, match=match):
        spec(*steps)


def test_too_many_steps():
    with pytest.raises(ValidationError, match="at most 12"):
        spec(*[{"id": f"s{i}", "type": "summarize"} for i in range(13)])


# --------------------------------------------------------------- execution ---
def test_steps_chain_through_previous_and_named_outputs(gateway):
    outcome = execute(spec(
        {"id": "notes", "type": "structured_summary", "input": "{{ input }}"},
        {"id": "short", "type": "rewrite", "config": {"style": "concise"}},
        {"id": "mail", "type": "generate", "input": "{{ steps.notes.tldr }}",
         "config": {"topic": "Recap: {{ steps.notes.title }}", "key_points": "steps.notes.action_items"}},
    ), TEXT, gateway)

    assert outcome.status == "completed" and outcome.error is None
    assert [r["status"] for r in outcome.step_results] == ["completed"] * 3
    notes, _, mail = outcome.step_results
    assert notes["output"]["action_items"] and notes["output"]["text"]
    assert mail["output"]["topic"].startswith("Recap: ")
    assert mail["output"]["key_points"] == notes["output"]["action_items"]
    assert outcome.final_output["step"] == "mail" and outcome.final_output["text"]
    assert all(r["duration_ms"] >= 0 and r["output_tokens"] > 0 for r in outcome.step_results)


def test_when_condition_skips_and_guarded_reference_works(gateway):
    outcome = execute(spec(
        {"id": "triage", "type": "classify", "input": "{{ input }}",
         "config": {"categories": ["pricing", "hiring"]}},
        {"id": "urgent", "type": "summarize", "input": "{{ input }}", "when": "steps.triage.urgency == 'high'"},
        {"id": "final", "type": "answer", "input": "{{ input }}",
         "config": {"question": "{{ 'Escalated: ' if steps.urgent is defined else '' }}What is the Q2 budget?"}},
    ), TEXT, gateway)

    assert [r["status"] for r in outcome.step_results] == ["completed", "skipped", "completed"]
    assert outcome.final_output["question"] == "What is the Q2 budget?"
    assert "$400,000" in outcome.final_output["answer"]


def test_failing_step_stops_run_and_marks_rest_not_run(gateway):
    outcome = execute(spec(
        {"id": "a", "type": "summarize", "input": "{{ input }}"},
        {"id": "b", "type": "rewrite", "input": "{{ steps.a.no_such_key }}"},
        {"id": "c", "type": "summarize"},
    ), TEXT, gateway)

    assert outcome.status == "failed" and "Step 'Rewrite' (b) failed" in outcome.error
    assert [r["status"] for r in outcome.step_results] == ["completed", "failed", "not_run"]
    assert "no_such_key" in outcome.step_results[1]["error"]
    assert outcome.final_output is None


def test_continue_on_error_keeps_going(gateway):
    outcome = execute(spec(
        {"id": "a", "type": "prompt", "continue_on_error": True,
         "config": {"template_key": "does.not.exist"}},
        {"id": "b", "type": "summarize", "input": "{{ input }}", "config": {"length": "short"}},
    ), TEXT, gateway)

    assert outcome.status == "completed"
    assert outcome.step_results[0]["status"] == "failed" and "not found" in outcome.step_results[0]["error"]
    assert outcome.final_output["step"] == "b"


def test_empty_input_fails_the_step(gateway):
    outcome = execute(spec({"id": "a", "type": "summarize", "input": "{{ input | trim }}"}), "   ", gateway)
    assert outcome.status == "failed" and "input is empty" in outcome.step_results[0]["error"]


def test_all_steps_skipped_is_a_failed_run(gateway):
    outcome = execute(spec({"id": "a", "type": "summarize", "when": "false"}), TEXT, gateway)
    assert outcome.status == "failed" and "No step produced an output" in outcome.error


def test_sandbox_blocks_unsafe_attribute_access(gateway):
    outcome = execute(spec({"id": "a", "type": "summarize",
                            "input": "{{ input.__class__.__mro__ }}"}), TEXT, gateway)
    assert outcome.status == "failed" and "unsafe" in outcome.step_results[0]["error"]


def test_prompt_and_extraction_steps(gateway):
    outcome = execute(spec(
        {"id": "fields", "type": "extract_fields", "input": "{{ input }}",
         "config": {"fields": [{"name": "budget", "type": "string", "description": "Q2 budget"},
                               {"name": "owner", "type": "string"}]}},
        {"id": "ents", "type": "extract_entities", "input": "{{ input }}"},
        {"id": "formal", "type": "prompt", "input": "{{ input }}",
         "config": {"template_key": "content.rewrite", "params": {"style": "formal"}}},
    ), TEXT, gateway)

    assert outcome.status == "completed", outcome.error
    fields, ents, formal = (r["output"] for r in outcome.step_results)
    assert "budget" in fields["values"] and "budget:" in fields["text"]
    assert "Anna Berg" in ents["entities"]["people"]
    assert formal["text"]
