import pytest
from sqlalchemy import select

from app.core.exceptions import NotFoundError, ValidationFailedError
from app.db.models import PromptTemplate
from app.prompts.library import BUILTIN_PROMPTS
from app.prompts.models import PromptParameter, PromptSpec, template_variables
from app.prompts.registry import get_template, render_strings, render_template, validate_params

SAMPLE_PARAMS = {
    "message": "Hello",
    "text": "Acme Corp signed the contract on 12 March 2026 for $40,000.",
    "topic": "Q3 roadmap",
    "question": "Who signed?",
    "fields": [{"name": "vendor", "type": "string", "description": "Supplier name"}],
    "categories": ["billing", "support"],
    "stats_json": "{\"rows\": 10}",
}


def test_builtin_keys_unique():
    keys = [p.key for p in BUILTIN_PROMPTS]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("spec", BUILTIN_PROMPTS, ids=lambda s: s.key)
def test_every_builtin_renders(spec: PromptSpec):
    rendered = render_strings(spec.system_prompt, spec.user_prompt, spec.parameters,
                              dict(SAMPLE_PARAMS), spec.key)
    assert rendered.user
    assert "{{" not in rendered.user and "{%" not in rendered.system


def test_template_variables_excludes_loop_vars():
    tpl = "{% for f in fields %}{{ f.name }}{% endfor %}{% if note %}{{ note }}{% endif %}"
    assert template_variables(tpl) == {"fields", "note"}


def test_undeclared_variable_rejected():
    with pytest.raises(ValueError, match="undeclared"):
        PromptSpec(key="x", name="x", category="c", user_prompt="{{ missing }}")


def test_enum_requires_options():
    with pytest.raises(ValueError):
        PromptParameter(name="tone", type="enum")


def test_validate_params_defaults_coercion_and_errors():
    defs = [
        PromptParameter(name="n", type="integer"),
        PromptParameter(name="flag", type="boolean", required=False),
        PromptParameter(name="items", type="list"),
        PromptParameter(name="tone", type="enum", options=["a", "b"], default="a"),
    ]
    clean = validate_params(defs, {"n": "3", "flag": "yes", "items": "x\n\ny\n", "extra": 1})
    assert clean == {"n": 3, "flag": True, "items": ["x", "y"], "tone": "a", "extra": 1}

    with pytest.raises(ValidationFailedError) as exc:
        validate_params(defs, {"n": "abc", "tone": "zzz"})
    errors = exc.value.details["errors"]
    assert any("'n'" in e for e in errors)
    assert any("'items' is required" in e for e in errors)
    assert any("'tone' must be one of" in e for e in errors)


def test_sandbox_blocks_unsafe_attribute_access():
    defs = [PromptParameter(name="x")]
    with pytest.raises(ValidationFailedError, match="rendering failed"):
        render_strings("", "{{ x.__class__.__mro__ }}", defs, {"x": "a"})


def test_strict_undefined_fails_loudly():
    with pytest.raises(ValidationFailedError):
        render_strings("", "{{ x.nope }}", [PromptParameter(name="x", type="list")], {"x": [1]})


def test_seed_is_idempotent_and_versions_changes(db_session):
    from app.db.seed import seed_prompts

    count = db_session.scalar(select(PromptTemplate).where(PromptTemplate.key == "content.rewrite"))
    assert count is not None and count.version == 1
    assert seed_prompts(db_session) == 0  # already seeded by init_db

    count.user_prompt = "stale"
    db_session.commit()
    seed_prompts(db_session)
    db_session.refresh(count)
    assert count.version == 2 and count.user_prompt != "stale"


def test_render_from_database(db_session):
    tpl = get_template(db_session, "documents.qa")
    rendered = render_template(tpl, {"text": "The fee is $10.", "question": "What is the fee?"})
    assert "<document>" in rendered.user and "What is the fee?" in rendered.user

    with pytest.raises(NotFoundError):
        get_template(db_session, "nope")
