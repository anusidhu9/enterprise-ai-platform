from sqlalchemy import func, select

from app.db.database import Base, get_engine, session_factory
from app.db.models import Conversation, LLMUsage, Message, Workflow, WorkflowRun


def _session():
    from app.db import models  # noqa: F401

    Base.metadata.create_all(get_engine())
    return session_factory()()


def test_conversation_messages_cascade_delete():
    db = _session()
    conv = Conversation(title="Test")
    conv.messages.append(Message(role="user", content="hi"))
    conv.messages.append(Message(role="assistant", content="hello"))
    db.add(conv)
    db.commit()
    assert db.scalar(select(func.count(Message.id))) == 2

    db.delete(conv)
    db.commit()
    assert db.scalar(select(func.count(Message.id))) == 0


def test_json_columns_round_trip():
    db = _session()
    wf = Workflow(name="wf", steps=[{"id": "a", "type": "summarize", "config": {"length": "short"}}])
    db.add(wf)
    db.commit()
    run = WorkflowRun(workflow_id=wf.id, status="completed", step_results=[{"step": "a", "output": {"k": [1, 2]}}])
    db.add(run)
    db.commit()
    db.expire_all()
    loaded = db.get(WorkflowRun, run.id)
    assert loaded.step_results[0]["output"]["k"] == [1, 2]
    assert loaded.workflow.steps[0]["config"]["length"] == "short"


def test_usage_rows_aggregate():
    db = _session()
    db.add_all([
        LLMUsage(provider="mock", model="m", feature="assistant", operation="chat",
                 input_tokens=10, output_tokens=5, latency_ms=12.0),
        LLMUsage(provider="mock", model="m", feature="assistant", operation="chat",
                 input_tokens=20, output_tokens=15, latency_ms=8.0, success=False, error="boom"),
    ])
    db.commit()
    total = db.scalar(select(func.sum(LLMUsage.input_tokens + LLMUsage.output_tokens)))
    failures = db.scalar(select(func.count()).where(LLMUsage.success.is_(False)))
    assert total == 50
    assert failures == 1
