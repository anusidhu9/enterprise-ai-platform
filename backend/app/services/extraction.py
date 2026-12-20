"""Information extraction: entities, user-defined fields and classification."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, create_model
from sqlalchemy.orm import Session

from app.db.models import AIResult
from app.llm.base import LLMResponse
from app.llm.gateway import LLMGateway
from app.llm.schema_utils import strict_schema
from app.schemas.ai_outputs import Classification, EntityExtraction
from app.services.history import record_result

FIELD_TYPES: dict[str, Any] = {
    "string": str | None,
    "date": str | None,
    "number": float | None,
    "boolean": bool | None,
    "list": list[str] | None,
}


def extract_entities(db: Session, gateway: LLMGateway, text: str) -> tuple[AIResult, LLMResponse]:
    parsed, response = gateway.run_template(
        "extraction.entities", {"text": text}, feature="extraction", operation="entities",
        output_model=EntityExtraction,
    )
    data = parsed.model_dump()
    return record_result(db, "extraction", "Entity extraction", text, data), response


def custom_model(fields: list[dict[str, Any]]) -> type[BaseModel]:
    """Pydantic model for user-defined fields; every field may be null (not found)."""
    definitions = {f["name"]: (FIELD_TYPES[f.get("type", "string")], ...) for f in fields}
    return create_model("CustomExtraction", **definitions)  # type: ignore[call-overload]


def custom_values(gateway: LLMGateway, text: str, fields: list[dict[str, Any]], *,
                  feature: str = "extraction",
                  operation: str = "custom") -> tuple[dict[str, Any], LLMResponse]:
    """Run custom-field extraction without saving a history entry."""
    parsed, response = gateway.run_template(
        "extraction.custom", {"text": text, "fields": fields}, feature=feature,
        operation=operation, output_model=custom_model(fields), schema_name="custom_extraction",
    )
    return parsed.model_dump(), response


def extract_custom(db: Session, gateway: LLMGateway, text: str,
                   fields: list[dict[str, Any]]) -> tuple[AIResult, LLMResponse]:
    data, response = custom_values(gateway, text, fields)
    found = sum(v not in (None, [], "") for v in data.values())
    title = f"Custom extraction ({found}/{len(fields)} fields found)"
    return record_result(db, "extraction", title, text, {"fields": fields, "values": data}), response


def classify_text(gateway: LLMGateway, text: str, categories: list[str], *,
                  feature: str = "extraction",
                  operation: str = "classify") -> tuple[dict[str, Any], LLMResponse]:
    """Classify into one of ``categories`` without saving a history entry."""
    schema = strict_schema(Classification)
    schema["properties"]["category"] = {"type": "string", "enum": categories}
    parsed, response = gateway.run_template(
        "extraction.classify", {"text": text, "categories": categories}, feature=feature,
        operation=operation, output_model=Classification, json_schema=schema,
        schema_name="classification",
    )
    data = parsed.model_dump()
    data["confidence"] = round(min(max(float(data["confidence"]), 0.0), 1.0), 3)
    if data["category"] not in categories:  # defensive: providers without schema enforcement
        data["category"] = _closest(data["category"], categories)
    return data, response


def classify(db: Session, gateway: LLMGateway, text: str,
             categories: list[str]) -> tuple[AIResult, LLMResponse]:
    data, response = classify_text(gateway, text, categories)
    title = f"Classified as '{data['category']}'"
    return record_result(db, "classification", title, text, {**data, "categories": categories}), response


def _closest(value: str, options: list[str]) -> str:
    lower = value.lower()
    return next((o for o in options if o.lower() == lower or o.lower() in lower), options[0])
