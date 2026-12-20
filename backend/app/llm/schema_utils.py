"""Convert Pydantic models to strict JSON schemas for structured outputs.

Claude's structured outputs require every object to declare
``additionalProperties: false`` and list all properties as ``required``.
Pydantic's generated schema uses ``$ref``/``$defs`` and adds titles/defaults;
this helper inlines references and normalises the schema.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel

_DROP_KEYS = {"title", "default", "examples", "description"}


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})
    return _normalise(raw, defs)


def strict_object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    """Build a strict object schema from a ``{name: schema}`` mapping."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _normalise(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        if "$ref" in node:
            ref_name = node["$ref"].split("/")[-1]
            return _normalise(copy.deepcopy(defs[ref_name]), defs)
        out = {}
        for key, value in node.items():
            if key in _DROP_KEYS:
                continue
            if key == "properties" and isinstance(value, dict):
                # Keys here are field names, not schema keywords: a field called
                # "title" or "description" must survive.
                out[key] = {name: _normalise(sub, defs) for name, sub in value.items()}
            else:
                out[key] = _normalise(value, defs)
        if out.get("type") == "object" and "properties" in out:
            out["required"] = list(out["properties"])
            out["additionalProperties"] = False
        return out
    if isinstance(node, list):
        return [_normalise(v, defs) for v in node]
    return node
