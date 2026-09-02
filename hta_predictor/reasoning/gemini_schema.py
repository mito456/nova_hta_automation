"""Pydantic JSON Schema -> Gemini `response_schema` compatibility layer.

The installed `google-generativeai` 0.8.x marshals `response_schema` into
`google.ai.generativelanguage.Schema` (an OpenAPI 3.0 subset). That proto:

* has no `default` field  -> passing a Pydantic model or its raw
  `model_json_schema()` raises `ValueError: Unknown field for Schema: default`
  for any `Optional[...] = None` field;
* does not resolve `$ref` / `$defs`;
* does not understand `anyOf`;
* rejects `title`, `additionalProperties`, `$schema`.

`to_gemini_schema()` converts `Model.model_json_schema()` into a plain dict that
`Schema` accepts, **without changing the semantic contract**: `$ref`/`$defs` are
inlined, `anyOf: [T, null]` collapses to `T` + `nullable: true`, unsupported
keys are dropped, and `required` + `enum` are preserved exactly.

Supported `Schema` keys (0.8.x): type, format, description, nullable, enum,
items, properties, required, min_items / max_items.
"""

from __future__ import annotations

from typing import Any

# Keys google.ai.generativelanguage.Schema understands (JSON-Schema spelling).
_ALLOWED_KEYS = {
    "type",
    "format",
    "description",
    "nullable",
    "enum",
    "items",
    "properties",
    "required",
    "minItems",
    "maxItems",
}
# Keys we deliberately strip (present in Pydantic output, rejected by Schema).
_DROP_KEYS = {"title", "default", "additionalProperties", "$schema", "$id", "$defs", "$ref"}


def _resolve_refs(node: Any, defs: dict[str, Any]) -> Any:
    """Inline every {"$ref": "#/$defs/X"} against `defs` (contract is acyclic)."""
    if isinstance(node, dict):
        if "$ref" in node:
            ref = node["$ref"]
            name = ref.split("/")[-1]
            if name not in defs:
                raise KeyError(f"Cannot resolve schema $ref {ref!r}")
            resolved = _resolve_refs(defs[name], defs)
            # Merge any sibling keys (e.g. an inline `default` next to a $ref).
            extra = {k: _resolve_refs(v, defs) for k, v in node.items() if k != "$ref"}
            merged = {**resolved, **extra} if isinstance(resolved, dict) else resolved
            return merged
        return {k: _resolve_refs(v, defs) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve_refs(v, defs) for v in node]
    return node


def _collapse_nullable(node: dict[str, Any]) -> dict[str, Any]:
    """{"anyOf": [{"type": "string"}, {"type": "null"}]} -> {"type": "string", "nullable": true}."""
    variants = node["anyOf"]
    non_null = [v for v in variants if not (isinstance(v, dict) and v.get("type") == "null")]
    has_null = any(isinstance(v, dict) and v.get("type") == "null" for v in variants)
    rest = {k: v for k, v in node.items() if k != "anyOf"}
    if len(non_null) == 1 and isinstance(non_null[0], dict):
        merged = {**non_null[0], **rest}
        if has_null:
            merged["nullable"] = True
        return merged
    # Fall back: keep the first concrete variant, mark nullable. Never happens for
    # the current LLMReasoningPayload contract, but keep it total.
    merged = {**(non_null[0] if non_null else {}), **rest}
    if has_null:
        merged["nullable"] = True
    return merged


def _clean(node: Any) -> Any:
    if isinstance(node, dict):
        if "anyOf" in node:
            node = _collapse_nullable(node)
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _DROP_KEYS:
                continue
            if key == "properties":
                # property names are arbitrary -> keep every child, clean its schema
                out[key] = {name: _clean(sub) for name, sub in value.items()}
            elif key == "required":
                out[key] = list(value)
            elif key in _ALLOWED_KEYS:
                out[key] = _clean(value)
            # anything else (unknown JSON-Schema construct) is dropped on purpose
        return out
    if isinstance(node, list):
        return [_clean(v) for v in node]
    return node


def to_gemini_schema(model: type) -> dict[str, Any]:
    """Return a `google.ai.generativelanguage.Schema`-compatible dict for `model`.

    `model` is a pydantic `BaseModel` subclass. The returned dict inlines all
    `$defs`, preserves every `required` list and every `enum`, and contains only
    keys the Gemini SDK accepts.
    """
    raw = model.model_json_schema()
    defs = raw.get("$defs", {})
    inlined = _resolve_refs({k: v for k, v in raw.items() if k != "$defs"}, defs)
    cleaned = _clean(inlined)
    if not isinstance(cleaned, dict) or cleaned.get("type") != "object":
        raise ValueError(f"{model.__name__} did not convert to an object schema")
    return cleaned
