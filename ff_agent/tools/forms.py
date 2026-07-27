"""JSON-schema → form-field description.

The Streamlit app generates its input forms from each tool's Pydantic schema,
which is what lets a new tool appear in the UI with no UI code. That mapping is
real logic and it broke in a way tests should have caught: Pydantic emits enums
by `$ref` into `$defs`, the app only looked for an inline `enum` key, so every
enum field fell through to a text input pre-filled with the string `"None"` —
which was then submitted and failed validation.

It lived in the Streamlit script, where importing it executes `main()` and so it
could not be unit tested. It lives here now, framework-agnostic and covered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class FieldKind(StrEnum):
    ENUM = "enum"
    BOOLEAN = "boolean"
    INTEGER = "integer"
    NUMBER = "number"
    ARRAY = "array"
    STRING = "string"


@dataclass
class FieldSpec:
    """How one tool parameter should be rendered and validated."""

    name: str
    kind: FieldKind
    label: str
    description: str | None = None
    required: bool = False
    default: Any = None
    options: list[str] = field(default_factory=list)
    minimum: float | None = None
    maximum: float | None = None

    @property
    def optional_enum(self) -> bool:
        """Whether the widget needs an explicit "leave unset" choice."""
        return self.kind is FieldKind.ENUM and not self.required


def resolve_ref(node: dict, root: dict) -> dict:
    """Follow a JSON-schema `$ref` into the document's `$defs`.

        >>> root = {"$defs": {"E": {"enum": ["A"]}}}
        >>> resolve_ref({"$ref": "#/$defs/E"}, root)
        {'enum': ['A']}
    """
    ref = node.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
        return node
    return root.get("$defs", {}).get(ref.rsplit("/", 1)[-1], node)


def enum_options(field_schema: dict, root: dict) -> list[str] | None:
    """Enum choices for a field — inline, behind a `$ref`, or inside an `anyOf`.

    Optional enums arrive as `anyOf: [{$ref}, {type: null}]`, which is why this
    has to look in three places rather than one.
    """
    resolved = resolve_ref(field_schema, root)
    if "enum" in resolved:
        return [str(v) for v in resolved["enum"]]

    for variant in field_schema.get("anyOf", []):
        candidate = resolve_ref(variant, root)
        if "enum" in candidate:
            return [str(v) for v in candidate["enum"]]
    return None


def field_type(field_schema: dict, root: dict) -> str:
    """The JSON-schema type, unwrapping the optional `anyOf[T, null]` form."""
    resolved = resolve_ref(field_schema, root)
    if declared := resolved.get("type"):
        return str(declared)

    for variant in field_schema.get("anyOf", []):
        candidate = resolve_ref(variant, root)
        variant_type = candidate.get("type")
        if variant_type and variant_type != "null":
            return str(variant_type)
    return "string"


def describe_field(name: str, field_schema: dict, root: dict, required: set[str]) -> FieldSpec:
    """Build the render description for one property."""
    options = enum_options(field_schema, root)
    kind = FieldKind.ENUM if options else FieldKind(field_type(field_schema, root))

    resolved = resolve_ref(field_schema, root)
    return FieldSpec(
        name=name,
        kind=kind,
        label=name.replace("_", " ").title(),
        description=field_schema.get("description") or resolved.get("description"),
        required=name in required,
        default=field_schema.get("default"),
        options=options or [],
        minimum=field_schema.get("minimum", resolved.get("minimum")),
        maximum=field_schema.get("maximum", resolved.get("maximum")),
    )


def describe_params(params_model: type) -> list[FieldSpec]:
    """Describe every parameter of a tool's params model, in declaration order."""
    schema = params_model.model_json_schema()
    required = set(schema.get("required", []))
    return [
        describe_field(name, field_schema, schema, required)
        for name, field_schema in schema.get("properties", {}).items()
    ]
