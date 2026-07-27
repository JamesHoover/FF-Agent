"""Form-generation tests.

The app builds its inputs from each tool's Pydantic schema, so this mapping is
load-bearing: get it wrong and a tool becomes unusable in the UI while every
other test still passes.

That is exactly what happened. Pydantic emits enums by `$ref` into `$defs`, the
app only looked for an inline `enum` key, so `Objective` rendered as a *text box*
pre-filled with the string `"None"` — which was submitted and rejected with a
ValidationError. The logic lived in the Streamlit script, where importing it
runs `main()`, so nothing could test it. These tests exist so that class of
break cannot recur silently for any tool.
"""

from __future__ import annotations

import pytest

from ff_agent.tools import registry
from ff_agent.tools.forms import (
    FieldKind,
    describe_field,
    describe_params,
    enum_options,
    field_type,
    resolve_ref,
)


class TestRefResolution:
    def test_follows_a_defs_ref(self):
        root = {"$defs": {"Objective": {"enum": ["EXPECTED"], "type": "string"}}}
        assert resolve_ref({"$ref": "#/$defs/Objective"}, root)["enum"] == ["EXPECTED"]

    def test_passes_through_a_plain_node(self):
        node = {"type": "integer"}
        assert resolve_ref(node, {}) == node

    def test_unresolvable_ref_returns_the_node(self):
        node = {"$ref": "#/$defs/Missing"}
        assert resolve_ref(node, {"$defs": {}}) == node

    def test_external_ref_is_left_alone(self):
        node = {"$ref": "https://example.com/schema.json"}
        assert resolve_ref(node, {}) == node


class TestEnumOptions:
    def test_inline_enum(self):
        assert enum_options({"enum": ["A", "B"]}, {}) == ["A", "B"]

    def test_enum_behind_a_ref(self):
        root = {"$defs": {"E": {"enum": ["A", "B"]}}}
        assert enum_options({"$ref": "#/$defs/E"}, root) == ["A", "B"]

    def test_optional_enum_in_anyof(self):
        """The shape that broke: `X | None` becomes anyOf[$ref, null]."""
        root = {"$defs": {"E": {"enum": ["A", "B"]}}}
        schema = {"anyOf": [{"$ref": "#/$defs/E"}, {"type": "null"}], "default": None}
        assert enum_options(schema, root) == ["A", "B"]

    def test_non_enum_returns_none(self):
        assert enum_options({"type": "integer"}, {}) is None


class TestFieldType:
    def test_plain_type(self):
        assert field_type({"type": "boolean"}, {}) == "boolean"

    def test_optional_type_unwraps_null(self):
        schema = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
        assert field_type(schema, {}) == "integer"

    def test_defaults_to_string(self):
        assert field_type({}, {}) == "string"


class TestDescribeField:
    def test_optional_enum_is_marked_optional(self):
        root = {"$defs": {"E": {"enum": ["A"]}}}
        schema = {"anyOf": [{"$ref": "#/$defs/E"}, {"type": "null"}], "default": None}
        spec = describe_field("objective", schema, root, required=set())
        assert spec.kind is FieldKind.ENUM
        assert spec.optional_enum is True

    def test_required_enum_needs_no_unset_choice(self):
        root = {"$defs": {"E": {"enum": ["A"]}}}
        spec = describe_field("horizon", {"$ref": "#/$defs/E"}, root, required={"horizon"})
        assert spec.required is True
        assert spec.optional_enum is False

    def test_label_is_humanized(self):
        spec = describe_field("include_questionable", {"type": "boolean"}, {}, set())
        assert spec.label == "Include Questionable"

    def test_bounds_are_carried_through(self):
        schema = {"type": "integer", "minimum": 1, "maximum": 25, "default": 6}
        spec = describe_field("limit", schema, {}, set())
        assert (spec.minimum, spec.maximum, spec.default) == (1, 25, 6)


class TestEveryRegisteredTool:
    """The real guard: no tool may produce a field the form cannot render."""

    @pytest.mark.parametrize("spec", registry.all(), ids=lambda s: s.name)
    def test_every_field_gets_a_known_kind(self, spec):
        for field in describe_params(spec.params_model):
            assert isinstance(field.kind, FieldKind)

    @pytest.mark.parametrize("spec", registry.all(), ids=lambda s: s.name)
    def test_no_enum_field_falls_through_to_a_text_box(self, spec):
        """The specific regression: an enum rendered as STRING becomes a text
        input pre-filled with "None", which then fails validation."""
        schema = spec.params_model.model_json_schema()
        for name, field_schema in schema.get("properties", {}).items():
            field = describe_field(name, field_schema, schema, set(schema.get("required", [])))
            if enum_options(field_schema, schema):
                assert field.kind is FieldKind.ENUM, (
                    f"{spec.name}.{name} is an enum but would render as {field.kind}"
                )

    @pytest.mark.parametrize("spec", registry.all(), ids=lambda s: s.name)
    def test_enum_fields_expose_their_options(self, spec):
        for field in describe_params(spec.params_model):
            if field.kind is FieldKind.ENUM:
                assert field.options, f"{spec.name}.{field.name} has no options"

    @pytest.mark.parametrize("spec", registry.all(), ids=lambda s: s.name)
    def test_optional_fields_default_to_none_not_the_string_none(self, spec):
        """A None default must stay None; `str(None)` == "None" is submittable."""
        for field in describe_params(spec.params_model):
            assert field.default != "None"


class TestKnownToolShapes:
    """Concrete assertions on the fields the user actually interacts with."""

    def test_lineup_objective_is_an_optional_enum(self):
        fields = {f.name: f for f in describe_params(registry.get("recommend_lineup").params_model)}
        objective = fields["objective"]
        assert objective.kind is FieldKind.ENUM
        assert objective.options == ["EXPECTED", "CEILING", "FLOOR"]
        assert objective.optional_enum is True

    def test_compare_horizon_is_an_enum(self):
        fields = {f.name: f for f in describe_params(registry.get("compare_players").params_model)}
        assert fields["horizon"].kind is FieldKind.ENUM
        assert "THIS_WEEK" in fields["horizon"].options

    def test_compare_players_is_an_array(self):
        fields = {f.name: f for f in describe_params(registry.get("compare_players").params_model)}
        assert fields["players"].kind is FieldKind.ARRAY
        assert fields["players"].required is True

    def test_waiver_position_is_an_optional_enum(self):
        model = registry.get("recommend_waivers").params_model
        fields = {f.name: f for f in describe_params(model)}
        assert fields["position"].kind is FieldKind.ENUM
        assert fields["position"].optional_enum is True

    def test_waiver_limit_carries_its_bounds(self):
        model = registry.get("recommend_waivers").params_model
        fields = {f.name: f for f in describe_params(model)}
        assert fields["limit"].kind is FieldKind.INTEGER
        assert fields["limit"].minimum == 1


class TestSubmittedValuesValidate:
    """End to end: what the form would submit must satisfy the params model."""

    @pytest.mark.parametrize("spec", registry.all(), ids=lambda s: s.name)
    def test_defaults_only_submission_validates(self, spec):
        """Leaving every optional field unset must be valid — that is what
        pressing "Run analysis" without touching anything does."""
        submitted = {}
        for field in describe_params(spec.params_model):
            if not field.required:
                continue
            submitted[field.name] = (
                [
                    "Player A",
                    "Player B",
                ]
                if field.kind is FieldKind.ARRAY
                else (field.options[0] if field.options else "x")
            )
        spec.params_model.model_validate(submitted)

    def test_choosing_an_enum_option_validates(self):
        model = registry.get("recommend_lineup").params_model
        for option in describe_params(model)[1].options:
            assert model.model_validate({"objective": option}).objective.value == option
