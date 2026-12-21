# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Argument schemas the server enforces for tools the client did not mark strict.

A client that sets `strict: true` asked for its schema to be enforced as is. A
server-side floor (`--tool-strict-level`) applies to clients that did not ask,
so a schema the grammar cannot express must not fail or distort their requests.
"""

import functools
import json
import re
from typing import Any
from urllib.parse import unquote

import xgrammar as xgr
from xgrammar.structural_tag import JSONSchemaFormat

from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.sampling_params import check_json_nesting

logger = init_logger(__name__)

# Keywords that restrict a value beyond its type, or say nothing about it.
# XGrammar enforces some of them differently from JSON Schema (a `pattern` must
# match the whole value), cuts a too long value short instead of letting the
# client report it, cannot build others, and can take seconds on a few.
_DROPPED_KEYWORDS = frozenset(
    {
        # strings
        "pattern",
        "format",
        "minLength",
        "maxLength",
        "contentEncoding",
        "contentMediaType",
        "contentSchema",
        # numbers
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        # arrays
        "minItems",
        "maxItems",
        "uniqueItems",
        "contains",
        "minContains",
        "maxContains",
        "unevaluatedItems",
        # objects
        "minProperties",
        "maxProperties",
        "propertyNames",
        "dependencies",
        "dependentRequired",
        "dependentSchemas",
        # conditions
        "if",
        "then",
        "else",
        "not",
        # annotations
        "title",
        "description",
        "default",
        "example",
        "examples",
        "$comment",
        "deprecated",
        "readOnly",
        "writeOnly",
    }
)
_SCHEMA_MAPS = frozenset({"properties", "$defs", "definitions"})
_SCHEMA_LISTS = frozenset({"anyOf", "oneOf", "allOf"})
# Keywords that do not constrain a value where they stand.
_META_KEYWORDS = frozenset({"$defs", "definitions", "$schema", "$id", "$anchor"})
_OBJECT_KEYWORDS = _META_KEYWORDS | {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "unevaluatedProperties",
}
_DEFINITION_REF = re.compile(r"#(/(\$defs|definitions)/[^/]+)?")
# "[18:13:15] /project/cpp/regex_converter.cc:94: ", in front of XGrammar's errors.
_LOG_PREFIX = re.compile(r"^\[[\d:]+\] \S+:\d+: ")
# Bounds the schema nodes visited, since inlined references can multiply them.
_MAX_VISITED_NODES = 100_000


class _SchemaTooLargeError(ValueError):
    pass


def relax_schema_to_keys(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a tool's `parameters` that pins its keys, not its values.

    Kept: declared and required property names, types, scalar `enum` / `const`
    values, unions, and references. Everything else about a value is left to the
    client. An object that takes keys the schema does not list stays open.

    The result accepts every object `schema` accepts, except those with keys
    that `schema` neither declares nor explicitly allows.
    """
    relaxed = _KeyRelaxer(schema).relax(schema, root=True)
    return relaxed if isinstance(relaxed, dict) and relaxed else {"type": "object"}


class _KeyRelaxer:
    def __init__(self, root: dict[str, Any]) -> None:
        self.root = root
        self.num_visited = 0
        # References being inlined, to stop at a recursive one.
        self.inlining: list[str] = []

    def relax(self, schema: Any, *, root: bool = False, branch: bool = False) -> Any:
        """Relax one schema: the `root`, a `branch` of a combinator, or a value's."""
        self.num_visited += 1
        if self.num_visited > _MAX_VISITED_NODES:
            raise _SchemaTooLargeError("The JSON schema is too large")
        if isinstance(schema, bool):
            return schema
        if not isinstance(schema, dict):
            # Not a schema, e.g. another language's serialized empty object.
            return {}

        out: dict[str, Any] = {}
        for key, value in schema.items():
            if key in _DROPPED_KEYWORDS:
                continue
            if key in _SCHEMA_MAPS and isinstance(value, dict):
                out[key] = {name: self.relax(child) for name, child in value.items()}
            elif key in _SCHEMA_LISTS and isinstance(value, list):
                out[key] = [self.relax(child, branch=True) for child in value]
            elif key in ("items", "additionalProperties", "unevaluatedProperties"):
                if isinstance(value, list):
                    # A tuple's positions need not all be present: allow any items.
                    continue
                out[key] = self.relax(value)
            else:
                out[key] = value
        if out.pop("prefixItems", None) is not None:
            out.pop("items", None)
        out.pop("additionalItems", None)
        if "array" in (out.get("type") or ()):
            # Behind a reference, XGrammar reads no `items` as "no items".
            out.setdefault("items", {})

        # The grammar allows one spelling of an object or array literal.
        enum = out.get("enum")
        if "enum" in out and (
            not isinstance(enum, list)
            or any(isinstance(value, (dict, list)) for value in enum)
        ):
            del out["enum"]
        if isinstance(out.get("const"), (dict, list)):
            del out["const"]

        self._relax_object(out, root=root, branch=branch)
        ref = out.get("$ref")
        if isinstance(ref, str) and not self._is_definition(ref):
            # XGrammar resolves few other references, and the path may be gone.
            del out["$ref"]
            out.setdefault("allOf", [])
            out["allOf"] = [*out["allOf"], self._inline(ref)]
        out = self._merge_all_of(out)
        return self._merge_union(out)

    @staticmethod
    def _relax_object(out: dict[str, Any], *, root: bool, branch: bool) -> None:
        # XGrammar reads an empty list as "no keys" when none are declared.
        if out.get("required") == []:
            del out["required"]
        # A property that is never valid is one the model must not write.
        properties = out.get("properties")
        if isinstance(properties, dict):
            out["properties"] = properties = {
                name: child for name, child in properties.items() if child is not False
            }
        if out.pop("patternProperties", None) or (
            out.get("additionalProperties") == {}
        ):
            out["additionalProperties"] = True
        if root:
            # Without declared properties: a tool without arguments.
            return
        # Nested objects without declared properties are free-form maps.
        if (
            properties == {}
            and out.get("additionalProperties") is not False
            and out.get("unevaluatedProperties") is not False
        ):
            del out["properties"]
        if (
            not branch
            and out.get("additionalProperties") is True
            and "properties" not in out
            and "type" not in out
        ):
            # Without a type this allows any value, not only objects.
            del out["additionalProperties"]

    def _is_definition(self, ref: str) -> bool:
        return (
            _DEFINITION_REF.fullmatch(ref) is not None
            and self._resolve(ref) is not None
        )

    def _resolve(self, ref: str) -> Any:
        if not ref.startswith("#"):
            return None
        node: Any = self.root
        for part in unquote(ref[1:]).split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdecimal() and int(part) < len(node):
                node = node[int(part)]
            else:
                return None
        return node

    def _inline(self, ref: str) -> Any:
        """The relaxed target of a reference, or `None` if it cannot be inlined."""
        target = self._resolve(ref)
        if target is None or ref in self.inlining:
            return None
        self.inlining.append(ref)
        try:
            return self._inline_ref(self.relax(target, branch=True))
        finally:
            self.inlining.pop()

    def _inline_ref(self, schema: Any) -> Any:
        """The target of a schema that is only a reference, else the schema."""
        if (
            isinstance(schema, dict)
            and isinstance(schema.get("$ref"), str)
            and not schema.keys() - _META_KEYWORDS - {"$ref"}
        ):
            return self._inline(schema["$ref"])
        return schema

    def _merge_all_of(self, out: dict[str, Any]) -> dict[str, Any]:
        """Fold `allOf`, and the keywords next to `$ref`, into one schema.

        XGrammar enforces one part of them only, or nothing.
        """
        parts = out.get("allOf")
        parts = list(parts) if isinstance(parts, list) else []
        base = {key: value for key, value in out.items() if key != "allOf"}
        if "$ref" in base and (parts or base.keys() - _META_KEYWORDS - {"$ref"}):
            parts.append({"$ref": base.pop("$ref")})
        parts = [part for part in parts if part is None or part not in (True, {})]
        if not parts or (parts == [None] and not base.keys() - _META_KEYWORDS):
            return base
        meta = {key: value for key, value in base.items() if key in _META_KEYWORDS}
        if len(parts) == 1 and base.keys() == meta.keys():
            return {**meta, **parts[0]} if isinstance(parts[0], dict) else out

        merged = dict(base)
        for part in map(self._inline_ref, parts):
            if not isinstance(part, dict):
                # Its keys are unknown.
                merged["additionalProperties"] = True
                continue
            for key, value in part.items():
                if key == "properties" and key in merged:
                    # Declaration order: some grammars take keys in order only.
                    merged[key] = {**merged[key], **value, **merged[key]}
                elif key == "required" and key in merged:
                    merged[key] = list(dict.fromkeys([*merged[key], *value]))
                elif key in ("anyOf", "oneOf") and merged.get(key, value) != value:
                    # One union is enough, but the other one's keys are valid.
                    merged["additionalProperties"] = True
                elif key not in _META_KEYWORDS:
                    # Of two conflicting constraints, one is enough: it accepts
                    # everything that both accept.
                    merged.setdefault(key, value)
        return merged

    def _merge_union(self, out: dict[str, Any]) -> dict[str, Any]:
        """Fold a union into the object keywords next to it.

        XGrammar enforces the union only, which often just lists `required` keys
        and so leaves the arguments free.
        """
        if not isinstance(out.get("properties"), dict) and not out.get(
            "additionalProperties"
        ):
            return out
        for keyword in ("anyOf", "oneOf"):
            if not isinstance(out.get(keyword), list):
                continue
            branches = [self._inline_ref(branch) for branch in out[keyword]]
            if "type" not in out and any(
                isinstance(branch, dict)
                and "object" not in branch.get("type", "object")
                for branch in branches
            ):
                # The value need not be an object.
                continue
            out = {key: value for key, value in out.items() if key != keyword}
            alternatives: dict[str, list[Any]] = {}
            for branch in branches:
                if not isinstance(branch, dict) or branch.keys() - _OBJECT_KEYWORDS:
                    # Not a plain object: any further key may be valid.
                    out["additionalProperties"] = True
                    continue
                if branch.get("additionalProperties") not in (None, False):
                    out["additionalProperties"] = True
                for name, child in branch.get("properties", {}).items():
                    known = alternatives.setdefault(name, [])
                    if child not in known:
                        known.append(child)
            if out.get("additionalProperties"):
                # A branch that does not declare a key allows any value for it.
                for name, known in alternatives.items():
                    if not all(
                        isinstance(branch, dict)
                        and name in branch.get("properties", {})
                        for branch in branches
                    ):
                        known[:] = [{}]
            properties = {
                name: known[0] if len(known) == 1 else {"anyOf": known}
                for name, known in alternatives.items()
            }
            if properties or "properties" in out:
                declared = out.get("properties", {})
                out["properties"] = {**declared, **properties, **declared}
        return out


@functools.lru_cache(maxsize=4096)
def _grammar_error(schema_json: str) -> str | None:
    """Why XGrammar cannot express a schema, or `None` if it can.

    Only converts the schema, which takes well under a millisecond for a normal
    tool; no vocabulary is involved.
    """
    try:
        check_json_nesting(schema_json)
        xgr.Grammar.from_structural_tag(
            xgr.StructuralTag(
                format=JSONSchemaFormat(json_schema=json.loads(schema_json))
            )
        )
    except (VLLMValidationError, RuntimeError, ValueError, TypeError) as e:
        message = (str(e).splitlines() or [type(e).__name__])[0]
        return _LOG_PREFIX.sub("", message)
    return None


def enforceable_schema(
    name: str, parameters: Any, *, keys_only: bool
) -> dict[str, Any] | None:
    """The schema a server-side floor enforces for one tool.

    Returns:
        `parameters`, or with `keys_only` its relaxed form, falling back to the
        relaxed form when XGrammar cannot express `parameters`. `None` when it
        can express neither, so the arguments must stay free.

    """
    if not isinstance(parameters, dict) or not parameters:
        return None
    try:
        # Reject deep nesting before anything recurses into the schema.
        check_json_nesting(parameters)
    except VLLMValidationError as e:
        logger.warning_once(
            "The arguments of tool %r are not constrained: %s", name, str(e)
        )
        return None
    error = None
    if not keys_only:
        error = _grammar_error(json.dumps(parameters))
        if error is None:
            return parameters
    try:
        relaxed = relax_schema_to_keys(parameters)
        relaxed_error = _grammar_error(json.dumps(relaxed))
    except _SchemaTooLargeError as e:
        relaxed, relaxed_error = {}, str(e)
    if relaxed_error is None:
        if error is not None:
            logger.warning_once(
                "Only the keys of tool %r's arguments are constrained, because "
                "XGrammar cannot build its schema: %s",
                name,
                error,
            )
        return relaxed
    logger.warning_once(
        "The arguments of tool %r are not constrained, because XGrammar cannot "
        "build its schema: %s",
        name,
        relaxed_error,
    )
    return None
