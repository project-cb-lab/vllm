# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling parser: typed content blocks parsed by a single state machine.

Inkling output format (every marker is a dedicated special token)::

    <|message_model|><|content_thinking|>...reasoning...<|end_message|>
    <|message_model|><|content_text|>...visible text...<|end_message|>
    <|message_model|><|content_invoke_tool_json|>
        {"name":"get_weather","args":{"city":"SF"}}<|end_message|>

Blocks are self-describing and may repeat in any order; sampling may
also end a block with the standalone `<|content_model_end_sampling|>`
token. The tool-call payload is a single JSON object whose `name` is
extracted by the engine's name-from-args path and whose `args` object
is carved out of the wrapper by `_inkling_arg_converter`.

Note the terminal *labels*: `THINK_START`/`THINK_END` are what the
engine keys its reasoning plumbing on (`is_reasoning_end`,
`count_reasoning_tokens`, initial-state seeding), so `<|end_message|>`
is labelled `THINK_END` here even though it ends every block kind —
the transition table, not the label, carries the semantics.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

from xgrammar import StructuralTag
from xgrammar.structural_tag import (
    AnyTextFormat,
    Format,
    SequenceFormat,
    StarFormat,
    TokenFormat,
)

from vllm.entrypoints.generate.base.protocol import ExtractedToolCallInformation
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.abstract_parser import structured_outputs_to_format
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine, ToolCallSlot
from vllm.parser.engine.parser_engine_config import (
    ArgValueExtender,
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.utils import extract_json_member_object
from vllm.renderers.inkling_encoding import (
    AUDIO_END,
    CONTENT_AUDIO_INPUT,
    CONTENT_IMAGE,
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_TOOL_ERROR,
    CONTENT_XML,
    END_MESSAGE,
    END_OF_TEXT,
    MESSAGE_MODEL,
    MESSAGE_SYSTEM,
    MESSAGE_TOOL,
    MESSAGE_USER,
    continuation_prefix,
)
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.token_buffer import rfind_tokens

if TYPE_CHECKING:
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

INKLING_SPECIAL_TOKENS = (
    MESSAGE_MODEL,
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_TOOL_ERROR,
    CONTENT_MODEL_END_SAMPLING,
    END_MESSAGE,
)

# Every framing token; free text in a grammar never contains one.
INKLING_CONTROL_TOKENS = (
    END_OF_TEXT,
    MESSAGE_USER,
    MESSAGE_SYSTEM,
    MESSAGE_TOOL,
    CONTENT_IMAGE,
    CONTENT_XML,
    CONTENT_AUDIO_INPUT,
    AUDIO_END,
    *INKLING_SPECIAL_TOKENS,
)


def _inkling_arg_converter(raw_args: str, partial: bool) -> str:
    """Carve the `args` object out of the tool-call JSON wrapper.

    Why a converter at all: the engine's `tool_args_json` machinery
    treats the *entire* TOOL_ARGS text as the tool arguments, but Inkling's
    payload is the `{"name":...,"args":{...}}` wrapper — without a
    converter, `_compute_arg_delta` streams the wrapper verbatim into
    the OpenAI `arguments` field (`converter is None -> raw delta`,
    unconditionally; `stream_arg_deltas=False` does not stop it).
    `extract_json_member_object` returns a prefix-stable verbatim
    substring, which the engine's argument-delta diffing requires.
    """
    span = extract_json_member_object(raw_args, "args")
    if span is None:
        # No args value yet (streaming) or none at all (treat as empty).
        return "" if partial else "{}"
    return span


def _inkling_arg_value_extender(raw_args: str) -> ArgValueExtender | None:
    """Extend the open trailing value of the `args` object until it closes.

    `_inkling_arg_converter` returns a verbatim span of `raw_args`, so while
    the last member value is open every delta appends to the converted JSON
    as is: a string streams it, other values are held by the engine without
    re-running the converter. Returns None before the value starts, so the
    converter decides whether a string value may stream.
    """
    scan = _InklingArgScan()
    scan.feed(raw_args)
    return scan.extender()


def _open_value_extender(depth: int, in_string: bool, escape: bool) -> ArgValueExtender:
    is_string = in_string and depth == 1

    def extend(delta: str) -> str | None:
        nonlocal depth, in_string, escape
        for ch in delta:
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                    if is_string:
                        return None
            elif ch == '"':
                in_string = True
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
                if depth <= 1:
                    return None
            elif depth == 1 and ch in ", \t\r\n":
                return None
        return delta

    return extend


class _InklingArgScan:
    """Scan a tool call's `{"name":...,"args":{...}}` text as it grows, for
    what `extract_json_member_object`, the value extender and
    `ParserEngine._safe_arg_prefix` would derive by rescanning all of it."""

    def __init__(self) -> None:
        self.parts_seen = self.pos = self.depth = self.obj_depth = 0
        self.value_start = self.end = self.last_colon = -1
        self.in_string = self.escape = self.after_colon = False
        self.error = self.in_value = False
        self.str_parts: list[str] | None = None  # open depth-1 string
        self.last_string: str | None = None
        self.last_key: str | None = None
        self.pending_key: str | None = None
        self.last_char = ""
        self.last_span: str | None = None

    def feed(self, text: str) -> None:
        for ch in text:
            i = self.pos
            self.pos += 1
            if self.error or self.end >= 0:
                continue
            in_args = self.value_start >= 0
            if not in_args and self.after_colon:
                if ch in " \t\r\n":
                    continue
                if ch != "{":
                    self.error = True
                    continue
                self.value_start, self.depth, in_args = i, 0, True
            if self.escape:
                self.escape = False
            elif self.in_string:
                if ch == "\\":
                    self.escape = True
                elif ch == '"':
                    self.in_string = False
                    if self.str_parts is not None:
                        closed = "".join(self.str_parts)
                        self.str_parts = None
                        if in_args:
                            self.pending_key = closed
                        else:
                            self.last_string = closed
                    continue
            elif ch == '"':
                self.in_string = True
                self.str_parts = [] if self.depth == 1 else None
                continue
            elif ch in "{[":
                self.depth += 1
                self.obj_depth += ch == "{" and in_args
            elif ch in "}]":
                self.depth -= 1
                if ch == "}" and in_args:
                    self.obj_depth -= 1
                    if self.obj_depth == 0:
                        self.end = i + 1
            elif self.depth == 1 and ch in ":,":
                if not in_args:
                    self.after_colon = ch == ":" and self.last_string == "args"
                else:
                    self.in_value = ch == ":"
                    if self.in_value:
                        self.last_colon = i - self.value_start
                        self.last_key, self.pending_key = self.pending_key, None
            if self.str_parts is not None:
                self.str_parts.append(ch)
            if in_args:
                self.last_char = ch

    def span(self, raw: str) -> str | None:
        """`extract_json_member_object(raw, "args")` for the text fed so far."""
        if self.error:
            raise ValueError("member 'args' must be a JSON object")
        if self.value_start < 0:
            return None
        stop = self.end if self.end >= 0 else self.pos
        span = self.last_span
        if span is None or len(span) != stop - self.value_start:
            span = self.last_span = raw[self.value_start : stop]
        return span

    def extender(self) -> ArgValueExtender | None:
        if self.error:
            raise ValueError("member 'args' must be a JSON object")
        if (
            self.value_start < 0
            or self.depth < 1
            or not self.in_value
            or self.last_char in ": \t\r\n"
        ):
            return None
        return _open_value_extender(self.depth, self.in_string, self.escape)


@functools.cache
def inkling_config() -> ParserEngineConfig:
    terminals = {
        "MSG_MODEL": MESSAGE_MODEL,
        "TEXT_START": CONTENT_TEXT,
        "THINK_START": CONTENT_THINKING,
        "THINK_END": END_MESSAGE,
        "END_SAMPLING": CONTENT_MODEL_END_SAMPLING,
        "TOOL_START": CONTENT_INVOKE_TOOL_JSON,
        "TOOL_TEXT": CONTENT_INVOKE_TOOL_TEXT,
        "TOOL_ERROR": CONTENT_TOOL_ERROR,
    }
    transitions: dict[tuple[ParserState, str], Transition] = {
        # ── Between blocks / inside a text block ──────────────────────
        (ParserState.CONTENT, "MSG_MODEL"): Transition(
            ParserState.MESSAGE_HEADER,
            (),
        ),
        # Opening a block that renders as visible content proves no reasoning
        # is still open. Confirming that here is what lets DelegatingParser
        # hand the following blocks to the tool pass: the reasoning pass only
        # leaves its reasoning phase on an explicit reasoning-end event, and a
        # response with no thinking block never emits one otherwise.
        (ParserState.CONTENT, "TEXT_START"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        (ParserState.CONTENT, "THINK_START"): Transition(
            ParserState.REASONING,
            (EventType.REASONING_START,),
        ),
        # A tool block confirms the same boundary, and is the one opener that
        # can start a turn with no visible block ahead of it.
        (ParserState.CONTENT, "TOOL_START"): Transition(
            ParserState.TOOL_ARGS,
            (EventType.REASONING_END, EventType.TOOL_CALL_START),
        ),
        # Raw / error tool blocks render as visible text.
        (ParserState.CONTENT, "TOOL_TEXT"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        (ParserState.CONTENT, "TOOL_ERROR"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        # The optional function name between the model-role and content-kind
        # markers is metadata, not visible assistant content.
        (ParserState.MESSAGE_HEADER, "MSG_MODEL"): Transition(
            ParserState.MESSAGE_HEADER,
            (),
        ),
        (ParserState.MESSAGE_HEADER, "TEXT_START"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        (ParserState.MESSAGE_HEADER, "THINK_START"): Transition(
            ParserState.REASONING,
            (EventType.REASONING_START,),
        ),
        (ParserState.MESSAGE_HEADER, "TOOL_START"): Transition(
            ParserState.TOOL_ARGS,
            (EventType.REASONING_END, EventType.TOOL_CALL_START),
        ),
        (ParserState.MESSAGE_HEADER, "TOOL_TEXT"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        (ParserState.MESSAGE_HEADER, "TOOL_ERROR"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        # ── Inside a thinking block ───────────────────────────────────
        (ParserState.REASONING, "THINK_START"): Transition(
            ParserState.REASONING,
            (),
        ),
        # Defensive: tool call opening while a thinking block is still
        # unclosed.
        (ParserState.REASONING, "TOOL_START"): Transition(
            ParserState.TOOL_ARGS,
            (EventType.REASONING_END, EventType.TOOL_CALL_START),
        ),
    }
    # A closed tool block returns to CONTENT (Inkling has no section wrapper;
    # blocks of any kind may follow), which also keeps the block-kind
    # and role tokens out of the engine's tool-terminal set so the
    # skip_tool_parsing reasoning pass still classifies reasoning.
    # In a reasoning block, THINK_END defers REASONING_END to the next block
    # opener so the function-name header is not emitted as content.
    for end in ("THINK_END", "END_SAMPLING"):
        transitions[(ParserState.CONTENT, end)] = Transition(
            ParserState.CONTENT,
            (),
        )
        transitions[(ParserState.REASONING, end)] = Transition(
            ParserState.CONTENT,
            () if end == "THINK_END" else (EventType.REASONING_END,),
        )
        transitions[(ParserState.TOOL_ARGS, end)] = Transition(
            ParserState.CONTENT,
            (EventType.TOOL_CALL_END,),
        )
        transitions[(ParserState.MESSAGE_HEADER, end)] = Transition(
            ParserState.CONTENT,
            (EventType.TEXT_CHUNK,),
        )

    return ParserEngineConfig(
        name="inkling",
        # Normal generation continues after a prompt-prefilled
        # `<|message_model|>`. Non-streaming parsing receives only the generated
        # suffix, so begin in the corresponding message-header state as well.
        initial_state=ParserState.MESSAGE_HEADER,
        wait_for_reasoning=True,
        terminals=terminals,
        # Inkling content-kind markers are the grammar. When the engine is
        # used through DelegatingParser, the reasoning pass can hand the tool
        # pass reconstructed text whose token-id slice no longer contains the
        # content-kind marker that starts the tool block, so keep Inkling on
        # the text grammar instead of token-id-only terminal matching.
        token_id_terminals={},
        transitions=transitions,
        arg_converter=_inkling_arg_converter,
        arg_value_extender=_inkling_arg_value_extender,
        stream_arg_deltas=True,
        tool_args_json=True,
        strip_trailing_reasoning_whitespace=True,
        drop_whitespace_only_content_before_tools=True,
        strip_content_whitespace_with_tools=False,
        validate_tool_names=False,
    )


class InklingParser(ParserEngine):
    CONFIG_NAME = "inkling"

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        kwargs.setdefault("parser_engine_config", inkling_config())
        super().__init__(tokenizer, tools, **kwargs)
        # Inkling2 spells <|content_xml|> natively and has no audio tokens.
        # Its prompts end between messages: the model opens its own turn.
        vocab = self.vocab
        self._is_inkling2 = CONTENT_XML in vocab and CONTENT_AUDIO_INPUT not in vocab

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        """Frame an Inkling2 JSON response format with the block grammar.

        As in the reference, any number of free thinking blocks precede the
        final text block, whose payload alone must match the JSON constraint;
        the API then returns that payload as the content.
        """
        request = super().adjust_request(request)
        if not self._is_inkling2:
            return request
        structured_outputs = request.extract_structured_outputs()
        if structured_outputs is None or (
            structured_outputs.json is None and not structured_outputs.json_object
        ):
            return request
        if request.tools and request.tool_choice not in ("auto", "none", None):
            # TODO: constrain required and named tool choices to tool calls.
            return request
        json_format = structured_outputs_to_format(structured_outputs)

        vocab = self.vocab
        model, text, thinking, end = (
            TokenFormat(token=vocab[token])
            for token in (MESSAGE_MODEL, CONTENT_TEXT, CONTENT_THINKING, END_MESSAGE)
        )
        prefix = None
        if isinstance(request, ChatCompletionRequest) and (
            request.continue_final_message and request.messages
        ):
            prefix = continuation_prefix(request.messages[-1])
        if prefix:
            raise ValueError(
                "Inkling JSON response formats cannot continue a nonempty "
                "assistant message."
            )
        output_format: Format
        if prefix is None:
            excludes = [token for token in INKLING_CONTROL_TOKENS if token in vocab]
            thinking_block = SequenceFormat(
                elements=[model, thinking, AnyTextFormat(excludes=excludes), end]
            )
            output_format = SequenceFormat(
                elements=[
                    StarFormat(content=thinking_block),
                    model,
                    text,
                    json_format,
                    end,
                ]
            )
        else:
            output_format = SequenceFormat(elements=[json_format, end])
        tag = StructuralTag(format=output_format)
        grammar = StructuredOutputsParams(structural_tag=json.dumps(tag.model_dump()))
        if isinstance(request, ChatCompletionRequest):
            request.structured_outputs = grammar
            request.response_format = None
        else:
            request._parser_structured_outputs = grammar
        request._grammar_from_parser = True
        return request

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        """Seed the initial parsing state from the prompt tail.

        Mirrors the Rust parser's `initialize()`: scanning the prompt
        backwards, the last relevant special token decides whether generation
        continues inside a thinking block, a text block, a model message
        header, or between blocks.
        """
        vocab = self.vocab
        thinking_id = vocab.get(CONTENT_THINKING)
        text_id = vocab.get(CONTENT_TEXT)
        model_id = vocab.get(MESSAGE_MODEL)
        special_ids = {vocab[text] for text in INKLING_SPECIAL_TOKENS if text in vocab}
        for token_id in reversed(prompt_token_ids):
            if token_id == thinking_id:
                self._engine.reset(initial_state=ParserState.REASONING)
                self._streaming_initialized = True
                return
            if token_id == text_id:
                self._engine.reset(initial_state=ParserState.CONTENT)
                self._streaming_initialized = True
                return
            if token_id == model_id:
                self._engine.reset(initial_state=ParserState.MESSAGE_HEADER)
                self._streaming_initialized = True
                return
            if token_id in special_ids:
                break

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        if self._is_inkling2:
            return self._inkling2_is_reasoning_end(input_ids)
        vocab = self.vocab
        reasoning_ids = {vocab.get(CONTENT_THINKING), vocab.get(MESSAGE_MODEL)}
        ended_ids = {vocab.get(CONTENT_TEXT), vocab.get(CONTENT_MODEL_END_SAMPLING)}
        i = rfind_tokens(input_ids, reasoning_ids | ended_ids)
        return i >= 0 and input_ids[i] in ended_ids

    def _inkling2_is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        """Whether the latest block is a text block of a model message.

        A prompt that ends between messages has not ended reasoning: the
        model may open a thinking block.
        """
        vocab = self.vocab
        text_id = vocab[CONTENT_TEXT]
        block_ids = {
            text_id,
            vocab[CONTENT_THINKING],
            vocab[CONTENT_MODEL_END_SAMPLING],
        }
        role_ids = {
            vocab[token]
            for token in (MESSAGE_MODEL, MESSAGE_USER, MESSAGE_SYSTEM, MESSAGE_TOOL)
        }
        latest_block = None
        for token_id in reversed(input_ids):
            if token_id in role_ids:
                return latest_block == text_id and token_id == vocab[MESSAGE_MODEL]
            if latest_block is None and token_id in block_ids:
                latest_block = token_id
        return latest_block == text_id

    def _arg_scan(self, slot: ToolCallSlot) -> _InklingArgScan | None:
        if (
            self._arg_converter is not _inkling_arg_converter
            or self._arg_value_extender is not _inkling_arg_value_extender
        ):
            return None
        scan = slot.arg_scan
        if not isinstance(scan, _InklingArgScan):
            scan = slot.arg_scan = _InklingArgScan()
        text, scan.parts_seen = slot.args_since(scan.parts_seen)
        scan.feed(text)
        return scan

    def _streaming_args_json(self, slot: ToolCallSlot) -> tuple[str, bool]:
        scan = self._arg_scan(slot)
        if scan is None:
            return super()._streaming_args_json(slot)
        if not scan.error and scan.value_start < 0:
            return "", False
        return scan.span(slot.args) or "", scan.end >= 0

    def _safe_streaming_prefix(
        self, slot: ToolCallSlot, current_json: str
    ) -> tuple[str, bool]:
        scan = slot.arg_scan
        if isinstance(scan, _InklingArgScan) and current_json is scan.last_span:
            return self._safe_arg_prefix_tail(
                current_json, scan.last_colon, scan.last_key, slot.string_keys
            )
        return super()._safe_streaming_prefix(slot, current_json)

    def _new_value_extender(self, slot: ToolCallSlot) -> ArgValueExtender | None:
        scan = self._arg_scan(slot)
        return super()._new_value_extender(slot) if scan is None else scan.extender()

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        vocab = self.vocab
        thinking_id = vocab.get(CONTENT_THINKING)
        end_ids = {
            token_id
            for token_id in (
                vocab.get(END_MESSAGE),
                vocab.get(CONTENT_MODEL_END_SAMPLING),
            )
            if token_id is not None
        }
        in_reasoning = False
        count = 0
        for token_id in token_ids:
            if token_id == thinking_id:
                in_reasoning = True
                continue
            if token_id in end_ids:
                in_reasoning = False
                continue
            if in_reasoning:
                count += 1
        return count

    def _single_pass_parse(
        self,
        text: str,
        token_ids: Sequence[int],
        initial_state: ParserState | None = None,
    ) -> tuple[str | None, str | None, ExtractedToolCallInformation]:
        reasoning, content, tool_call_info = super()._single_pass_parse(
            text, token_ids, initial_state=initial_state
        )
        # The engine defers content that follows tool-call events within a
        # single pass; Inkling allows text blocks after tool-call blocks, so
        # flush the trailing text (matching the Rust unified parser).
        if self._deferred_content:
            trailing = self._deferred_content
            self._deferred_content = ""
            content = self._strip_content_whitespace(
                (content or "") + trailing,
                tool_call_info.tools_called,
            )
            tool_call_info = ExtractedToolCallInformation(
                tools_called=tool_call_info.tools_called,
                tool_calls=tool_call_info.tool_calls,
                content=content,
            )
        return reasoning, content, tool_call_info

    @staticmethod
    def _extract_args_value(parsed: dict) -> str | None:
        # Inkling wraps arguments under "args" rather than "arguments".
        for key in ("args", "arguments", "parameters"):
            if key in parsed:
                val = parsed[key]
                if isinstance(val, str):
                    return val
                return json.dumps(val, ensure_ascii=False)
        return None
