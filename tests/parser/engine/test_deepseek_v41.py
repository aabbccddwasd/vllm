# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tests.parser.engine.replay_harness import (
    DUMMY_TOOLS,
    MockTokenizer,
    _test_request,
    collect_output,
    replay_streaming,
)
from vllm.parser.deepseek_v41 import deepseek_v41_config
from vllm.parser.parser_manager import ParserManager

CALLS = (
    '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
    '<｜DSML｜ parameter name="city" string="true">杭州</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="count" string="false">42</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n<｜DSML｜ invoke name="add">\n'
    '<｜DSML｜ parameter name="x" string="false">1.5</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="y" string="false">2.25</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)


def tokenizer_for(text, special_calls):
    vocab = {"<think>": 50, "</think>": 51}
    if special_calls:
        vocab |= {"<｜DSML｜ calls>": 52, "</｜DSML｜ calls>": 53}
    tokens: list[tuple[int, str]] = []
    while text:
        special = next((marker for marker in vocab if text.startswith(marker)), None)
        piece = special or text[0]
        tokens.append((vocab[piece] if special else 100 + len(tokens), piece))
        text = text[len(piece) :]
    return MockTokenizer(vocab, tokens), tokens


def parser_for(tokenizer, controls):
    cls = ParserManager.get_parser(
        tool_parser_name="deepseek_v41",
        reasoning_parser_name="deepseek_v41",
        enable_auto_tools=True,
    )
    return cls(tokenizer, chat_template_kwargs=controls)


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("special_calls", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_registered_adapters_parse_parallel_calls_across_chunks(
    thinking,
    special_calls,
    chunk_size,
):
    text = ("Plan.</think>" if thinking else "") + "Checking." + CALLS
    tokenizer, tokens = tokenizer_for(text, special_calls)
    parser = parser_for(tokenizer, {"thinking": thinking})
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50 if thinking else 51],
        )
    )
    assert output.reasoning == ("Plan." if thinking else "")
    assert output.content.strip() == "Checking."
    assert [call["name"] for call in output.tool_calls] == ["get_weather", "add"]
    assert [json.loads(call["arguments"]) for call in output.tool_calls] == [
        {"city": "杭州", "count": 42},
        {"x": 1.5, "y": 2.25},
    ]


@pytest.mark.parametrize("thinking", [False, True])
def test_registered_adapters_parse_complete_output(thinking):
    text = ("Plan.</think>" if thinking else "") + CALLS
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": thinking})
    reasoning, content, calls = parser.parse(
        text,
        _test_request(tools=DUMMY_TOOLS),
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert (reasoning or "") == ("Plan." if thinking else "")
    assert not (content or "").strip()
    assert [call.name for call in calls] == ["get_weather", "add"]
    assert json.loads(calls[0].arguments) == {"city": "杭州", "count": 42}


@pytest.mark.parametrize(
    ("controls", "text", "expected_reasoning", "reasoning_tokens"),
    [
        ({"thinking": False}, "12", "", 0),
        ({"enable_thinking": False}, "12", "", 0),
        ({"thinking": True, "reasoning_effort": "none"}, "12", "", 0),
        ({}, "</think>12", "", 0),
        ({}, "Plan.</think>12", "Plan.", 5),
    ],
)
def test_reasoning_adapter_controls_and_usage(
    controls,
    text,
    expected_reasoning,
    reasoning_tokens,
):
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, controls)
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=1,
            finished_on_last=True,
        )
    )
    assert output.reasoning == expected_reasoning
    assert output.content == "12"
    assert (
        parser.reasoning_parser.count_reasoning_tokens([tid for tid, _ in tokens])
        == reasoning_tokens
    )
    assert parser.is_reasoning_end([50, 100, 51])
    assert not parser.is_reasoning_end([51, 100, 50])


def test_python_argument_conversion_and_partial_values():
    converter = deepseek_v41_config().arg_converter
    raw = (
        '<｜DSML｜ parameter name="object" string="false">'
        '{"a": [true, null]}</｜DSML｜ parameter>'
        '<｜DSML｜ parameter name="bad" string="false">[broken</｜DSML｜ parameter>'
        '<｜DSML｜ parameter name="bare">7</｜DSML｜ parameter>'
        '<｜DSML｜ parameter name="text" string="true">  a<b'
    )
    assert json.loads(converter(raw, True)) == {
        "object": {"a": [True, None]},
        "bad": "[broken",
        "bare": 7,
        "text": "  a<b",
    }


# ── Marker-less invoke opener (production leak) ───────────────────────
#
# Raw model text captured from a DeepSeek-V4.1-Flash agent session
# (2026-09-20, 275k-token context, 43 affected turns). Long-context
# degeneration replaced the ``<｜DSML｜ invoke name="…">`` opener with an
# Anthropic-style ``<parameter name="…">`` line while leaving the parameters
# and closers canonical. No terminal matched, so the whole call was echoed to
# the client as content and the agent stalled with no tool call.

LEAK_TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": {}}}
    for name in ("bash", "read_image")
]

LEAK_DEGRADED_PARAMS = (
    "第 13 轮。先确认渲染恢复，再启用掩码路径：\n\n"
    '<parameter name="bash">\n'
    '<｜DSML｜ parameter name="command" string="true">ls -la</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="description" string="true">Verify</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="timeoutMs" string="false">320000</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>"
)

LEAK_BARE_XML = (
    "**抓到了** ✓（13.4% 有内容）。看画面：\n\n"
    '<parameter name="read_image">\n'
    '<parameter name="file_path">/shots/game_screen.png</parameter>\n'
    "</invoke>"
)

LEAK_CASES = [
    (
        LEAK_DEGRADED_PARAMS,
        "bash",
        {"command": "ls -la", "description": "Verify", "timeoutMs": 320000},
        "第 13 轮。先确认渲染恢复，再启用掩码路径：\n\n",
    ),
    (
        LEAK_BARE_XML,
        "read_image",
        {"file_path": "/shots/game_screen.png"},
        "**抓到了** ✓（13.4% 有内容）。看画面：\n\n",
    ),
]


@pytest.mark.parametrize(("text", "name", "arguments", "content"), LEAK_CASES)
@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_marker_less_invoke_opener_is_recovered(
    text,
    name,
    arguments,
    content,
    chunk_size,
):
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": False})
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=LEAK_TOOLS,
        )
    )
    assert [call["name"] for call in output.tool_calls] == [name]
    assert json.loads(output.tool_calls[0]["arguments"]) == arguments
    assert output.content == content
    assert "DSML" not in output.content
    assert "<parameter" not in output.content


@pytest.mark.parametrize(("text", "name", "arguments", "content"), LEAK_CASES)
def test_marker_less_invoke_opener_is_recovered_non_streaming(
    text,
    name,
    arguments,
    content,
):
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": False})
    reasoning, parsed_content, calls = parser.parse(
        text,
        _test_request(tools=LEAK_TOOLS),
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert not (reasoning or "")
    assert [call.name for call in calls] == [name]
    assert json.loads(calls[0].arguments) == arguments
    assert (parsed_content or "") == content


def test_undeclared_marker_less_opener_is_not_promoted_to_a_tool_call():
    """Recovery rewrites client-visible text, so only declared names commit."""
    text = '见下：\n\n<parameter name="not_a_tool">\n<parameter name="x">1</parameter>'
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": False})
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=1,
            finished_on_last=True,
            tools=LEAK_TOOLS,
        )
    )
    assert output.tool_calls == []
    assert "见下：" in output.content


def test_marker_less_opener_is_not_recovered_without_requested_tools():
    """``tool_choice="none"`` must not turn echoed text into a call."""
    tokenizer, tokens = tokenizer_for(LEAK_DEGRADED_PARAMS, False)
    parser = parser_for(tokenizer, {"thinking": False})
    request = _test_request(tools=LEAK_TOOLS)
    request.tool_choice = "none"
    _, content, calls = parser.parse(
        LEAK_DEGRADED_PARAMS,
        request,
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert not calls
    assert "第 13 轮" in (content or "")


@pytest.mark.parametrize("chunk_size", [1, 5, 10000])
def test_v4_unspaced_spelling_is_accepted_by_v41(chunk_size):
    """The model intermittently falls back to the V4 (unspaced) tag names."""
    text = (
        "\n\n<｜DSML｜tool_calls>\n"
        '<｜DSML｜invoke name="bash">\n'
        '<｜DSML｜parameter name="command" string="true">ls -la</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜tool_calls>"
    )
    tokenizer, tokens = tokenizer_for(text, True)
    parser = parser_for(tokenizer, {"thinking": False})
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=LEAK_TOOLS,
        )
    )
    assert [call["name"] for call in output.tool_calls] == ["bash"]
    assert json.loads(output.tool_calls[0]["arguments"]) == {"command": "ls -la"}
    assert "DSML" not in output.content
