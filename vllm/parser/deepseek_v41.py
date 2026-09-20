# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 reasoning and spaced DSML tool calls."""

import functools
from dataclasses import replace

from vllm.parser.deepseek_v4 import (
    DSML_INVOKE_ALT_END,
    DSML_INVOKE_ALT_PREFIXES,
    DeepSeekV4Parser,
    deepseek_v4_config,
)
from vllm.parser.engine.parser_engine_config import ParserEngineConfig

DSML_TOOL_START = "<｜DSML｜ calls>"
DSML_TOOL_END = "</｜DSML｜ calls>"
DSML_INVOKE_PREFIX = '<｜DSML｜ invoke name="'
DSML_INVOKE_END = "</｜DSML｜ invoke>"
DSML_PARAM_START = "<｜DSML｜ parameter"
DSML_PARAM_CLOSE = "</｜DSML｜ parameter>"

# V4.1 writes space-prefixed tag names, V4 does not. Both are registered: the
# model intermittently falls back to the unspaced spelling, and a V4.1 request
# that receives one would otherwise echo the whole block as plain text.
DSML_TOOL_START_V4: tuple[str, ...] = (
    "<｜DSML｜tool_calls>",
    "<｜DSML｜toolcalls>",
    "<｜DSML｜tool>",
)
DSML_TOOL_END_V4 = "</｜DSML｜tool_calls>"
DSML_INVOKE_PREFIXES: tuple[str, ...] = (DSML_INVOKE_PREFIX, '<｜DSML｜invoke name="')
DSML_INVOKE_ENDS: tuple[str, ...] = (DSML_INVOKE_END, "</｜DSML｜invoke>")
DSML_PARAM_STARTS: tuple[str, ...] = (DSML_PARAM_START, "<｜DSML｜parameter")
DSML_PARAM_CLOSES: tuple[str, ...] = (DSML_PARAM_CLOSE, "</｜DSML｜parameter>")

# The unspaced spellings get their own terminal names. A terminal that a
# tokenizer *does* have as a special token is only honoured by token id, so
# sharing the name would demote the text spelling to plain content.
_V4_TOOL_TERMINALS = {"TOOL_START": "TOOL_START_V4", "TOOL_END": "TOOL_END_V4"}


@functools.cache
def deepseek_v41_config(thinking: bool = False) -> ParserEngineConfig:
    config = deepseek_v4_config(thinking=thinking)
    terminal_overrides: dict[str, str | tuple[str, ...]] = {
        "TOOL_START": DSML_TOOL_START,
        "TOOL_END": DSML_TOOL_END,
        "TOOL_START_V4": DSML_TOOL_START_V4,
        "TOOL_END_V4": DSML_TOOL_END_V4,
        "INVOKE_PREFIX": DSML_INVOKE_PREFIXES,
        "INVOKE_END": DSML_INVOKE_ENDS,
        "PARAM_START": DSML_PARAM_STARTS,
        "PARAM_CLOSE": DSML_PARAM_CLOSES,
        "INVOKE_ALT": DSML_INVOKE_ALT_PREFIXES,
        "INVOKE_ALT_END": DSML_INVOKE_ALT_END,
    }
    transitions = dict(config.transitions)
    for (state, terminal), transition in config.transitions.items():
        v4_terminal = _V4_TOOL_TERMINALS.get(terminal)
        if v4_terminal is not None:
            transitions[(state, v4_terminal)] = transition
    return replace(
        config,
        name="deepseek_v41",
        terminals={**config.terminals, **terminal_overrides},
        transitions=transitions,
        token_id_terminals={
            # Token-id terminals stay single-spelling: they are matched by ID,
            # and only the canonical spelling has one.
            key: (
                terminal_overrides[key][0]
                if isinstance(terminal_overrides.get(key), tuple)
                else terminal_overrides.get(key, value)
            )
            for key, value in config.token_id_terminals.items()
        },
        absorb_terminals=config.absorb_terminals | {"TOOL_END_V4"},
    )


class DeepSeekV41Parser(DeepSeekV4Parser):
    parser_config = staticmethod(deepseek_v41_config)
