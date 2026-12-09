"""The vendored gemma4 / gemma4n templates against Gemma 4's official chat template.

Expected strings follow the official chat_template.jinja files: with thinking off the system turn
has no <|think|>; the generation prompt is just "<|turn>model\\n" for google/gemma-4-E4B-it
(gemma4n), and "<|turn>model\\n<|channel>thought\\n<channel|>" for google/gemma-4-31B-it and
26B-A4B (gemma4). With thinking on, rendering must stay exactly
what upstream LLaMA-Factory produced at 8bf4811.

llamafactory imports torch and transformers, so these run where they are installed (Nano5).
"""

from dataclasses import replace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from llamafactory.data.template import TEMPLATES  # noqa: E402

BOS = ""  # stands in for <bos> in the fake tokenizer


class CharTokenizer:
    """One id per character, so decoding the ids gives back exactly the rendered text."""

    bos_token_id = ord(BOS)
    eos_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def convert_tokens_to_ids(self, token):
        return ord(token[0])


def render(ids):
    return "".join(chr(i) for i in ids).replace(BOS, "<bos>")


SYSTEM, QUESTION, ANSWER = "你是一個問答助理。", "問題：誰發明了電話？", "是貝爾。"
MESSAGES = [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": ANSWER}]
# What each template's official chat template puts after "<|turn>model\n" with thinking off.
AFTER_MODEL = {"gemma4n": "", "gemma4": "<|channel>thought\n<channel|>"}


def template(name, enable_thinking):
    return replace(TEMPLATES[name], enable_thinking=enable_thinking)  # TEMPLATES holds shared objects


@pytest.mark.parametrize("name", ["gemma4", "gemma4n"])
def test_thinking_off_renders_the_official_non_thinking_format(name):
    prompt, response = template(name, False).encode_oneturn(CharTokenizer(), MESSAGES, SYSTEM)

    assert render(prompt) == f"<bos><|turn>system\n{SYSTEM}<turn|>\n<|turn>user\n{QUESTION}<turn|>\n<|turn>model\n{AFTER_MODEL[name]}"
    assert render(response) == f"{ANSWER}<turn|>\n"  # an empty thought block sits in the prompt: no loss on it


@pytest.mark.parametrize("name", ["gemma4", "gemma4n"])
def test_thinking_off_without_a_system_message_has_no_system_turn(name):
    prompt, _ = template(name, False).encode_oneturn(CharTokenizer(), MESSAGES)
    assert render(prompt) == f"<bos><|turn>user\n{QUESTION}<turn|>\n<|turn>model\n{AFTER_MODEL[name]}"


@pytest.mark.parametrize("name", ["gemma4", "gemma4n"])
def test_thinking_off_drops_thoughts_from_the_answer(name):
    messages = [MESSAGES[0], {"role": "assistant", "content": f"<|channel>thought\n想一想<channel|>{ANSWER}"}]
    _, response = template(name, False).encode_oneturn(CharTokenizer(), messages, SYSTEM)
    assert render(response) == f"{ANSWER}<turn|>\n"


@pytest.mark.parametrize("name", ["gemma4", "gemma4n"])
def test_thinking_off_multiturn_has_no_think_token(name):
    messages = MESSAGES + [{"role": "user", "content": "再問一次"}, {"role": "assistant", "content": "好。"}]
    pairs = template(name, False).encode_multiturn(CharTokenizer(), messages, SYSTEM)

    text = "".join(render(p) + render(r) for p, r in pairs)
    assert "<|think|>" not in text
    assert render(pairs[1][0]) == f"<|turn>user\n再問一次<turn|>\n<|turn>model\n{AFTER_MODEL[name]}"
    assert all("<|channel>" not in render(r) for _, r in pairs)  # never in the trained part


@pytest.mark.parametrize("name", ["gemma4", "gemma4n"])
def test_thinking_on_is_unchanged_from_upstream(name):
    # Upstream: <|think|> glued to the system text, default system when none is given, and an
    # empty thought block prepended to the (trained) response.
    tpl = template(name, True)
    prompt, response = tpl.encode_oneturn(CharTokenizer(), MESSAGES, SYSTEM)
    assert render(prompt) == f"<bos><|turn>system\n<|think|>{SYSTEM}<turn|>\n<|turn>user\n{QUESTION}<turn|>\n<|turn>model\n"
    assert render(response) == f"<|channel>thought\n<channel|>{ANSWER}<turn|>\n"

    prompt, _ = tpl.encode_oneturn(CharTokenizer(), MESSAGES)
    assert render(prompt).startswith("<bos><|turn>system\n<|think|>You are a helpful assistant.<turn|>\n")
