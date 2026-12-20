"""回答に混ざる思考の文章の除去（strip_thinking）のテスト"""

from collections.abc import Iterable, Iterator
from typing import Any, cast

import pytest
from botocore.client import BaseClient

from src.infrastructure.thinking_filter import (
    ThinkingStrippedClient,
    strip_thinking,
)


def _delta(text: str, index: int = 0) -> dict[str, Any]:
    return {"contentBlockDelta": {"contentBlockIndex": index, "delta": {"text": text}}}


def _stop(index: int = 0) -> dict[str, Any]:
    return {"contentBlockStop": {"contentBlockIndex": index}}


def _joined(events: Iterable[dict[str, Any]]) -> str:
    return "".join(
        e["contentBlockDelta"]["delta"]["text"] for e in events if "contentBlockDelta" in e
    )


def _strip(text: str, *, split_by_char: bool) -> str:
    """text を 1 回で、または 1 文字ずつ届いたことにして除去にかける"""
    deltas = list(text) if split_by_char else [text]
    return _joined(strip_thinking([*(_delta(d) for d in deltas), _stop()]))


class TestStripThinking:
    @pytest.mark.parametrize("split_by_char", [False, True])
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("<thinking>考え</thinking>\n答え", "答え"),
            ("\n<thinking>一</thinking>\n<thinking>二</thinking>答え", "答え"),
            ("答え\n\n<thinking> 記録した </thinking>", "答え\n\n"),
            ("前\n\n<thinking>考え\nの続き</thinking>\n\n後", "前\n\n後"),
            ("```bash\nls\n```\n<thinking>考え</thinking>", "```bash\nls\n```\n"),
            ("<thinking>閉じないまま終わる", ""),
            ("<thin", "<thin"),
            ("<b>太字</b>", "<b>太字</b>"),
            ("  字下げ\n\n次の行", "  字下げ\n\n次の行"),
        ],
    )
    def test_行の先頭から始まる思考の文章を取り除く(
        self, text: str, expected: str, split_by_char: bool
    ) -> None:
        assert _strip(text, split_by_char=split_by_char) == expected

    @pytest.mark.parametrize("split_by_char", [False, True])
    @pytest.mark.parametrize(
        "text",
        [
            "タグの例は `<thinking>x</thinking>` です",
            "例です。\n```xml\n<thinking>\n考え\n</thinking>\n```\n以上",
            "`<thinking>` は思考を書くタグです",
        ],
    )
    def test_タグそのものの説明は残す(self, text: str, split_by_char: bool) -> None:
        assert _strip(text, split_by_char=split_by_char) == text

    def test_思考が終わった後の本文は待たずに流す(self) -> None:
        consumed: list[str] = []

        def source() -> Iterable[dict[str, Any]]:
            for text in ("<thinking>考え</thinking>", "答", "え"):
                consumed.append(text)
                yield _delta(text)
            yield _stop()

        first = next(strip_thinking(source()))

        assert first == _delta("答")
        assert consumed == ["<thinking>考え</thinking>", "答"]

    def test_本文のまとまりごとに取り除く(self) -> None:
        events = [
            _delta("<thinking>一</thinking>あ", 0),
            _stop(0),
            _delta("<thinking>二</thinking>い", 1),
            _stop(1),
        ]

        assert _joined(strip_thinking(events)) == "あい"

    def test_ツール呼び出しなど本文以外のイベントは変えずに通す(self) -> None:
        events = [
            {"messageStart": {"role": "assistant"}},
            {
                "contentBlockStart": {
                    "contentBlockIndex": 0,
                    "start": {"toolUse": {"toolUseId": "t1", "name": "keyword_search"}},
                }
            },
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"toolUse": {"input": '{"query":"<thinking>"}'}},
                }
            },
            _stop(),
            {"messageStop": {"stopReason": "tool_use"}},
            {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}},
        ]

        assert list(strip_thinking(events)) == events


class FakeEventStream:
    """botocore の EventStream の代わり。閉じられたかを記録する"""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._events = events
        self.closed = False

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._events)

    def close(self) -> None:
        self.closed = True


class FakeStreamClient:
    def __init__(self, stream: FakeEventStream) -> None:
        self._stream = stream

    def converse_stream(self, **_: Any) -> dict[str, Any]:
        return {"stream": self._stream}


class TestThinkingStrippedClient:
    def test_応答を途中で閉じるとBedrockの生成も止める(self) -> None:
        original = FakeEventStream([_delta("答"), _delta("え"), _stop()])
        client = ThinkingStrippedClient(cast(BaseClient, FakeStreamClient(original)))
        stream = client.converse_stream()["stream"]
        assert next(iter(stream)) == _delta("答")

        stream.close()

        assert original.closed
