"""Nova が本文に書く思考の文章（<thinking>…</thinking>）を取り除く

Nova はツールを渡すと、思考を専用の項目ではなく本文に書く。回答の前にも後にも現れる。
Pydantic AI の Bedrock 対応はこれを本文のまま扱うため、取り除かないと受講者の画面に出る。
プロンプトで禁じても止まらない。
"""

from collections.abc import Iterable, Iterator
from typing import Any

from botocore.client import BaseClient
from botocore.eventstream import EventStream

_OPEN = "<thinking>"
_CLOSE = "</thinking>"
_FENCES = ("```", "~~~")


class _ThinkingRemover:
    """1 つの本文のまとまりから、行の先頭で始まる思考の文章を取り除く。

    文の途中とコードブロックの中のタグは、タグそのものの説明とみなして残す。
    """

    def __init__(self) -> None:
        self._held = ""
        self._at_line_start = True
        self._in_thinking = False
        self._in_fence = False
        self._after_removal = False
        self._released_any = False

    def feed(self, text: str) -> str:
        """届いた本文のうち、いま表示してよい分を返す"""
        self._held += text
        visible = ""
        while self._held:
            if self._in_thinking:
                _, closed, rest = self._held.partition(_CLOSE)
                if not closed:
                    break
                self._held = rest
                self._in_thinking = False
                self._after_removal = True
                continue
            if self._at_line_start:
                head = self._held.lstrip()
                if self._is_undecided(head):
                    break
                visible += self._release_space_before(head)
                if self._opens_thinking(head):
                    self._held = head[len(_OPEN) :]
                    self._in_thinking = True
                    continue
                if head.startswith(_FENCES):
                    self._in_fence = not self._in_fence
                self._after_removal = False
            line, newline, self._held = self._held.partition("\n")
            visible += line + newline
            self._released_any = True
            self._at_line_start = bool(newline)
        return visible

    def finish(self) -> str:
        """まとまりが終わったときに、判定のために保留していた本文を返す"""
        if self._in_thinking:
            return ""
        return self._held.lstrip() if self._after_removal else self._held

    def _opens_thinking(self, head: str) -> bool:
        return not self._in_fence and head.startswith(_OPEN)

    def _is_undecided(self, head: str) -> bool:
        """続きが届くまで、行の先頭が何の印か決められないか"""
        markers = _FENCES if self._in_fence else (*_FENCES, _OPEN)
        return any(len(head) < len(m) and m.startswith(head) for m in markers)

    def _release_space_before(self, head: str) -> str:
        """head の前の空白を保留から外して返す。回答の前と、取り除いた跡の空白は捨てる"""
        space = self._held[: len(self._held) - len(head)]
        self._held = head
        leads_answer = not self._released_any and self._opens_thinking(head)
        return "" if self._after_removal or leads_answer else space


def strip_thinking(events: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """converse_stream のイベントから、思考の文章を取り除く"""
    removers: dict[int, _ThinkingRemover] = {}
    for event in events:
        match event:
            case {"contentBlockDelta": {"contentBlockIndex": index, "delta": {"text": text}}}:
                visible = removers.setdefault(index, _ThinkingRemover()).feed(text)
                if visible:
                    yield _text_event(index, visible)
            case {"contentBlockStop": {"contentBlockIndex": index}}:
                remover = removers.pop(index, None)
                if remover is not None and (rest := remover.finish()):
                    yield _text_event(index, rest)
                yield event
            case _:
                yield event


def _text_event(index: int, text: str) -> dict[str, Any]:
    return {"contentBlockDelta": {"contentBlockIndex": index, "delta": {"text": text}}}


class _ThinkingStrippedStream:
    """思考の文章を取り除いた応答。閉じると元の応答も閉じ、Bedrock の生成を止める"""

    def __init__(self, stream: EventStream):
        self._stream = stream

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return strip_thinking(self._stream)

    def close(self) -> None:
        self._stream.close()


class ThinkingStrippedClient:
    """converse_stream の応答から思考の文章を取り除く、Bedrock クライアントの包み"""

    def __init__(self, client: BaseClient):
        self._client = client

    def converse_stream(self, **params: Any) -> dict[str, Any]:
        """元のクライアントで呼び出し、応答の stream だけを差し替える"""
        response = self._client.converse_stream(**params)
        return {**response, "stream": _ThinkingStrippedStream(response["stream"])}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)
