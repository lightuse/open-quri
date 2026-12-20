"""Nova が回答の前に本文として書く思考の文章（<thinking>…</thinking>）を取り除く

Nova はツールを渡すと、思考を専用の項目ではなく本文の先頭に書く。Pydantic AI の Bedrock 対応は
これを本文のまま扱うため、取り除かないと受講者の画面に出る。プロンプトで禁じても止まらない。
"""

from collections.abc import Iterable, Iterator
from typing import Any

from botocore.client import BaseClient
from botocore.eventstream import EventStream

_OPEN = "<thinking>"
_CLOSE = "</thinking>"


class _LeadingThinkingRemover:
    """1 つの本文のまとまりから、先頭にある思考の文章だけを取り除く。

    回答の途中のタグは、タグそのものの説明かもしれないので残す。
    """

    def __init__(self) -> None:
        self._held = ""
        self._in_thinking = False
        self._removed = False
        self._passing = False

    def feed(self, text: str) -> str:
        """届いた本文のうち、いま表示してよい分を返す"""
        if self._passing:
            return text
        self._held += text
        while True:
            if self._in_thinking:
                _, closed, rest = self._held.partition(_CLOSE)
                if not closed:
                    return ""
                self._held = rest
                self._in_thinking = False
                self._removed = True
            head = self._held.lstrip()
            if head.startswith(_OPEN):
                self._held = head[len(_OPEN) :]
                self._in_thinking = True
                continue
            if _OPEN.startswith(head):
                return ""
            self._passing = True
            return self._release()

    def finish(self) -> str:
        """まとまりが終わったときに、判定のために保留していた本文を返す"""
        return "" if self._passing or self._in_thinking else self._release()

    def _release(self) -> str:
        return self._held.lstrip() if self._removed else self._held


def strip_leading_thinking(events: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """converse_stream のイベントから、本文の先頭の思考の文章を取り除く"""
    removers: dict[int, _LeadingThinkingRemover] = {}
    for event in events:
        match event:
            case {"contentBlockDelta": {"contentBlockIndex": index, "delta": {"text": text}}}:
                visible = removers.setdefault(index, _LeadingThinkingRemover()).feed(text)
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


class _LeadingThinkingStrippedStream:
    """思考の文章を取り除いた応答。閉じると元の応答も閉じ、Bedrock の生成を止める"""

    def __init__(self, stream: EventStream):
        self._stream = stream

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return strip_leading_thinking(self._stream)

    def close(self) -> None:
        self._stream.close()


class LeadingThinkingStrippedClient:
    """converse_stream の応答から思考の文章を取り除く、Bedrock クライアントの包み"""

    def __init__(self, client: BaseClient):
        self._client = client

    def converse_stream(self, **params: Any) -> dict[str, Any]:
        """元のクライアントで呼び出し、応答の stream だけを差し替える"""
        response = self._client.converse_stream(**params)
        return {**response, "stream": _LeadingThinkingStrippedStream(response["stream"])}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)
