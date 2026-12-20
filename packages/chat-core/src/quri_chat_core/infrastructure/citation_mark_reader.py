"""モデルが本文に書いた出典の印（[S1] など）を読み取り、本文から取り除く

印は細切れに届くことがあるので、印の途中かもしれない末尾だけを保留し、ほかはすぐに流す。
コードの中と、Markdown のリンクの文字（[S3](https://…)）は、印ではないので残す。
"""

import re

# 長い空白が続いても照合に時間がかからないよう、空白の数に上限を置く
_SPACE = r"[ \t]{0,8}"
_SEPARATOR = rf"{_SPACE}[,、\-~〜]{_SPACE}"
_NUMBERS = rf"S\d+(?:{_SEPARATOR}S?\d+)*"
# 印の前の空白も一緒に捨てる（「答え [S1]。」を「答え。」にする）
_TOKEN = re.compile(rf"(?P<code>`+)|{_SPACE}\[{_SPACE}(?P<numbers>{_NUMBERS}){_SPACE}\]")
# 続きが届けば印になり得る末尾
_UNFINISHED_MARK = re.compile(
    rf"{_SPACE}(?:\[{_SPACE}(?:S|{_NUMBERS}(?:{_SEPARATOR}S?|{_SPACE}))?)?\Z"
)
_ITEM = re.compile(r"(\d+)(?:[ \t]*[\-~〜][ \t]*S?(\d+))?")
# 範囲の間を数えるのは、渡す資料の数として現実的な幅まで
_MAX_RANGE = 50
_FENCE_LENGTH = 3


class CitationMarkReader:
    """1 つの回答の本文から、出典の印を順に読み取る"""

    def __init__(self) -> None:
        self._held = ""
        self._numbers: dict[int, None] = {}
        # コードの中にいるとき、それを閉じるもの
        self._code_end: re.Pattern[str] | None = None

    @property
    def numbers(self) -> tuple[int, ...]:
        """読み取った番号。現れた順で、重複はない"""
        return tuple(self._numbers)

    def feed(self, text: str) -> str:
        """届いた本文のうち、いま表示してよい分を返す"""
        self._held += text
        return self._release(finished=False)

    def finish(self) -> str:
        """回答が終わったときに、保留していた分を返す"""
        return self._release(finished=True)

    def _release(self, *, finished: bool) -> str:
        visible = ""
        while self._held:
            token = (self._code_end or _TOKEN).search(self._held)
            if token is None:
                return visible + self._take(len(self._held) if finished else self._decided())
            if token.end() == len(self._held) and not finished:
                # 続きに ` や ( が届くと意味が変わるので、次の文字を待つ
                return visible + self._take(token.start())
            visible += self._take(token.start())
            content = self._take(token.end() - token.start())
            if self._code_end is not None:
                self._code_end = None
                visible += content
            elif token["code"]:
                self._code_end = _code_end(token["code"])
                visible += content
            elif self._held.startswith("("):
                visible += content
            else:
                self._read(token["numbers"])
        return visible

    def _decided(self) -> int:
        """続きが届いても意味が変わらない部分の長さ"""
        if self._code_end is not None:
            return len(self._held.rstrip("`"))
        unfinished = _UNFINISHED_MARK.search(self._held)
        return unfinished.start() if unfinished else len(self._held)

    def _take(self, length: int) -> str:
        taken, self._held = self._held[:length], self._held[length:]
        return taken

    def _read(self, numbers: str) -> None:
        for first, last in _ITEM.findall(numbers):
            start, end = int(first), int(last or first)
            in_range = range(start, end + 1) if 0 <= end - start <= _MAX_RANGE else (start, end)
            self._numbers.update(dict.fromkeys(in_range))


def _code_end(opening: str) -> re.Pattern[str]:
    """コードを閉じるもの。行の中のコードは、閉じ忘れても行の終わりまでとする"""
    if len(opening) >= _FENCE_LENGTH:
        return re.compile(rf"`{{{len(opening)},}}")
    return re.compile(rf"(?<!`)`{{{len(opening)}}}(?!`)|\n")
