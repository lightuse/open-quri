"""モデルが本文に書いた出典の印（[S1] など）を読み取り、本文から取り除く

印は細切れに届くことがあるので、印の途中かもしれない末尾だけを保留し、ほかはすぐに流す。
"""

import re

_SPACE = r"[ \t]*"
_SEPARATOR = rf"{_SPACE}[,、\-~〜]{_SPACE}"
_NUMBERS = rf"S\d+(?:{_SEPARATOR}S?\d+)*"
# 印の前の空白も一緒に捨てる（「答え [S1]。」を「答え。」にする）
_MARK = re.compile(rf"{_SPACE}[\[【]{_SPACE}({_NUMBERS}){_SPACE}[\]】]")
# 続きが届けば印になり得る末尾
_UNFINISHED_MARK = re.compile(
    rf"{_SPACE}(?:[\[【]{_SPACE}(?:S|{_NUMBERS}(?:{_SEPARATOR}S?|{_SPACE}))?)?\Z"
)
_ITEM = re.compile(r"(\d+)(?:[ \t]*[\-~〜][ \t]*S?(\d+))?")
# 範囲の間を数えるのは、渡す資料の数として現実的な幅まで
_MAX_RANGE = 50


class CitationMarkReader:
    """1 つの回答の本文から、出典の印を順に読み取る"""

    def __init__(self) -> None:
        self._held = ""
        self._numbers: dict[int, None] = {}

    @property
    def numbers(self) -> tuple[int, ...]:
        """読み取った番号。現れた順で、重複はない"""
        return tuple(self._numbers)

    def feed(self, text: str) -> str:
        """届いた本文のうち、いま表示してよい分を返す"""
        self._held = _MARK.sub(self._read, self._held + text)
        unfinished = _UNFINISHED_MARK.search(self._held)
        end = unfinished.start() if unfinished else len(self._held)
        visible, self._held = self._held[:end], self._held[end:]
        return visible

    def finish(self) -> str:
        """回答が終わったときに、印にならなかった保留分を返す"""
        visible, self._held = self._held, ""
        return visible

    def _read(self, mark: re.Match[str]) -> str:
        for first, last in _ITEM.findall(mark[1]):
            start, end = int(first), int(last or first)
            in_range = range(start, end + 1) if 0 <= end - start <= _MAX_RANGE else (start, end)
            self._numbers.update(dict.fromkeys(in_range))
        return ""
