"""本文の出典の印の読み取り（CitationMarkReader）のテスト"""

import time

import pytest

from quri_chat_core.infrastructure.citation_mark_reader import CitationMarkReader


class TestCitationMarkReader:
    @pytest.mark.parametrize("split_by_char", [False, True])
    @pytest.mark.parametrize(
        ("text", "visible", "numbers"),
        [
            ("答えです [S1]。", "答えです。", (1,)),
            ("答え[S2][S1]。次[S2]", "答え。次", (2, 1)),
            ("答え[S1, S3]。", "答え。", (1, 3)),
            ("答え[S1、S3]。", "答え。", (1, 3)),
            ("答え[S2-S4]。", "答え。", (2, 3, 4)),
            ("**【S3】** はストレージです", "**【S3】** はストレージです", ()),
            ("[S3](https://example.com) を見る", "[S3](https://example.com) を見る", ()),
            ("`df[S1]` と書く[S2]。", "`df[S1]` と書く。", (2,)),
            ("閉じない ` の次の行\n答え[S1]", "閉じない ` の次の行\n答え", (1,)),
            (
                "```python\ndf[S1]  # `x`\n```\n答え[S2]",
                "```python\ndf[S1]  # `x`\n```\n答え",
                (2,),
            ),
            ("``a`[S1]`` と[S2]", "``a`[S1]`` と", (2,)),
            ("要点 [S1]: 説明", "要点: 説明", (1,)),
            ("一行目。[S1]\n\n- 二行目", "一行目。\n\n- 二行目", (1,)),
            (
                "arr[0] と [資料](https://example.com) と [S]",
                "arr[0] と [資料](https://example.com) と [S]",
                (),
            ),
            ("途中で終わる [S1", "途中で終わる [S1", ()),
            ("字下げ\n    code  \n", "字下げ\n    code  \n", ()),
            ("桁の大きい範囲[S1-S999999]", "桁の大きい範囲", (1, 999999)),
        ],
    )
    def test_出典の印を読み取って本文から取り除く(
        self, text: str, visible: str, numbers: tuple[int, ...], split_by_char: bool
    ) -> None:
        reader = CitationMarkReader()

        shown = "".join(reader.feed(t) for t in (text if split_by_char else [text]))
        shown += reader.finish()

        assert shown == visible
        assert reader.numbers == numbers

    def test_空白が長く続いても時間がかからない(self) -> None:
        reader = CitationMarkReader()
        started = time.monotonic()

        shown = "".join(reader.feed(" ") for _ in range(20_000)) + reader.finish()

        assert shown == " " * 20_000
        assert time.monotonic() - started < 2

    def test_印になり得ない文字は待たずに流す(self) -> None:
        reader = CitationMarkReader()

        assert reader.feed("答え") == "答え"
        assert reader.feed("[0]") == "[0]"
