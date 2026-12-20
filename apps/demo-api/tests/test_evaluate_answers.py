"""回答の方式を比べる測定の道具（scripts/evaluate_answers.py）のテスト"""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from scripts.evaluate_answers import main


def _record(label: str, run: int, question_id: int, **overrides: Any) -> dict[str, Any]:
    return {
        "label": label,
        "run": run,
        "question_id": question_id,
        "text": "答え",
        "sources": 1,
        "error": None,
        "retries": 0,
        "first_text_s": 1.0,
        "total_s": 2.0,
        "input_tokens": 100,
        "output_tokens": 10,
        **overrides,
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


@pytest.fixture
def questions(tmp_path: Path) -> Path:
    path = tmp_path / "questions.json"
    items = [
        {"id": 1, "text": "質問一", "follows": None, "needs_source": True, "held_out": False},
        {"id": 2, "text": "質問二", "follows": None, "needs_source": False, "held_out": False},
        {"id": 3, "text": "続き", "follows": 1, "needs_source": True, "held_out": False},
        {"id": 9, "text": "取り置き", "follows": None, "needs_source": True, "held_out": True},
    ]
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


class _ChatServer(BaseHTTPRequestHandler):
    """受け取った要求を記録し、決めた SSE を返す偽の demo-api"""

    requests: list[dict[str, Any]]
    failures: int
    drops_connection: bool = False

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cls = type(self)
        cls.requests.append(body)
        if cls.drops_connection:
            return
        events: list[dict[str, Any]] = [
            {"type": "data-thread", "data": {"threadId": f"t-{body['message']}"}}
        ]
        if cls.failures:
            cls.failures -= 1
            events.append({"type": "error", "errorText": "x", "errorCode": "generation_failed"})
        else:
            events += [
                {"type": "text-delta", "delta": "答"},
                {"type": "text-delta", "delta": "え"},
                {"type": "source-document", "title": "資料"},
                {"type": "finish", "reason": "stop"},
            ]
        self.send_response(200)
        self.end_headers()
        for event in events:
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass


@pytest.fixture
def chat_server() -> Iterator[tuple[str, type[_ChatServer]]]:
    handler = type("Handler", (_ChatServer,), {"requests": [], "failures": 0})
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", handler
    server.shutdown()


def _collect(questions: Path, url: str, output: Path, *extra: str) -> list[dict[str, Any]]:
    args = ["collect", "--questions", str(questions), "--base-url", url, "--label", "x"]
    exit_code = main([*args, "--output", str(output), "--interval", "0", *extra])
    assert exit_code == 0
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


class TestCollect:
    def test_本文と出典の数を記録し続けての質問は同じスレッドで送る(
        self, questions: Path, chat_server: tuple[str, type[_ChatServer]], tmp_path: Path
    ) -> None:
        url, server = chat_server

        records = _collect(questions, url, tmp_path / "out.jsonl", "--runs", "2")

        assert [(r["run"], r["question_id"]) for r in records] == [
            (1, 1), (1, 3), (1, 2), (2, 1), (2, 3), (2, 2)
        ]  # fmt: skip
        assert {(r["text"], r["sources"], r["error"]) for r in records} == {("答え", 1, None)}
        follow_up = next(r for r in server.requests if r["message"] == "続き")
        assert follow_up["thread_id"] == "t-質問一"

    def test_取り置きの質問は指定したときだけ送る(
        self, questions: Path, chat_server: tuple[str, type[_ChatServer]], tmp_path: Path
    ) -> None:
        url, _ = chat_server

        records = _collect(questions, url, tmp_path / "out.jsonl", "--held-out")

        assert [r["question_id"] for r in records] == [9]

    def test_生成に失敗したら送り直して回数を残す(
        self, questions: Path, chat_server: tuple[str, type[_ChatServer]], tmp_path: Path
    ) -> None:
        url, server = chat_server
        server.failures = 1

        records = _collect(
            questions, url, tmp_path / "out.jsonl", "--held-out", "--retry-wait", "0"
        )

        assert [(r["error"], r["retries"]) for r in records] == [(None, 1)]

    def test_送り直しても失敗すればエラーとして残す(
        self, questions: Path, chat_server: tuple[str, type[_ChatServer]], tmp_path: Path
    ) -> None:
        url, server = chat_server
        server.failures = 99

        records = _collect(
            questions, url, tmp_path / "out.jsonl", "--held-out", "--retry-wait", "0"
        )

        assert [r["error"] for r in records] == ["generation_failed"]

    def test_接続が切れたらエラーとして残し次の質問へ進む(
        self, questions: Path, chat_server: tuple[str, type[_ChatServer]], tmp_path: Path
    ) -> None:
        url, server = chat_server
        server.drops_connection = True

        records = _collect(questions, url, tmp_path / "out.jsonl")

        assert [r["error"] for r in records] == ["connection_error"] * 3


class TestSheet:
    def _sheet(self, tmp_path: Path, questions: Path, records: list[dict]) -> tuple[str, dict]:
        rubric = tmp_path / "rubric.json"
        rubric.write_text(json.dumps({"1": "基準一", "2": "基準二"}), encoding="utf-8")
        exit_code = main(
            ["sheet", "--questions", str(questions), "--rubric", str(rubric)]
            + ["--input", str(_write_jsonl(tmp_path / "in.jsonl", records))]
            + ["--output", str(tmp_path / "sheet.md"), "--key", str(tmp_path / "key.json")]
        )
        assert exit_code == 0
        return (
            (tmp_path / "sheet.md").read_text(encoding="utf-8"),
            json.loads((tmp_path / "key.json").read_text(encoding="utf-8")),
        )

    def test_方式が分かる名前と印を消して基準と一緒に並べる(
        self, tmp_path: Path, questions: Path
    ) -> None:
        notice = "この回答は講義での説明にもとづいています。配布資料では確かめられません。"
        records = [
            _record("agent", 1, 1, text="<record_answer_basis a='b' />\n\n答えA"),
            _record("retrieval_first", 1, 1, text=f"答えB[S1; S2]\n\n{notice}"),
            _record("agent", 2, 1, text='record_answer_basis(answer_type="grounded")\n答えC'),
        ]

        sheet, key = self._sheet(tmp_path, questions, records)

        assert "質問一" in sheet
        assert "基準一" in sheet
        assert "答えA" in sheet
        assert "答えB" in sheet
        assert "答えC" in sheet
        for hint in ("agent", "retrieval_first", "record_answer_basis", notice, "[S1"):
            assert hint not in sheet
        assert {r["label"] for r in key.values()} == {"agent", "retrieval_first"}

    def test_エラーの回答は採点用の文書に入れない(self, tmp_path: Path, questions: Path) -> None:
        records = [_record("a", 1, 1), _record("a", 1, 2, error="internal_error", text="途中")]

        sheet, key = self._sheet(tmp_path, questions, records)

        assert "途中" not in sheet
        assert len(key) == 2

    def test_同じ入力なら同じ並びになる(self, tmp_path: Path, questions: Path) -> None:
        records = [_record("a", n, 1, text=f"答え{n}") for n in range(5)]

        assert self._sheet(tmp_path, questions, records) == self._sheet(
            tmp_path, questions, records
        )


class TestSummary:
    def _summary(
        self,
        tmp_path: Path,
        questions: Path,
        records: list[dict],
        grades: dict[str, int],
    ) -> int:
        key = tmp_path / "key.json"
        key.write_text(json.dumps({f"a{i}": r for i, r in enumerate(records)}), encoding="utf-8")
        grades_path = tmp_path / "grades.json"
        grades_path.write_text(json.dumps(grades), encoding="utf-8")
        return main(
            ["summary", "--questions", str(questions), "--key", str(key)]
            + ["--grades", str(grades_path)]
        )

    def test_方式ごとに正誤と出典と時間をまとめる(
        self, tmp_path: Path, questions: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records = [
            _record("x", 1, 1, first_text_s=1.0),
            # 教材に答えがある質問で出典がないので、正しくても △ になる
            _record("x", 1, 3, sources=0, first_text_s=3.0),
            # 教材に答えがない質問なので、出典がなくても ○ のまま
            _record("x", 2, 2, sources=0, first_text_s=2.0),
            _record("x", 2, 1, error="internal_error", sources=0, first_text_s=None),
        ]

        exit_code = self._summary(tmp_path, questions, records, {"a0": 2, "a1": 2, "a2": 2})

        out = capsys.readouterr().out
        assert exit_code == 0
        assert "## x" in out
        assert "○ / △ / ×（平均）: 1.0 / 0.5 / 0.5" in out
        assert "各回: 1/1/0, 1/0/1" in out
        assert "出典が出た: 1/4" in out
        assert "エラー: 1/4" in out
        assert "最初の文字まで: 中央値 2.00 秒、95 パーセンタイル 3.00 秒" in out
        assert "入力トークン（平均）: 100" in out

    def test_方式ごとに送った質問が違えば比べずに失敗する(
        self, tmp_path: Path, questions: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records = [_record("x", 1, 1), _record("x", 1, 2), _record("y", 1, 1)]

        exit_code = self._summary(tmp_path, questions, records, {"a0": 2, "a1": 2, "a2": 2})

        assert exit_code == 1
        assert "y: 1 回目の質問2" in capsys.readouterr().err

    def test_送り直して成功した回答も最初の失敗として数える(
        self, tmp_path: Path, questions: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records = [_record("x", 1, 1, retries=2), _record("x", 1, 2)]

        self._summary(tmp_path, questions, records, {"a0": 2, "a1": 2})

        assert "最初の送信で失敗: 1/2" in capsys.readouterr().out

    def test_採点が足りなければIDを示して失敗する(
        self, tmp_path: Path, questions: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records = [_record("x", 1, 1), _record("x", 1, 2)]

        exit_code = self._summary(tmp_path, questions, records, {"a0": 2})

        assert exit_code == 1
        assert "a1" in capsys.readouterr().err
