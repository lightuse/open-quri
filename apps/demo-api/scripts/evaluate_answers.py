"""回答の方式を同じ質問で比べる測定の道具

使い方（apps/demo-api から。比べる方式ごとに demo-api を別のポートで起動しておく）:

    # 1) 質問を送り、回答と時間を記録する
    uv run python scripts/evaluate_answers.py collect --base-url http://127.0.0.1:8102 \\
        --label retrieval_first --traces data/eval/traces.jsonl --output data/eval/first.jsonl

    # 2) 方式名を隠して混ぜた、採点用の文書を作る
    uv run python scripts/evaluate_answers.py sheet --rubric data/eval/rubric.json \\
        --input data/eval/agent.jsonl --input data/eval/first.jsonl \\
        --output data/eval/sheet.md --key data/eval/key.json

    # 3) 採点（{"a000": 2, ...}。○=2、△=1、×=0）を方式ごとにまとめる
    uv run python scripts/evaluate_answers.py summary --key data/eval/key.json \\
        --grades data/eval/grades.json

回答と採点の基準には教材の内容が入るので、data/（Git の対象外）に置く。
"""

import argparse
import json
import math
import random
import re
import statistics
import sys
import time
import urllib.request
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

_DEFAULT_QUESTIONS = Path(__file__).resolve().parent.parent / "eval" / "questions.json"
_TIMEOUT_S = 180
_MAX_RETRIES = 3
# モデルの呼び出しの失敗（利用枠の上限など）。方式の良し悪しではないので送り直す
_RETRYABLE_ERROR = "generation_failed"
_NOTICE = "この回答は講義での説明にもとづいています。配布資料では確かめられません。"
_FLOW_HINTS = re.compile(
    r"<record_answer_basis.*?(?:</record_answer_basis>|/>|\n\n|\Z)"
    r"|[^\n]*record_answer_basis[^\n]*"
    r"|\[S\d[^\]\n]*\]"
    r"|</?(?:response|answer|result)>"
    rf"|{re.escape(_NOTICE)}",
    re.DOTALL,
)

Record = dict[str, Any]
Question = dict[str, Any]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[Any]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _sse_events(lines: Iterable[bytes]) -> Iterator[dict[str, Any]]:
    for raw in lines:
        line = raw.decode().strip()
        if line.startswith("data: {"):
            yield json.loads(line.removeprefix("data: "))


def _ask(base_url: str, text: str, thread_id: str | None) -> tuple[Record, str | None, str | None]:
    """1 問送り、記録と、スレッドの ID と、やりとりの ID を返す"""
    body = {"message": text, "request_token": str(uuid.uuid4())}
    if thread_id is not None:
        body["thread_id"] = thread_id
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    started = time.monotonic()
    answer, sources, error, first, sequence_id = "", 0, None, None, None
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
            for event in _sse_events(response):
                match event["type"]:
                    case "text-delta":
                        first = first if first is not None else time.monotonic() - started
                        answer += event["delta"]
                    case "source-document":
                        sources += 1
                    case "error":
                        error = event.get("errorCode", "unknown")
                    case "data-thread":
                        thread_id = event["data"]["threadId"]
                    case "data-sequence":
                        sequence_id = event["data"]["sequenceId"]
    except OSError as e:
        print(f"接続に失敗しました: {e}", file=sys.stderr)
        error = "connection_error"
    record = {
        "text": answer,
        "sources": sources,
        "error": error,
        "first_text_s": first,
        "total_s": time.monotonic() - started,
    }
    return record, thread_id, sequence_id


def _in_thread_order(questions: Sequence[Question]) -> list[Question]:
    """続けての質問を、元の質問のすぐ後に並べる"""
    return [
        q
        for first in questions
        if first["follows"] is None
        for q in (first, *(x for x in questions if x["follows"] == first["id"]))
    ]


def collect(args: argparse.Namespace) -> int:
    questions = _in_thread_order(
        [q for q in _read_json(args.questions) if q["held_out"] == args.held_out]
    )
    sequences: dict[str, Record] = {}
    records: list[Record] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for run in range(1, args.runs + 1):
            threads: dict[int, str | None] = {}
            for question in questions:
                parent = threads.get(question["follows"])
                for retries in range(_MAX_RETRIES + 1):
                    answer, thread_id, sequence_id = _ask(args.base_url, question["text"], parent)
                    if answer["error"] != _RETRYABLE_ERROR or retries == _MAX_RETRIES:
                        break
                    time.sleep(args.retry_wait)
                threads[question["id"]] = thread_id
                record = {
                    "label": args.label,
                    "run": run,
                    "question_id": question["id"],
                    "retries": retries,
                    "input_tokens": None,
                    "output_tokens": None,
                    **answer,
                }
                records.append(record)
                if sequence_id is not None:
                    sequences[sequence_id] = record
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                time.sleep(args.interval)
    if args.traces is not None:
        for trace in _read_jsonl(args.traces):
            if (record := sequences.get(trace["sequence_id"])) is not None:
                record.update(trace["usage"])
        args.output.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
        )
    print(f"{len(records)} 件を記録しました: {args.output}")
    return 0


def sheet(args: argparse.Namespace) -> int:
    questions = {q["id"]: q for q in _read_json(args.questions)}
    rubric = _read_json(args.rubric)
    records = [r for path in args.input for r in _read_jsonl(path)]
    random.Random(args.seed).shuffle(records)
    key = {f"a{i:03d}": record for i, record in enumerate(records)}
    by_question: dict[int, list[str]] = defaultdict(list)
    for answer_id, record in key.items():
        if record["error"] is None:
            by_question[record["question_id"]].append(answer_id)

    sections = []
    for question_id, answer_ids in sorted(by_question.items()):
        question = questions[question_id]
        context = (
            f"直前の質問: {questions[question['follows']]['text']}\n" if question["follows"] else ""
        )
        answers = "\n\n".join(
            f"## {i}\n{_FLOW_HINTS.sub('', key[i]['text']).strip() or '(空)'}" for i in answer_ids
        )
        sections.append(
            f"# 質問{question_id}: {question['text']}\n{context}"
            f"基準: {rubric[str(question_id)]}\n\n{answers}\n"
        )
    args.output.write_text("\n".join(sections), encoding="utf-8")
    args.key.write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
    print(f"{sum(map(len, by_question.values()))} 件の採点用の文書を作りました: {args.output}")
    return 0


def _final_grade(record: Record, grade: int, question: Question) -> int:
    """確かめようのない回答は、正しくても △ までにする"""
    verifiable = record["sources"] > 0 or _NOTICE in record["text"]
    return min(grade, 1) if question["needs_source"] and not verifiable else grade


def _percentile_95(values: Sequence[float]) -> float:
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def _seconds(records: Iterable[Record], field: str) -> str:
    values = [r[field] for r in records if r["error"] is None and r[field] is not None]
    if not values:
        return "記録なし"
    return (
        f"中央値 {statistics.median(values):.2f} 秒、"
        f"95 パーセンタイル {_percentile_95(values):.2f} 秒"
    )


def _mean_tokens(records: Iterable[Record], field: str) -> str:
    values = [r[field] for r in records if r[field] is not None]
    return f"{statistics.mean(values):,.0f}" if values else "記録なし"


def _missing_answers(records: Iterable[Record]) -> list[str]:
    """ほかの方式にはあるのに、その方式にない回答"""
    asked: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for r in records:
        asked[r["label"]].add((r["run"], r["question_id"]))
    everything = set().union(*asked.values())
    return [
        f"{label}: {run} 回目の質問{question_id}"
        for label, done in sorted(asked.items())
        for run, question_id in sorted(everything - done)
    ]


def summary(args: argparse.Namespace) -> int:
    questions = {q["id"]: q for q in _read_json(args.questions)}
    key: dict[str, Record] = _read_json(args.key)
    grades = {i: g for path in args.grades for i, g in _read_json(path).items()}
    missing = [i for i, r in key.items() if r["error"] is None and i not in grades]
    if missing:
        print(f"採点がない回答があります: {', '.join(missing)}", file=sys.stderr)
        return 1

    if unbalanced := _missing_answers(key.values()):
        print(
            "方式ごとに送った質問が違うので比べられません:",
            *unbalanced,
            sep="\n  ",
            file=sys.stderr,
        )
        return 1

    by_label: dict[str, list[tuple[Record, int]]] = defaultdict(list)
    for answer_id, record in key.items():
        question = questions[record["question_id"]]
        if args.group != "all" and (question["follows"] is not None) != (args.group == "follow_up"):
            continue
        grade = 0 if record["error"] else _final_grade(record, grades[answer_id], question)
        by_label[record["label"]].append((record, grade))

    for label, graded in sorted(by_label.items()):
        records = [record for record, _ in graded]
        runs = sorted({r["run"] for r in records})
        counts = [Counter(grade for r, grade in graded if r["run"] == run) for run in runs]
        means = " / ".join(f"{statistics.mean(c[g] for c in counts):.1f}" for g in (2, 1, 0))
        per_run = ", ".join(f"{c[2]}/{c[1]}/{c[0]}" for c in counts)
        n = len(records)
        print(
            f"## {label}\n"
            f"- ○ / △ / ×（平均）: {means}\n"
            f"- 各回: {per_run}\n"
            f"- 出典が出た: {sum(r['sources'] > 0 for r in records)}/{n}\n"
            f"- 確かめられないと断った: {sum(_NOTICE in r['text'] for r in records)}/{n}\n"
            f"- エラー: {sum(r['error'] is not None for r in records)}/{n}\n"
            f"- 最初の送信で失敗: "
            f"{sum(r['error'] is not None or r['retries'] > 0 for r in records)}/{n}\n"
            f"- 最初の文字まで: {_seconds(records, 'first_text_s')}\n"
            f"- 完了まで: {_seconds(records, 'total_s')}\n"
            f"- 入力トークン（平均）: {_mean_tokens(records, 'input_tokens')}\n"
            f"- 出力トークン（平均）: {_mean_tokens(records, 'output_tokens')}\n"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="回答の方式を同じ質問で比べる")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("collect", help="質問を送り、回答と時間を記録する")
    command.add_argument("--base-url", required=True)
    command.add_argument("--label", required=True, help="方式の名前")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--runs", type=int, default=1)
    command.add_argument("--interval", type=float, default=5.0, help="質問の間隔（秒）")
    command.add_argument("--retry-wait", type=float, default=30.0, help="送り直すまでの時間（秒）")
    command.add_argument("--held-out", action="store_true", help="調整に使わない質問だけを送る")
    command.add_argument("--traces", type=Path, help="トークン数を読む QURI_TRACE_FILE")
    command.set_defaults(run_command=collect)

    command = commands.add_parser("sheet", help="方式名を隠して混ぜた採点用の文書を作る")
    command.add_argument("--input", type=Path, action="append", required=True)
    command.add_argument("--rubric", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--key", type=Path, required=True)
    command.add_argument("--seed", type=int, default=0)
    command.set_defaults(run_command=sheet)

    command = commands.add_parser("summary", help="採点を方式ごとにまとめる")
    command.add_argument("--key", type=Path, required=True)
    command.add_argument("--grades", type=Path, action="append", required=True)
    command.add_argument("--group", choices=["all", "single", "follow_up"], default="all")
    command.set_defaults(run_command=summary)

    for command in commands.choices.values():
        command.add_argument("--questions", type=Path, default=_DEFAULT_QUESTIONS)
    args = parser.parse_args(argv)
    return args.run_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
