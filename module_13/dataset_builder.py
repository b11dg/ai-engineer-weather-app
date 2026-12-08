#!/usr/bin/env python3
"""Build a fine-tuning .jsonl dataset from module_13/raw.json.

The source file contains objects with `system`, `user` and `assistant` fields.
Every valid row becomes one JSON line with an OpenAI-style `messages` array.
Rows with missing roles or an assistant answer shorter than five words are
reported and excluded from the output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_PATH = BASE_DIR / "raw.json"
DEFAULT_OUTPUT_PATH = BASE_DIR / "valid_dataset.jsonl"

REQUIRED_ROLES = ("system", "user", "assistant")
MIN_ASSISTANT_WORDS = 5


def count_words(text: str) -> int:
    """Approximate word count: split on whitespace."""
    return len(text.split())


def build_messages(record: dict) -> list[dict[str, str]]:
    return [
        {"role": role, "content": record[role].strip()}
        for role in REQUIRED_ROLES
    ]


def validate_record(record: object, line_no: int) -> list[str]:
    """Return a list of problems for one raw record."""
    problems: list[str] = []

    if not isinstance(record, dict):
        return [f"Error: У рядку {line_no} запис не є об'єктом JSON."]

    for role in REQUIRED_ROLES:
        value = record.get(role)
        if value is None:
            problems.append(f"Error: У рядку {line_no} відсутня роль {role.capitalize()}.")
        elif not isinstance(value, str) or not value.strip():
            problems.append(f"Error: У рядку {line_no} роль {role.capitalize()} порожня.")

    assistant = record.get("assistant")
    if isinstance(assistant, str) and assistant.strip():
        words = count_words(assistant)
        if words < MIN_ASSISTANT_WORDS:
            problems.append(
                f"Warning: Занадто коротка відповідь у рядку {line_no} "
                f"({words} слів, мінімум {MIN_ASSISTANT_WORDS})."
            )

    return problems


def load_raw(path: Path) -> list:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("raw.json має містити JSON-масив діалогів.")

    return data


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            messages = build_messages(record)
            file.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")


def verify_jsonl(path: Path) -> list[str]:
    """Re-read the generated file and check the messages format."""
    problems: list[str] = []

    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                problems.append(f"Error: Порожній рядок у вихідному файлі: {line_no}.")
                continue

            item = json.loads(line)
            messages = item.get("messages")
            if not isinstance(messages, list) or len(messages) != len(REQUIRED_ROLES):
                problems.append(f"Error: Неправильна структура messages у рядку {line_no}.")
                continue

            roles = [message.get("role") for message in messages]
            if tuple(roles) != REQUIRED_ROLES:
                problems.append(
                    f"Error: У рядку {line_no} очікувалися ролі "
                    f"{'/'.join(REQUIRED_ROLES)}, отримано {roles}."
                )

    return problems


def main() -> int:
    raw_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RAW_PATH
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT_PATH

    try:
        raw_records = load_raw(raw_path)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"Error: не вдалося прочитати {raw_path}: {error}", file=sys.stderr)
        return 1

    valid_records: list[dict] = []
    problem_count = 0

    for line_no, record in enumerate(raw_records, start=1):
        problems = validate_record(record, line_no)
        if problems:
            problem_count += len(problems)
            for problem in problems:
                print(problem)
            continue
        valid_records.append(record)

    write_jsonl(output_path, valid_records)
    output_problems = verify_jsonl(output_path)
    for problem in output_problems:
        print(problem)
    problem_count += len(output_problems)

    print(
        f"\nОброблено: {len(raw_records)} | "
        f"Валідних: {len(valid_records)} | "
        f"Пропущено: {len(raw_records) - len(valid_records)} | "
        f"Проблем: {problem_count}"
    )
    print(f"Файл: {output_path}")

    return 1 if problem_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
