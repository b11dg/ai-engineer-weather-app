"""
Research agent (module 10): a LangGraph ReAct agent with two tools.

The agent can search Wikipedia and save text to a file. The task is typed
in the terminal: what to find, how much text to write and which file to
save it to. The agent decides which tools to call and does the work.

    search_wikipedia(query)        -> short article summary
    save_to_file(filename, content) -> "Успішно збережено"

Run:
    python module_10/research_agent.py

API:    OpenRouter via langchain-openai (key in ../.env as MODEL_API_KEY)
Model:  NVIDIA Nemotron 3 Ultra 550B A55B, free tier
"""

import json
import os
from pathlib import Path

import wikipedia
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MODEL_API_KEY = os.getenv("MODEL_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

if not MODEL_API_KEY:
    raise SystemExit("MODEL_API_KEY is not set. Put it in the .env file in the repo root.")

OUTPUT_DIR = Path(__file__).resolve().parent

# Guardrail: after this many Wikipedia searches the agent is stopped.
MAX_SEARCH_ATTEMPTS = 5
SEARCH_LIMIT_MESSAGE = "Не удалось найти такую информацию."

_search_attempts = 0


def reset_search_attempts() -> None:
    """Reset the search budget before a new agent run."""
    global _search_attempts
    _search_attempts = 0


# --- Tool 1: Wikipedia search ----------------------------------------------

@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for an article and return a short summary of it."""
    global _search_attempts
    _search_attempts += 1

    if _search_attempts > MAX_SEARCH_ATTEMPTS:
        return SEARCH_LIMIT_MESSAGE

    try:
        return wikipedia.summary(query, sentences=5, auto_suggest=True, redirect=True)
    except wikipedia.exceptions.DisambiguationError as exc:
        options = ", ".join(exc.options[:10])
        return f"Запит неоднозначний. Уточніть один із варіантів: {options}"
    except wikipedia.exceptions.PageError:
        return f"Статтю за запитом «{query}» не знайдено."
    except Exception as exc:
        return f"Помилка пошуку у Вікіпедії: {exc}"


# --- Tool 2: save to file ---------------------------------------------------

@tool
def save_to_file(filename: str, content: str) -> str:
    """Save text content to a file with the given name."""
    target = (OUTPUT_DIR / filename).resolve()

    # Keep writes inside module_10 and forbid absolute paths or "../" escapes.
    if target.parent != OUTPUT_DIR:
        raise ValueError("filename must be a simple file name inside module_10")
    if target == Path(__file__).resolve():
        raise ValueError("refusing to overwrite the agent script")

    target.write_text(content, encoding="utf-8")
    return "Успішно збережено"


# --- LLM and ReAct agent ----------------------------------------------------

model = ChatOpenAI(
    model=MODEL,
    api_key=MODEL_API_KEY,
    base_url=BASE_URL,
    temperature=0.3,
)

SYSTEM_PROMPT = (
    "You are an autonomous research agent. Work step by step. "
    "Follow the user's request: find the needed information with the "
    "search_wikipedia tool, then write the requested text based only on what "
    "you found and save it with the save_to_file tool. "
    "Respect the requested topic, length, language and file name. "
    "Do not invent facts that are not in Wikipedia, and do not use Markdown. "
    f"Use search_wikipedia at most {MAX_SEARCH_ATTEMPTS} times. If the "
    "information cannot be found by then, stop and say that it could not be found."
)

# create_agent is the new home of LangGraph's create_react_agent.
agent = create_agent(
    model,
    tools=[search_wikipedia, save_to_file],
    system_prompt=SYSTEM_PROMPT,
)


def message_text(message: AIMessage) -> str:
    """Return a plain string for an AI message with string or block content."""
    if isinstance(message.content, str):
        return message.content.strip()
    parts = []
    for block in message.content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts).strip()


def stop_on_search_limit(attempts: int) -> None:
    """Print the guardrail message and stop the run."""
    print(
        f"\nGuardrail: перевищено ліміт пошуку "
        f"({attempts} > {MAX_SEARCH_ATTEMPTS})."
    )
    print(SEARCH_LIMIT_MESSAGE)


def run_agent(task: str) -> bool:
    """Run the agent. Return False if the search guardrail stopped it."""
    reset_search_attempts()
    inputs = {"messages": [("user", task)]}
    step = 0
    search_calls = 0

    for update in agent.stream(inputs, stream_mode="updates"):
        for node, data in update.items():
            messages = data.get("messages", []) if isinstance(data, dict) else []

            for message in messages:
                if isinstance(message, AIMessage):
                    if message.tool_calls:
                        step += 1
                        thought = message_text(message) or "(виклик інструмента)"
                        print(f"\n--- Крок {step} ---")
                        print(f"Thought: {thought}")

                        for call in message.tool_calls:
                            if call["name"] == "search_wikipedia":
                                search_calls += 1
                                if search_calls > MAX_SEARCH_ATTEMPTS:
                                    stop_on_search_limit(search_calls)
                                    return False

                            args = json.dumps(call["args"], ensure_ascii=False)
                            print(f"Action: {call['name']}")
                            print(f"Action Input: {args}")
                    else:
                        final_answer = message_text(message)
                        print("\nFinal Answer:")
                        print(final_answer)

                elif isinstance(message, ToolMessage):
                    print(f"Observation: {message.content}")

                    # Backstop in case the tool itself hit the limit.
                    if message.content == SEARCH_LIMIT_MESSAGE:
                        stop_on_search_limit(search_calls)
                        return False

    return True


def snapshot_files() -> dict[str, float]:
    """Return file names and modification times in the module_10 folder."""
    return {
        path.name: path.stat().st_mtime
        for path in OUTPUT_DIR.iterdir()
        if path.is_file()
    }


def report_changes(before: dict[str, float]) -> None:
    """Print the files the agent created or changed during the run."""
    after = snapshot_files()
    changed = [
        OUTPUT_DIR / name
        for name, mtime in after.items()
        if before.get(name) != mtime
    ]

    if not changed:
        print("\nАгент не створив і не змінив жодного файлу.")
        return

    for path in sorted(changed, key=lambda item: item.name):
        action = "оновлено" if path.name in before else "створено"
        print(f"\nФайл {action}: {path} ({path.stat().st_size} байт)")


def main() -> None:
    try:
        task = input(
            "Що знайти у Вікіпедії, скільки тексту написати і в який файл "
            "зберегти?\n> "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        print("\nВведення скасовано.")
        return

    if not task:
        print("Завдання не введено.")
        return

    before = snapshot_files()
    print(f"\nЗапит: {task}\n")

    if not run_agent(task):
        return

    report_changes(before)


if __name__ == "__main__":
    main()
