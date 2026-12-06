"""
Startup team (module 11): a LangGraph supervisor with two worker agents.

The supervisor is an LLM manager that decides who speaks next:

    START -> supervisor -> (Architect) -> supervisor
                        -> (Coder)     -> supervisor
                        -> (FINISH)    -> END

Architect reads the business idea and writes a technical plan (classes,
functions, logic) and never writes code. Coder writes Python code only from
the Architect's plan. After each worker the result goes back to the
supervisor, which then picks the next step or finishes the run.

Run (the script asks what to build):
    python module_11/startup_team.py
    python module_11/startup_team.py "Я хочу консольну гру 'Хрестики-нулики' на Python."

API:    OpenRouter via langchain-openai (key in ../.env as MODEL_API_KEY)
Model:  NVIDIA Nemotron 3 Ultra 550B A55B, free tier
"""

import os
import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MODEL_API_KEY = os.getenv("MODEL_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

if not MODEL_API_KEY:
    raise SystemExit("MODEL_API_KEY is not set. Put it in the .env file in the repo root.")

# Hard stop: the supervisor may loop, so the graph ends after this many
# worker calls in one run.
MAX_WORKER_TURNS = 6

# --- LLMs: one per role so each role has its own prompt and settings --------

supervisor_model = ChatOpenAI(
    model=MODEL,
    api_key=MODEL_API_KEY,
    base_url=BASE_URL,
    temperature=0,
)
architect_model = ChatOpenAI(
    model=MODEL,
    api_key=MODEL_API_KEY,
    base_url=BASE_URL,
    temperature=0.3,
)
coder_model = ChatOpenAI(
    model=MODEL,
    api_key=MODEL_API_KEY,
    base_url=BASE_URL,
    temperature=0,
)

# --- State ------------------------------------------------------------------

class TeamState(TypedDict):
    goal: str
    messages: Annotated[list[AnyMessage], add_messages]
    next: str
    worker_turns: int


# --- Supervisor -------------------------------------------------------------

class Route(BaseModel):
    """The supervisor's decision about who speaks next."""

    next: Literal["Architect", "Coder", "FINISH"] = Field(
        description="Architect - скласти план; Coder - написати код; FINISH - робота завершена."
    )


SUPERVISOR_PROMPT = (
    "Ти менеджер команди з двох агентів: Architect і Coder. "
    "Architect складає технічний план за бізнес-ідеєю. "
    "Coder пише код виключно за цим планом. "
    "Твоя задача - вирішити, хто говорить наступним.\n"
    "Правила:\n"
    "1. Якщо Architect ще не надав план - обери Architect.\n"
    "2. Якщо план Architect уже є, але Coder ще не надав код - обери Coder.\n"
    "3. Якщо Coder уже надав код - обери FINISH.\n"
    "Не вибирай Coder раніше, ніж Architect закінчив план."
)

supervisor_prompt = ChatPromptTemplate.from_messages([
    ("system", SUPERVISOR_PROMPT),
    MessagesPlaceholder("messages"),
])

supervisor_chain = supervisor_prompt | supervisor_model.with_structured_output(Route)


def has_message_from(state: TeamState, name: str) -> bool:
    """Return True if a worker with this name already answered in the history."""
    return any(getattr(message, "name", None) == name for message in state["messages"])


def expected_next(state: TeamState) -> str:
    """Deterministic order of the team, used as a fallback for the supervisor."""
    if not has_message_from(state, "Architect"):
        return "Architect"
    if not has_message_from(state, "Coder"):
        return "Coder"
    return "FINISH"


def supervisor_node(state: TeamState) -> dict:
    """Ask the manager LLM who speaks next and store the decision."""
    if state["worker_turns"] >= MAX_WORKER_TURNS:
        return {"next": "FINISH"}

    try:
        decision = supervisor_chain.invoke({"messages": state["messages"]}).next
    except Exception as exc:
        print(f"Supervisor: помилка LLM ({exc}), використовую порядок Architect -> Coder -> FINISH.")
        decision = expected_next(state)

    # Keep the flow correct even if the model picks an impossible step.
    if decision == "Coder" and not has_message_from(state, "Architect"):
        decision = "Architect"
    if decision == "FINISH" and expected_next(state) != "FINISH":
        decision = expected_next(state)
    if state["worker_turns"] >= MAX_WORKER_TURNS:
        decision = "FINISH"

    print(f"\nSupervisor -> {decision}")
    return {
        "next": decision,
        "messages": [AIMessage(content=f"Рішення супервізора: {decision}.", name="Supervisor")],
    }


# --- Agent 1: Architect -----------------------------------------------------

ARCHITECT_PROMPT = (
    "Ти Software Architect. Твоя задача - прочитати бізнес-ідею і скласти "
    "чітку технічну структуру: які функції треба написати і яку логіку "
    "використати. Ти не пишеш код.\n"
    "Опиши план простою мовою: класи, функції, структури даних, основні "
    "кроки гри та обробку помилок. Без жодного рядка коду."
)

architect_prompt = ChatPromptTemplate.from_messages([
    ("system", ARCHITECT_PROMPT),
    MessagesPlaceholder("messages"),
    ("human", "Склади технічний план для цієї мети: {goal}"),
])

architect_chain = architect_prompt | architect_model | StrOutputParser()


def architect_node(state: TeamState) -> dict:
    """Write the technical plan from the business idea."""
    plan = architect_chain.invoke({
        "goal": state["goal"],
        "messages": state["messages"],
    }).strip()

    print("\n=== Architect ===")
    print(plan)

    return {
        "messages": [AIMessage(content=plan, name="Architect")],
        "worker_turns": state["worker_turns"] + 1,
    }


# --- Agent 2: Coder ---------------------------------------------------------

CODER_PROMPT = (
    "Ти Senior Python Developer. Твоя задача - писати код виключно на основі "
    "архітектурного плану від Архітектора. Нічого не придумуй сам.\n"
    "Реалізуй усі класи та функції з плану, додай точку входу, щоб гру можна "
    "було запустити командою python <файл>. Поверни повний робочий Python-код "
    "в одному блоці ```python ... ``` і коротко поясни, як його запустити."
)

coder_prompt = ChatPromptTemplate.from_messages([
    ("system", CODER_PROMPT),
    MessagesPlaceholder("messages"),
    ("human", "Напиши код за планом Architect для мети: {goal}"),
])

coder_chain = coder_prompt | coder_model | StrOutputParser()


def coder_node(state: TeamState) -> dict:
    """Write Python code strictly from the Architect's plan."""
    code = coder_chain.invoke({
        "goal": state["goal"],
        "messages": state["messages"],
    }).strip()

    print("\n=== Coder ===")
    print(code)

    return {
        "messages": [AIMessage(content=code, name="Coder")],
        "worker_turns": state["worker_turns"] + 1,
    }


# --- Conditional edge: who is next -----------------------------------------

def route(state: TeamState) -> str:
    """Map the supervisor's decision to the next node."""
    if state["next"] == "FINISH":
        return END
    return state["next"]


# --- Graph ------------------------------------------------------------------

builder = StateGraph(TeamState)

builder.add_node("supervisor", supervisor_node)
builder.add_node("architect", architect_node)
builder.add_node("coder", coder_node)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges(
    "supervisor",
    route,
    {
        "Architect": "architect",
        "Coder": "coder",
        END: END,
    },
)
builder.add_edge("architect", "supervisor")
builder.add_edge("coder", "supervisor")

graph = builder.compile()


# --- Console output ---------------------------------------------------------

def message_label(message: AnyMessage) -> str:
    """Return a readable author name for a message."""
    return getattr(message, "name", None) or message.type


def print_history(messages: list[AnyMessage]) -> None:
    """Print the full message history in order."""
    print("\n=== Історія повідомлень ===")
    for message in messages:
        print(f"\n[{message_label(message)}]")
        print(message.content)


def final_code(messages: list[AnyMessage]) -> str:
    """Return the last code produced by the Coder."""
    for message in reversed(messages):
        if getattr(message, "name", None) == "Coder" and isinstance(message.content, str):
            return message.content
    return ""


def ask(question: str) -> str:
    """Read one answer from the terminal, cancelling the run on EOF/Ctrl+C."""
    try:
        return input(question).strip()
    except (EOFError, KeyboardInterrupt):
        print("\nВведення скасовано.")
        raise SystemExit(1)


def read_goal() -> str:
    """Ask the user what to build.

    An argument after the script name is accepted as a non-interactive
    alternative, for example in tests:
        python module_11/startup_team.py "Калькулятор на Python"
    """
    idea = " ".join(sys.argv[1:]).strip()
    if idea:
        return idea

    idea = ask(
        "Що створити? Опишіть гру, програму або іншу ідею:\n> "
    )
    if not idea:
        print("Ідею не введено.")
        raise SystemExit(1)

    return idea


def main() -> None:
    goal = read_goal()
    print(f"\nМета: {goal}\n")

    initial_state: TeamState = {
        "goal": goal,
        "messages": [HumanMessage(content=goal, name="User")],
        "next": "",
        "worker_turns": 0,
    }

    final_state = graph.invoke(initial_state)

    print_history(final_state["messages"])

    code = final_code(final_state["messages"])
    print("\n=== Фінальний код ===")
    print(code or "Coder не надав код.")


if __name__ == "__main__":
    main()
