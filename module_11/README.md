# Модуль 11. Startup Team: супервізор і два агенти на LangGraph

> Это задание модуля 11. Обзор всех модулей есть в [корневом README](../README.md).

Мультиагентная система из трёх LLM-ролей. Пользователь задаёт бизнес-идею, а скрипт спрашивает её при запуске, **Architect** описывает техническую структуру (классы, функции, логику, обработку ошибок) и не пишет код, **Coder** пишет Python-код строго по плану Architect, а **Supervisor** — LLM-менеджер, который решает, кто говорит следующим: `Architect -> Coder -> FINISH`. Все роли собраны в один `StateGraph`.

- **API:** [OpenRouter](https://openrouter.ai) через `langchain-openai` (`ChatOpenAI` с `base_url` OpenRouter)
- **Модель:** NVIDIA Nemotron 3 Ultra 550B A55B, бесплатная версия (`nvidia/nemotron-3-ultra-550b-a55b:free`)
- **Граф:** LangGraph `StateGraph` с условным ребром от Supervisor
- **Python:** 3.11+ (в корневом `venv` используется Python 3.15)
- **Библиотеки:** `langgraph`, `langchain-core`, `langchain-openai`, `pydantic`
- **Файл:** [`startup_team.py`](startup_team.py)

## Как работает

```text
START
  │
  ▼
supervisor ──► выбирает следующего
  │
  ├── "Architect" ──► architect ──► план ──┐
  │                                        │
  ├── "Coder"     ──► coder     ──► код ───┤
  │                                        ▼
  │                                   supervisor
  │                                        │
  └────────────────────────────────────────┘
  │
  └── "FINISH" ──► END ──► история сообщений и финальный код
```

После каждого рабочего агента граф возвращается к Supervisor. Тот видит всю историю сообщений (план Architect и код Coder) и решает, что делать дальше. Когда код готов, Supervisor выбирает `FINISH`, граф завершается, скрипт печатает историю и отдельно финальный код.

## Состояние графа

```python
class TeamState(TypedDict):
    goal: str
    messages: Annotated[list[AnyMessage], add_messages]
    next: str
    worker_turns: int
```

- `goal` — бизнес-идея пользователя;
- `messages` — общая история; `add_messages` дописывает сообщения узлов, а не заменяет список;
- `next` — последнее решение Supervisor (`Architect`, `Coder` или `FINISH`);
- `worker_turns` — счётчик вызовов рабочих агентов для защиты от бесконечного цикла.

## Агент 1: Architect

Системный промпт (по заданию):

```text
Ти Software Architect. Твоя задача - прочитати бізнес-ідею і скласти чітку
технічну структуру: які функції треба написати і яку логіку використати.
Ти не пишеш код.
```

Узел получает историю и цель, возвращает план обычным текстом и добавляет его в историю как `AIMessage(name="Architect")`. В промпте дополнительно просят описать классы, функции, структуры данных, шаги игры и обработку ошибок — без единой строки кода.

## Агент 2: Coder

Системный промпт (по заданию):

```text
Ти Senior Python Developer. Твоя задача - писати код виключно на основі
архітектурного плану від Архітектора. Нічого не придумуй сам.
```

Coder видит в истории план Architect и обязан следовать ему. Он возвращает полный Python-код в одном блоке кода и короткую инструкцию запуска. Результат добавляется как `AIMessage(name="Coder")`.

## Supervisor

Supervisor — это отдельный LLM с `temperature=0`, который не пишет текст для пользователя, а возвращает структурированное решение через `with_structured_output`:

```python
class Route(BaseModel):
    next: Literal["Architect", "Coder", "FINISH"]
```

Правила в системном промпте:

1. плана Architect ещё нет — выбрать `Architect`;
2. план есть, кода Coder нет — выбрать `Coder`;
3. код есть — выбрать `FINISH`.

Для надёжности с бесплатной моделью в коде есть две страховки:

- **Порядок ролей.** Если модель выбрала `Coder` раньше плана или `FINISH` раньше кода, узел исправляет решение на ожидаемое: `Architect -> Coder -> FINISH` (`expected_next()`).
- **Лимит шагов.** После `MAX_WORKER_TURNS = 6` вызовов рабочих агентов Supervisor принудительно завершает граф.

Каждое решение Supervisor тоже пишется в историю как `AIMessage(name="Supervisor")`, чтобы в консоли было видно, кому передали слово.

## Сборка графа

```python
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
```

Условное ребро `route()` читает `state["next"]` и возвращает имя следующего узла или `END`. Оба рабочих узла возвращаются к Supervisor, как требует задание.

## Запуск

Команды выполняются из корня проекта.

```bash
# 1. Активировать общее окружение
source venv/bin/activate

# 2. Установить зависимости (langgraph и langchain-openai уже в requirements.txt)
pip install -r requirements.txt

# 3. Запустить: скрипт спросит, что создать
python module_11/startup_team.py

# или передать идею аргументом, без интерактивного вопроса
python module_11/startup_team.py "Я хочу консольну гру 'Хрестики-нулики' на Python."
```

В интерактивном режиме скрипт задаёт один вопрос:

```text
Що створити? Опишіть гру, програму або іншу ідею:
> Я хочу консольну гру 'Хрестики-нулики' на Python.
```

Ответ пользователя становится `goal`, который попадает в состояние графа и в промпты обоих агентов. Пустая идея отменяет запуск.

Аргумент командной строки нужен для неинтерактивного запуска (например, в тестах): тогда скрипт не задаёт вопроса и использует переданный текст как цель.

## Тестовый запуск

Ниже — реальный запуск скрипта на цели из задания (текст плана и кода сокращён). Идея введена в ответ на вопрос скрипта.

```text
Мета: Я хочу консольну гру 'Хрестики-нулики' на Python.

Supervisor -> Architect

=== Architect ===
### Технічний план: Консольна гра «Хрестики-нулики» (Python)
1. Model — стан дошки, правила перемоги, валідація ходів.
2. View — рендеринг дошки в консолі, повідомлення, запит вводу.
3. Controller — головний цикл гри, координація гравців, обробка помилок.
...
Класи: Board, GameEngine, ConsoleView, InputParser, GameLoop.
...

Supervisor -> Coder
```

```python
"""Консольна гра «Хрестики-нулики» (Tic-Tac-Toe)."""
...
class Board:
    def make_move(self, coords, symbol) -> bool: ...
    def check_winner(self, symbol) -> bool: ...
...
def main():
    GameLoop().run()

if __name__ == "__main__":
    main()
```

```text
Supervisor -> FINISH

=== Історія повідомлень ===
[User]       Я хочу консольну гру 'Хрестики-нулики' на Python.
[Supervisor] Рішення супервізора: Architect.
[Architect]  ...технічний план...
[Supervisor] Рішення супервізора: Coder.
[Coder]      ...повний Python-код...
[Supervisor] Рішення супервізора: FINISH.

=== Фінальний код ===
...повний код гри...
```

В консоли видно ровно тот сценарий, который требует задание: сначала Architect описывает классы и логику, затем Coder генерирует готовый код, затем Supervisor завершает работу и скрипт печатает историю сообщений и финальный код.

## Ограничения

- Нужен доступ к OpenRouter; бесплатная модель может быть медленной и иногда ошибаться в выборе роли, поэтому включены страховки Supervisor.
- Качество плана и кода зависит от выбранной бесплатной модели.
- Скрипт только печатает сгенерированный код и не сохраняет его в файл: тест из задания требует вывести историю или финальный результат в консоль.
- `MAX_WORKER_TURNS` ограничивает число шагов, чтобы граф не зациклился при неверных решениях Supervisor.
