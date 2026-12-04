# Модуль 10. Research-агент: ReAct, Wikipedia и сохранение в файл

> Это задание модуля 10. Обзор всех модулей есть в [корневом README](../README.md).

Скрипт принимает задание в терминале: что найти в Википедии, сколько текста написать и в какой файл сохранить результат. Дальше автономный ReAct-агент сам решает, какие инструменты вызвать: ищет статью, пишет текст по найденному материалу и сохраняет его на диск.

- **API:** [OpenRouter](https://openrouter.ai) через `langchain-openai` (`ChatOpenAI` с `base_url` OpenRouter)
- **Модель:** NVIDIA Nemotron 3 Ultra 550B A55B, бесплатная версия (`nvidia/nemotron-3-ultra-550b-a55b:free`)
- **Агент:** `langchain.agents.create_agent` — новый дом `langgraph.prebuilt.create_react_agent`, тот же ReAct-цикл на LangGraph
- **Инструменты:** `search_wikipedia` (Википедия) и `save_to_file` (запись текста)
- **Python:** 3.11+ (в корневом `venv` используется Python 3.15)
- **Библиотеки:** `langchain`, `langchain-core`, `langchain-openai`, `wikipedia`
- **Файл:** [`research_agent.py`](research_agent.py)

## Как работает

```text
input(): тема, объём текста, имя файла
        │
        ▼
create_agent (ReAct)
        │
        ├── search_wikipedia(query) ──► summary статьи из Википедии
        │
        ├── search_wikipedia(...)     (если нужен ещё один запрос)
        │
        └── save_to_file(filename, content) ──► module_10/<filename>
        │
        ▼
report_changes(): какие файлы созданы или обновлены
```

Агент не получает готовый ответ: он сам выбирает поисковые запросы по заданию пользователя. Количество текста и имя файла тоже берутся из задания.

## Инструмент 1: поиск в Википедии

```python
@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for an article and return a short summary of it."""
    ...
    return wikipedia.summary(
        query,
        sentences=5,
        auto_suggest=True,
        redirect=True,
    )
```

Библиотека `wikipedia` возвращает короткое summary статьи. Ошибки обрабатываются отдельно:

- `DisambiguationError` — запрос неоднозначный, агенту возвращается список вариантов;
- `PageError` — статья не найдена;
- любое другое исключение — текст ошибки, чтобы агент мог попробовать другой запрос.

## Инструмент 2: запись в файл

```python
@tool
def save_to_file(filename: str, content: str) -> str:
    """Save text content to a file with the given name."""
    ...
    target.write_text(content, encoding="utf-8")
    return "Успішно збережено"
```

Файл создаётся в папке `module_10/`, рядом со скриптом. В целях безопасности инструмент:

- не принимает абсолютные пути и `../`;
- не разрешает выйти за пределы `module_10/`;
- отказывается перезаписывать сам `research_agent.py`.

## ReAct-агент

Агент собирается через `create_agent` из `langchain.agents`:

```python
from langchain.agents import create_agent

agent = create_agent(
    model,
    tools=[search_wikipedia, save_to_file],
    system_prompt=SYSTEM_PROMPT,
)
```

В LangGraph 1.x прежний `langgraph.prebuilt.create_react_agent` помечен как deprecated и перенесён в `langchain.agents.create_agent`. Это тот же ReAct-цикл на LangGraph, поэтому проект использует новый импорт без предупреждений Pylance.

Системный промпт просит агента:

- следовать теме, объёму, языку и имени файла из задания;
- писать только по найденным фактам;
- не использовать Markdown;
- делать не больше 5 поисковых попыток.

Логика выполнения выводится в консоль через `agent.stream(..., stream_mode="updates")`:

```text
Thought: ...
Action: search_wikipedia
Action Input: {"query": "..."}
Observation: ...
```

У моделей с tool calling текст `Thought` часто пустой, потому что решение уже выражено в `tool_calls`. В этом случае скрипт печатает `Thought: (виклик інструмента)`.

## Guardrails: лимит поисковых попыток

В скрипте задан лимит:

```python
MAX_SEARCH_ATTEMPTS = 5
```

Он проверяется на двух уровнях.

1. **Внутри инструмента.** `search_wikipedia` считает вызовы в `_search_attempts`. После 5 попыток инструмент больше не обращается к Википедии и возвращает `"Не удалось найти такую информацию."`.
2. **В потоке агента.** `run_agent()` считает вызовы `search_wikipedia` в сообщениях модели. Если должна выполниться 6-я попытка, агент останавливается до её выполнения и печатает:

```text
Guardrail: перевищено ліміт пошуку (6 > 5).
Не удалось найти такую информацию.
```

После срабатывания guardrail файл не сохраняется. Счётчик сбрасывается перед каждым новым запуском. Если нужен лимит 10, достаточно изменить `MAX_SEARCH_ATTEMPTS`.

## Ввод задания

При запуске скрипт спрашивает:

```text
Що знайти у Вікіпедії, скільки тексту написати і в який файл зберегти?
```

Пример задания:

```text
Найди в Википедии информацию о компании SpaceX. Напиши 2 абзаца и сохрани в файл spacex_report.txt
```

После работы агент не привязан к конкретному имени файла: скрипт снимает список файлов в `module_10/` до запуска, сравнивает его после и печатает созданные или обновлённые файлы.

## Запуск

Команды выполняются из корня проекта.

```bash
# 1. Активировать общее окружение
source venv/bin/activate

# 2. Установить зависимости (wikipedia и langchain уже в requirements.txt)
pip install -r requirements.txt

# 3. Запустить агента
python module_10/research_agent.py
```

Пример сессии:

```text
Що знайти у Вікіпедії, скільки тексту написати і в який файл зберегти?
> Найди в Википедии информацию о компании SpaceX. Напиши 2 абзаца и сохрани в файл spacex_report.txt.

Запит: Найди в Википедии информацию о компании SpaceX. ...

--- Крок 1 ---
Thought: (виклик інструмента)
Action: search_wikipedia
Action Input: {"query": "SpaceX"}
Observation: Space Exploration Technologies Corp. ...

--- Крок 2 ---
Thought: (виклик інструмента)
Action: save_to_file
Action Input: {"filename": "spacex_report.txt", "content": "..."}
Observation: Успішно збережено

Final Answer:
Информация о SpaceX найдена, текст сохранён в файл spacex_report.txt.

Файл створено: /.../module_10/spacex_report.txt (2269 байт)
```

Точный текст эссе и количество шагов зависят от модели и задания.

## Ограничения

- Для поиска нужен доступ к Википедии.
- Бесплатная модель OpenRouter может отвечать медленно или иметь ограничения по частоте запросов.
- Качество текста зависит от выбранной бесплатной модели.
- `save_to_file` пишет только в `module_10/` и не может перезаписать скрипт агента.
- Лимит поисков действует в рамках одного запуска и не сохраняется между запусками.
