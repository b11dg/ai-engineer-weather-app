# Модуль 7. Семантический поиск по коду (Ollama + LanceDB)

> Это задание модуля 7. Обзор всех модулей есть в [корневом README](../README.md).

Скрипт читает Python-файлы из папки `my_project/`, режет их на чанки с учётом синтаксиса Python, считает локальные эмбеддинги моделью `bge-m3` через Ollama и складывает векторы в локальную LanceDB. Затем в терминале можно задавать вопросы к коду, и скрипт показывает два самых близких фрагмента вместе с именем файла.

- **API:** не нужен, всё работает локально
- **Модель:** `bge-m3` в [Ollama](https://ollama.com) (размерность эмбеддинга — 1024)
- **База:** [LanceDB](https://lancedb.com), локальная папка `module_7/.lancedb`
- **Библиотеки:** `langchain-ollama` (эмбеддинги), `langchain-text-splitters` (чанкинг), `langchain-lancedb` (коннектор), `lancedb`
- **Файлы:** [`code_explorer.py`](code_explorer.py), [`my_project/`](my_project)

## Почему LanceDB 0.25.3

VS Code предупреждает, что свежая LanceDB не работает на Intel Mac. Это правда: начиная с некоторых версий `lancedb` больше не публикует wheel под macOS x86_64, и pip пытается собрать пакет из исходников на Rust. Последняя версия с готовым колесом `macosx_10_15_x86_64` — **0.25.3**, она и зафиксирована в `requirements.txt`. На этой машине (macOS 12, Intel) база с ней работает, поэтому альтернативу искать не пришлось.

Пакет `langchain-lancedb` тоже зафиксирован на `0.1.0`: в нём есть особенность, из-за которой при поиске поле `metadata["source"]` затирается путём к базе. В скрипте это обходится маленьким подклассом `CodeLanceDB`, который читает метаданные из строки LanceDB как есть.

## Как устроен конвейер

```
my_project/*.py
      │  read_text()
      ▼
RecursiveCharacterTextSplitter.from_language(Language.PYTHON)
      │  чанки (chunk_size=600, chunk_overlap=80)
      ▼
OllamaEmbeddings(model="bge-m3")  →  вектор на 1024 числа
      │
      ▼
LanceDB: таблица code_chunks, метаданные {"source": "arena.py"}
      │
      ▼
similarity_search(query, k=2)  →  ТОП-2 фрагмента + имя файла
```

**Чанкинг.** `RecursiveCharacterTextSplitter.from_language(Language.PYTHON)` сначала старается резать по границам функций и классов, а не посреди строки. Размер чанка — 600 символов, перекрытие — 80 символов, чтобы куски не теряли контекст на стыках.

**Эмбеддинги.** `OllamaEmbeddings(model="bge-m3")` отправляет текст в локальный сервер Ollama. Модель `bge-m3` хорошо работает с multilingual-текстом и кодом, скачивается один раз (~1.2 ГБ) и хранится в `~/.ollama/models`.

**Загрузка.** Каждый чанк получает метаданные `{"source": "arena.py"}` или `{"source": "moderator_graph.py"}`. Перед загрузкой таблица удаляется и создаётся заново, поэтому повторный запуск не добавляет дубликаты.

**Поиск.** Запрос пользователя превращается в вектор той же моделью, LanceDB ищет ближайшие чанки по расстоянию (по умолчанию L2), скрипт печатает `k=2` результата и имя файла из метаданных.

## Запуск

Команды выполняются из корня проекта, окружение общее.

```bash
# 1. Виртуальное окружение и зависимости (если ещё не сделано)
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Ollama: сервер в отдельном терминале и модель (один раз)
ollama serve
ollama pull bge-m3

# 3. Запуск из корня проекта
python module_7/code_explorer.py
```

Скрипт сам проверяет, что Ollama отвечает и модель доступна. Если сервер не запущен, он завершится с подсказкой выполнить `ollama serve` и `ollama pull bge-m3`.

Пример сессии:

```
Chunking and embedding:
  arena.py: 10 chunks
  moderator_graph.py: 13 chunks

Stored 23 chunks in .../module_7/.lancedb
Що ви хочете знайти у коді? (або 'exit' для виходу): Як ми звертаємося до API?

--- Результат 1 | файл: moderator_graph.py ---
if not MODEL_API_KEY:
    raise SystemExit("MODEL_API_KEY is not set. Put it in the .env file in the repo root.")

classifier_model = ChatOpenAI(
    model=MODEL,
    api_key=MODEL_API_KEY,
    base_url=BASE_URL,
    temperature=0,
)
answer_model = ChatOpenAI(
    model=MODEL,
    api_key=MODEL_API_KEY,
    base_url=BASE_URL,
    temperature=0.7,
)

--- Результат 2 | файл: arena.py ---
API:    OpenRouter (key in ../.env as MODEL_API_KEY)
Model:  NVIDIA Nemotron 3 Ultra, free tier (no credits charged)
...
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

Що ви хочете знайти у коді? (або 'exit' для виходу): exit
```

## Что лежит в my_project

В `my_project/` скопированы два небольших скрипта из предыдущих модулей:

- `arena.py` — temperature arena из модуля 2 (10 чанков);
- `moderator_graph.py` — граф модерации комментариев из модуля 6 (13 чанков).

Скрипт читает все `*.py` из этой папки, поэтому туда можно положить другие файлы и перезапустить `code_explorer.py`.

## Замечания

- Папка `module_7/.lancedb/` создаётся автоматически и добавлена в `.gitignore`: база локальная, в репозиторий она не попадает.
- Для модуля не нужен ключ OpenRouter и вообще интернет после того, как модель `bge-m3` скачана.
- Первый запуск дольше остальных: Ollama загружает модель в память, а скрипт считает эмбеддинги для всех чанков.
