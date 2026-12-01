# Модуль 9. Advanced RAG: step-back rewriting и reranking (LanceDB + Flashrank)

> Это задание модуля 9. Обзор всех модулей есть в [корневом README](../README.md).

Скрипт строит небольшой RAG-пайплайн по 15 коротким фактам истории Apple. Запрос пользователя сначала переписывается отдельной LCEL-цепочкой в «энциклопедический» поисковый запрос, затем переписанный запрос идёт в `ContextualCompressionRetriever`: LanceDB достаёт 10 кандидатов, а `FlashrankRerank` оставляет 3 самых релевантных. Финальная LLM отвечает только по этому контексту.

- **API:** [OpenRouter](https://openrouter.ai) через `langchain-openai`
- **Модель:** NVIDIA Nemotron 3.5 Super VL, бесплатная версия (`nvidia/nemotron-3.5-super-vl:free`)
- **Эмбеддинги:** `bge-m3` в [Ollama](https://ollama.com) (локально, 1024 измерения)
- **База:** [LanceDB](https://lancedb.com), локальная папка `module_9/.lancedb`
- **Реранкер:** `FlashrankRerank` с моделью `ms-marco-MiniLM-L-12-v2` (локально, без API-ключа)
- **Python:** 3.12 в отдельном окружении `module_9/venv`
- **Библиотеки:** `langchain-core` (LCEL), `langchain-openai`, `langchain-ollama`, `langchain-classic` (`ContextualCompressionRetriever`), `langchain-community` (`FlashrankRerank`), `flashrank`, `langchain-lancedb`, `lancedb`
- **Файлы:** [`pro_rag.py`](pro_rag.py), [`requirements.txt`](requirements.txt)

## Почему отдельное окружение Python 3.12

`FlashrankRerank` — это обёртка LangChain над бесплатным пакетом `flashrank`. Сам `flashrank` запускает cross-encoder модель локально через `onnxruntime`.

В корневом `venv` этого проекта Python 3.15 на macOS Intel. Для такой комбинации на PyPI нет wheel `onnxruntime`, поэтому `pip install flashrank` падает с `No matching distribution found for onnxruntime`. На Python 3.12 wheel есть, и `FlashrankRerank` работает.

Поэтому у модуля 9 отдельное окружение:

```bash
python3.12 -m venv module_9/venv
module_9/venv/bin/pip install -r module_9/requirements.txt
```

Скрипт при этом остаётся устойчивым к среде: `build_reranker()` сначала пробует `FlashrankRerank`, а если `flashrank`/`onnxruntime` недоступны, включает запасной `LLMRerank`. Это тот же интерфейс `BaseDocumentCompressor`, но ранжирование делает бесплатная модель OpenRouter. Основной режим для этого модуля — Flashrank в `module_9/venv`.

## Корпус фактов

В `FACTS` лежат 15 коротких фактов:

1. Apple Computer, Inc. основана 1 апреля 1976 года Стивом Джобсом, Стивом Возняком и Рональдом Уэйном в Купертино, Калифорния.
2. Первым продуктом Apple стал Apple I — компьютер, разработанный Стивом Возняком и выпущенный в 1976 году за 666,66 доллара.
3. Apple II, представленный в 1977 году, стал одним из первых успешных массовых персональных компьютеров.
4. Apple стала публичной компанией 12 декабря 1980 года.
5. Macintosh вышел 24 января 1984 года и стал первым массовым компьютером с графическим интерфейсом.
6. Стив Джобс покинул Apple в 1985 году и вернулся в 1997 году.
7. Apple представила iPod в 2001 году, iPhone — в 2007 году, iPad — в 2010 году.
8. MacBook Air был представлен в 2008 году.
9. Первый Apple Store открылся в 2001 году в Тайсонс-Корнер, Вирджиния.
10. Тим Кук стал генеральным директором Apple в 2011 году, сменив Стива Джобса.
11. Кампус Apple Park открылся в Купертино в 2017 году.
12. Apple Watch был выпущен в 2015 году.
13. Apple Lisa вышла в 1983 году и была одним из первых компьютеров с графическим интерфейсом, но коммерчески провалилась.
14. Реклама Apple «1984» во время Супербоула представила Macintosh.
15. Apple приобрела NeXT в 1996 году, что помогло вернуть Стива Джобса.

Для тестового вопроса «Коли вони випустили свій перший комп'ютер?» точный ответ — факт 2: Apple I, 1976 год.

## Как устроен конвейер

```
user_question
      │
      ▼
rewrite_chain: REWRITE_PROMPT | llm | StrOutputParser()
      │  "Коли вони випустили...?" -> "Коли компанія Apple випустила...?"
      ▼
compression_retriever
      ├── base_retriever: LanceDB, k=10
      └── FlashrankRerank, top_n=3
      │
      ▼
answer_chain: ANSWER_PROMPT | llm | StrOutputParser()
      │
      ▼
answer
```

## Step-back rewriting

Вместо готового `MultiQueryRetriever` используется своя LCEL-цепочка:

```python
rewrite_chain = REWRITE_PROMPT | llm | StrOutputParser()
```

Пользовательский prompt из задания:

```text
Користувач задав питання: {question}. Перепиши його так, щоб воно звучало
як ідеальний пошуковий запит для енциклопедії. Поверни ТІЛЬКИ текст нового запиту.
```

В `REWRITE_PROMPT` добавлено системное сообщение: база знаний посвящена истории Apple, а запросы нужно переписывать на украинском. Это нужно из-за местоимения «вони»: без подсказки модель не знает, о какой компании идёт речь. С подсказкой запрос превращается, например, в:

```text
Коли компанія Apple випустила свій перший комп'ютер?
```

или:

```text
Дата випуску першого комп'ютера Apple
```

Оба варианта ведут к факту про Apple I.

## Reranking

`ContextualCompressionRetriever` получает базовый retriever и компрессор:

```python
compression_retriever = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=store.as_retriever(search_kwargs={"k": 10}),
)
```

- `CANDIDATE_K = 10` — сколько кандидатов достаёт LanceDB.
- `RERANK_TOP_N = 3` — сколько документов оставляет `FlashrankRerank`.
- `FLASHRANK_MODEL = "ms-marco-MiniLM-L-12-v2"` — локальная cross-encoder модель.

Модель по умолчанию у `FlashrankRerank` — мультиязычная `ms-marco-MultiBERT-L-12`. На коротких украинских фактах она выдавала почти одинаковые scores (около `0.999`) всем документам и выбирала не тот факт. Английская `ms-marco-MiniLM-L-12-v2` на этом корпусе ранжирует правильно: Apple I попадает на первое место. Поэтому модель задаётся явно.

Flashrank работает полностью локально и не требует API-ключа. Первый запуск скачивает модель (около 22 МБ) в кэш.

## LanceDB

Таблица `apple_history` пересоздаётся при каждом запуске, поэтому повторный старт не добавляет дубликаты. Класс `ProLanceDB` — тот же обход, что в модулях 7–8: `langchain-lancedb 0.1.0` при поиске затирает `metadata["source"]`, поэтому метаданные читаются из строки LanceDB как есть.

`module_9/.lancedb/` создаётся автоматически и игнорируется Git.

## Запуск

Команды выполняются из корня проекта.

```bash
# 1. Ollama: сервер в отдельном терминале и модель (один раз)
ollama serve
ollama pull bge-m3

# 2. Python 3.12 venv для модуля 9 (один раз)
python3.12 -m venv module_9/venv
module_9/venv/bin/pip install -r module_9/requirements.txt

# 3. Ключ OpenRouter в корневом .env
# MODEL_API_KEY=sk-or-...

# 4. Запуск
module_9/venv/bin/python module_9/pro_rag.py
module_9/venv/bin/python module_9/pro_rag.py --query "Коли Apple представила iPhone?"
module_9/venv/bin/python module_9/pro_rag.py --interactive
```

Если в PATH нет команды `python`, используйте полный путь `module_9/venv/bin/python`.

## CLI

- Без флагов запускается тестовый вопрос из задания: «Коли вони випустили свій перший комп'ютер?».
- `--query "..."` — один свой вопрос.
- `--interactive` — диалог в терминале; для выхода введите `exit`, `quit` или `вихід`.

## Тестирование (реальный запуск)

```text
LanceDB: 15 фактів про Apple, кандидатів k=10

Реранкер: FlashrankRerank

ОРИГІНАЛЬНИЙ ЗАПИТ: Коли вони випустили свій перший комп'ютер?
ПЕРЕПИСАНИЙ ЗАПИТ: Коли компанія Apple випустила свій перший комп'ютер?

ВІДІБРАНО РЕРАНКЕРОМ (3):
  1. Першим продуктом Apple став Apple I — комп'ютер, розроблений Стівом Возняком і випущений у 1976 році за ціною 666,66 долара.
  2. Apple Lisa вийшла у 1983 році й була однією з перших комп'ютерів із графічним інтерфейсом, але комерційно провалилася.
  3. Apple II, представлений у 1977 році, став одним із перших успішних масових персональних комп'ютерів.

ВІДПОВІДЬ: Першим комп'ютером компанії став Apple I, який випустили у 1976 році.
```

Реранкер отсеял лишние факты (основание компании, публичное размещение, Apple Store и т. п.) и оставил Apple I первым. Финальная модель ответила ровно по контексту: Apple I, 1976 год.

## Замечания

- Нужны одновременно Ollama (эмбеддинги) и ключ OpenRouter (переписывание, реранкинг fallback и финальный ответ).
- `max_tokens=2000`: Nemotron сначала генерирует reasoning-токены, и они считаются в лимит.
- Бесплатная модель может по-разному формулировать переписанный запрос, но смысл и ответ сохраняются.
- `langchain-community` помечен как deprecated и печатает `DeprecationWarning` при импорте `FlashrankRerank`; на работу это не влияет.
- Запасной `LLMRerank` нужен только для окружений без `flashrank`/`onnxruntime`; в `module_9/venv` используется настоящий `FlashrankRerank`.
- `module_9/venv/`, `module_9/.lancedb/` и `__pycache__/` не попадают в репозиторий.
