"""RAG-бот підтримки роутера (модуль 8): Ollama + LanceDB + LCEL.

Конвеєр:
    faq_router.txt
        -> RecursiveCharacterTextSplitter (чанки)
        -> OllamaEmbeddings(model="bge-m3")
        -> LanceDB (локальна векторна база)
        -> Retriever -> Prompt -> LLM (OpenRouter) -> StrOutputParser
        -> термінальний діалог (while True)

Запуск:
    ollama serve            # в окремому терміналі
    ollama pull bge-m3      # один раз
    python module_8/rag_router_bot.py

LLM: OpenRouter, безкоштовна модель NVIDIA Nemotron (як у модулях 5-6).
Ключ береться з ../.env (MODEL_API_KEY).
"""

import json
import os
from pathlib import Path

import lancedb
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_lancedb import LanceDB
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BASE_DIR = Path(__file__).resolve().parent
FAQ_PATH = BASE_DIR / "faq_router.txt"
DB_DIR = BASE_DIR / ".lancedb"
TABLE_NAME = "router_faq"

EMBEDDING_MODEL = "bge-m3"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4

MODEL_API_KEY = os.getenv("MODEL_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "nvidia/nemotron-3.5-super-vl:free"

REFUSAL = "Вибачте, я можу допомогти лише з налаштуванням роутера."

if not MODEL_API_KEY:
    raise SystemExit(
        "MODEL_API_KEY is not set. Put it in the .env file in the repo root."
    )


class RouterLanceDB(LanceDB):
    """LanceDB-конектор, який зберігає оригінальні метадані документів.

    langchain-lancedb 0.1.0 перезаписує metadata["source"] шляхом до бази,
    тому пошук виконується так само, але метадані читаються з рядка як є.
    """

    def similarity_search_with_score(
        self, query: str, k: int = 4, **kwargs
    ) -> list[tuple[Document, float]]:
        query_embedding = self._embedding_function.embed_query(query)
        table, _created = self._get_or_create_table()
        if table is None:
            return []

        results = table.search(query_embedding).limit(k).to_list()
        scored: list[tuple[Document, float]] = []
        for row in results:
            metadata = json.loads(row.get("metadata", "{}"))
            doc = Document(page_content=row["text"], metadata=metadata)
            scored.append((doc, float(row.get("_distance", 0.0))))
        return scored


def split_faq(text: str) -> list[str]:
    """Split the FAQ by sections so a heading stays with its instructions.

    The default splitter separates the "## Heading" line from the text below
    it, which breaks answers that need the whole section (for example reset).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    blocks = []
    for block in text.split("\n## "):
        block = block.strip()
        if block:
            blocks.append(block if block.startswith("ДОВІДНИК") else "## " + block)
    chunks: list[str] = []
    for block in blocks:
        chunks.extend(splitter.split_text(block))
    return chunks


def build_store(embeddings: OllamaEmbeddings) -> tuple[RouterLanceDB, int]:
    """Rebuild the vector table from faq_router.txt and return the store."""
    try:
        embeddings.embed_query("ping")
    except Exception as exc:
        raise SystemExit(
            "Cannot get embeddings from Ollama.\n"
            "1) Start the server: ollama serve\n"
            "2) Pull the model:   ollama pull bge-m3\n"
            f"Details: {exc}"
        ) from exc

    if not FAQ_PATH.exists():
        raise SystemExit(f"FAQ file not found: {FAQ_PATH}")

    chunks = split_faq(FAQ_PATH.read_text(encoding="utf-8"))

    texts = chunks
    metadatas = [
        {"source": FAQ_PATH.name, "chunk": index}
        for index in range(len(chunks))
    ]
    ids = [f"{FAQ_PATH.name}:{index}" for index in range(len(chunks))]

    db = lancedb.connect(DB_DIR)
    if TABLE_NAME in db.table_names():
        db.drop_table(TABLE_NAME)

    store = RouterLanceDB(
        embedding_function=embeddings,
        uri=str(DB_DIR),
        table_name=TABLE_NAME,
    )
    store.add_texts(texts, metadatas=metadatas, ids=ids)
    return store, len(texts)


def format_docs(docs: list[Document]) -> str:
    parts = []
    for number, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "faq_router.txt")
        chunk = doc.metadata.get("chunk", "?")
        parts.append(f"[Фрагмент {number}, {source}, чанк {chunk}]\n{doc.page_content}")
    return "\n\n".join(parts)


SYSTEM_PROMPT = """Ти — віртуальний асистент служби підтримки роутера. Відповідай ВИКЛЮЧНО українською мовою.

ЖОРСТКІ ПРАВИЛА:
1. Використовуй ЛИШЕ факти з наведеного нижче КОНТЕКСТУ. Не додавай жодних знань ззовні.
2. Не здогадуйся, не вигадуй, не узагальнюй і не відповідай на питання, яких немає в контексті.
3. Якщо в КОНТЕКСТІ немає прямої відповіді або запитання не стосується налаштування роутера, відповідай рівно одним реченням: "Вибачте, я можу допомогти лише з налаштуванням роутера."
4. Якщо запитання містить кілька частин і на кожну є факти в контексті, відповідай на всі частини.
5. Відповідай коротко, покроково, простим текстом без Markdown і без вигаданих номерів.

КОНТЕКСТ:
{context}"""

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])


def build_chain(store: RouterLanceDB) -> object:
    llm = ChatOpenAI(
        model=MODEL,
        api_key=MODEL_API_KEY,
        base_url=BASE_URL,
        temperature=0,
        # Модель спершу "думає", і reasoning-токени теж рахуються в ліміт.
        max_tokens=2000,
    )
    retriever = store.as_retriever(search_kwargs={"k": TOP_K})

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | rag_prompt
        | llm
        | StrOutputParser()
    )


def chat_loop(rag_chain) -> None:
    print("Бот підтримки роутера готовий. Введіть 'exit' для виходу.\n")
    while True:
        try:
            question = input("Ваше запитання: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "вихід"}:
            break

        answer = rag_chain.invoke(question).strip()
        print(f"\nБот: {answer or REFUSAL}\n")


def main() -> None:
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    store, chunk_count = build_store(embeddings)
    print(f"FAQ: {FAQ_PATH.name}, чанків у LanceDB: {chunk_count}\n")
    chat_loop(build_chain(store))


if __name__ == "__main__":
    main()


# ============================================================================
# ТЕСТУВАННЯ (реальний вивід терміналу)
# Команда:
#   printf 'Що робити, якщо горить червоний?\nЯк скинути роутер, і який номер підтримки?\nЯка висота Евересту?\nexit\n' \
#     | python module_8/rag_router_bot.py
#
# FAQ: faq_router.txt, чанків у LanceDB: 13
#
# Бот підтримки роутера готовий. Введіть 'exit' для виходу.
#
# Ваше запитання:
# Бот: 1. Перевірте, чи щільно вставлений кабель провайдера в порт WAN і чи не пошкоджений він.
# 2. Вимкніть роутер з розетки, зачекайте 30 секунд і увімкніть знову.
# 3. Зачекайте 2-3 хвилини після перезавантаження.
# 4. Уточніть у провайдера, чи немає аварії або планових робіт на вашій лінії.
# 5. Перевірте в веб-панелі, чи правильно вказані тип підключення та логін з паролем від провайдера.
# 6. Якщо індикатор залишається червоним, зателефонуйте до підтримки: 0 800 123 456.
#
# Ваше запитання:
# Бот: 1. Увімкніть роутер і зачекайте, поки він завантажиться.
# 2. Знайдіть на задній панелі отвір або кнопку Reset.
# 3. Натисніть і утримуйте Reset 10 секунд, поки всі індикатори не блимнуть одночасно.
# 4. Відпустіть кнопку. Роутер перезавантажиться, це триває 1-2 хвилини.
# 5. Після скидання назва Wi-Fi, пароль і налаштування інтернету повернуться до заводських. Вони вказані на наклейці знизу корпусу.
# 6. Зайдіть у веб-панель 192.168.0.1 і налаштуйте підключення до провайдера заново.
#
# Номер підтримки: 0 800 123 456.
#
# Ваше запитання:
# Бот: Вибачте, я можу допомогти лише з налаштуванням роутера.
#
# Ваше запитання:
# ============================================================================

