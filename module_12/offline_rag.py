"""Офлайн RAG на Ollama (модуль 12): приватний файл + LanceDB + локальна LLM.

Конвеєр:
    private_data.txt
        -> RecursiveCharacterTextSplitter (чанки)
        -> OllamaEmbeddings(model="bge-m3")
        -> LanceDB (локальна векторна база, module_12/.lancedb)
        -> Retriever -> Prompt -> ChatOllama -> StrOutputParser
        -> термінальний діалог (while True)

Запуск:
    ollama serve                 # в окремому терміналі
    ollama pull bge-m3           # один раз (~1.2 ГБ)
    ollama pull llama3.2         # один раз (~2.0 ГБ)
    python module_12/offline_rag.py

Все працює локально: після завантаження моделей ключі та інтернет не потрібні.
"""

import json
from pathlib import Path

import lancedb
import ollama
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_lancedb import LanceDB
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "private_data.txt"
DB_DIR = BASE_DIR / ".lancedb"
TABLE_NAME = "private_report"

EMBEDDING_MODEL = "bge-m3"
LLM_MODEL = "llama3.2"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TOP_K = 3
MAX_NEW_TOKENS = 300

PROMPT = ChatPromptTemplate.from_template(
    "Ти конфіденційний асистент. Дай відповідь на запитання, "
    "базуючись лише на цьому тексті: {context}. "
    "Запитання: {question}"
)


class PrivateLanceDB(LanceDB):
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


def check_models() -> None:
    """Fail early with a clear hint if the server or a model is missing."""
    try:
        installed = {model.model for model in ollama.list().models}
    except Exception as exc:
        raise SystemExit(
            "Ollama не відповідає.\n"
            "1) Запустіть сервер: ollama serve\n"
            "2) Завантажте моделі: ollama pull bge-m3 && ollama pull llama3.2\n"
            f"Деталі: {exc}"
        ) from exc

    missing = [
        name
        for name in (EMBEDDING_MODEL, LLM_MODEL)
        if not any(item == name or item.startswith(name + ":") for item in installed)
    ]
    if missing:
        pulls = "\n".join(f"  ollama pull {name}" for name in missing)
        raise SystemExit(f"Не знайдено моделей Ollama:\n{pulls}")


def build_store(embeddings: OllamaEmbeddings) -> tuple[PrivateLanceDB, int]:
    """Rebuild the vector table from private_data.txt and return the store."""
    if not DATA_PATH.exists():
        raise SystemExit(f"Файл не знайдено: {DATA_PATH}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(DATA_PATH.read_text(encoding="utf-8"))

    texts = chunks
    metadatas = [
        {"source": DATA_PATH.name, "chunk": index}
        for index in range(len(chunks))
    ]
    ids = [f"{DATA_PATH.name}:{index}" for index in range(len(chunks))]

    db = lancedb.connect(DB_DIR)
    if TABLE_NAME in db.table_names():
        db.drop_table(TABLE_NAME)

    store = PrivateLanceDB(
        embedding_function=embeddings,
        uri=str(DB_DIR),
        table_name=TABLE_NAME,
    )
    store.add_texts(texts, metadatas=metadatas, ids=ids)
    return store, len(texts)


def format_docs(docs: list[Document]) -> str:
    parts = []
    for number, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", DATA_PATH.name)
        chunk = doc.metadata.get("chunk", "?")
        parts.append(f"[Фрагмент {number}, {source}, чанк {chunk}]\n{doc.page_content}")
    return "\n\n".join(parts)


def build_chain(store: PrivateLanceDB):
    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0,
        num_predict=MAX_NEW_TOKENS,
    )
    retriever = store.as_retriever(search_kwargs={"k": TOP_K})

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )


def chat_loop(rag_chain) -> None:
    print("Локальний конфіденційний асистент готовий. Введіть 'exit' для виходу.\n")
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

        print("\nАсистент: ", end="", flush=True)
        try:
            for chunk in rag_chain.stream(question):
                print(chunk, end="", flush=True)
        except KeyboardInterrupt:
            print("\n[Генерацію перервано]\n")
            continue
        print("\n")


def main() -> None:
    check_models()
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    store, chunk_count = build_store(embeddings)
    print(f"Дані: {DATA_PATH.name}, чанків у LanceDB: {chunk_count}")
    print(f"Моделі: {EMBEDDING_MODEL} (ембедінги) + {LLM_MODEL} (LLM), k={TOP_K}\n")
    chat_loop(build_chain(store))


if __name__ == "__main__":
    main()


# ============================================================================
# ПРИКЛАДИ ЗАПИТІВ (перевірка, що бот цитує private_data.txt)
#
# 1. Який чистий прибуток компанії за 2025 рік?
#    -> 4,2 млн грн (виторг 18,4 млн, витрати 14,2 млн).
# 2. Скільки грошей виділено на відкриття офісу у Львові?
#    -> 1,6 млн грн на відкриття та перші шість місяців.
# 3. З яким фондом і на яких умовах ведуться інвестиційні переговори?
#    -> «Соняшник Капітал», 5 млн грн за 8,3% частки, оцінка 60 млн грн,
#       term sheet підписано 14 листопада 2025 року.
# 4. Хто найбільший клієнт і яка частка його виторгу?
#    -> «АгроТрейд», 31% річного виторгу, договір продовжується у березні 2026.
# 5. Як звати директора?
#    -> Олена Ковальчук.
#
# Реальний вивід терміналу після запуску на llama3.2 — у README.md.
# ============================================================================
