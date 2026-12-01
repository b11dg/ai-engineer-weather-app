"""Advanced RAG (модуль 9): step-back rewriting + reranking + LanceDB.

Конвеєр:
    user_question
        -> rewrite_chain (власний LCEL-ланцюжок step-back переписування)
        -> compression_retriever (LanceDB + reranker)
        -> answer_chain (LLM за контекстом)
        -> відповідь

Запуск:
    ollama serve                 # в окремому терміналі
    ollama pull bge-m3           # один раз
    module_9/venv/bin/python module_9/pro_rag.py   # тестовий запит
    module_9/venv/bin/python module_9/pro_rag.py --query "Ваше питання"
    module_9/venv/bin/python module_9/pro_rag.py --interactive

Python: 3.12 (module_9/venv). Це потрібно для FlashrankRerank: на macOS
Intel пакет onnxruntime не має wheel для Python 3.15.

LLM: OpenRouter, безкоштовна модель (ключ MODEL_API_KEY у ../.env).
Embeddings: локальна модель bge-m3 через Ollama.

Реранкер:
    1. FlashrankRerank — основний варіант у module_9/venv (Python 3.12);
    2. LLMRerank — безкоштовний fallback, якщо flashrank/onnxruntime
       недоступні (наприклад, у кореневому venv на Python 3.15).
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Sequence

import lancedb
from dotenv import load_dotenv
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.callbacks import Callbacks
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_lancedb import LanceDB
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / ".lancedb"
TABLE_NAME = "apple_history"

EMBEDDING_MODEL = "bge-m3"
CANDIDATE_K = 10
RERANK_TOP_N = 3

# Multilingual ms-marco-MultiBERT on short Ukrainian facts gives almost equal
# scores to every document; this English cross-encoder ranks the facts better.
FLASHRANK_MODEL = "ms-marco-MiniLM-L-12-v2"

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")

MODEL_API_KEY = os.getenv("MODEL_API_KEY")
if not MODEL_API_KEY:
    raise SystemExit(
        "MODEL_API_KEY is not set. Put it in the .env file in the repo root."
    )

DEFAULT_QUESTION = "Коли вони випустили свій перший комп'ютер?"

# 15 коротких фактів про історію Apple.
FACTS = [
    "Apple Computer, Inc. заснована 1 квітня 1976 року Стівом Джобсом, Стівом Возняком і Рональдом Вейном у Купертіно, Каліфорнія.",
    "Першим продуктом Apple став Apple I — комп'ютер, розроблений Стівом Возняком і випущений у 1976 році за ціною 666,66 долара.",
    "Apple II, представлений у 1977 році, став одним із перших успішних масових персональних комп'ютерів.",
    "Apple стала публічною компанією 12 грудня 1980 року.",
    "Macintosh вийшов 24 січня 1984 року і став першим масовим комп'ютером із графічним інтерфейсом.",
    "Стів Джобс залишив Apple у 1985 році та повернувся у 1997 році.",
    "Apple представила iPod у 2001 році, iPhone — у 2007 році, а iPad — у 2010 році.",
    "MacBook Air був представлений у 2008 році.",
    "Перший Apple Store відкрився у 2001 році в Тайсонс-Корнер, Вірджинія.",
    "Тім Кук став генеральним директором Apple у 2011 році, змінивши Стіва Джобса.",
    "Кампус Apple Park відкрився в Купертіно у 2017 році.",
    "Apple Watch був випущений у 2015 році.",
    "Apple Lisa вийшла у 1983 році й була однією з перших комп'ютерів із графічним інтерфейсом, але комерційно провалилася.",
    "Реклама Apple «1984» під час Супербоулу представила Macintosh.",
    "Apple придбала NeXT у 1996 році, що допомогло повернути Стіва Джобса.",
]

# Точний prompt із завдання. Системне повідомлення лише задає тему бази знань,
# щоб займенник «вони» у тестовому питанні переписався на «Apple».
REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "База знань присвячена історії компанії Apple. Переписуй запити українською мовою.",
    ),
    (
        "human",
        "Користувач задав питання: {question}. Перепиши його так, щоб воно звучало "
        "як ідеальний пошуковий запит для енциклопедії. Поверни ТІЛЬКИ текст нового запиту.",
    ),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Ти — енциклопедичний асистент з історії Apple. Відповідай українською мовою. "
        "Спирайся ЛИШЕ на наведений контекст. Якщо в контексті немає відповіді, "
        "скажи, що даних недостатньо. Відповідай коротко, одним-двома реченнями.",
    ),
    (
        "human",
        "Питання: {question}\n\nКОНТЕКСТ:\n{context}",
    ),
])


class LLMRerank(BaseDocumentCompressor):
    """Безкоштовний LLM-реранкер із сумісним з FlashrankRerank інтерфейсом.

    FlashrankRerank потребує onnxruntime, для якого немає wheel під
    Python 3.15 на macOS Intel. Цей клас виконує ту саму роль: отримує
    кандидатів від retriever і лишає top_n найрелевантніших документів.
    """

    llm: Any
    top_n: int = RERANK_TOP_N

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        if len(documents) <= self.top_n:
            return list(documents)

        numbered = "\n".join(
            f"[{index}] {doc.page_content}"
            for index, doc in enumerate(documents)
        )
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Ти — реранкер пошукової системи. Поверни ТІЛЬКИ номери "
                "найрелевантніших документів через кому, від найрелевантішого "
                "до менш релевантного. Без пояснень.",
            ),
            (
                "human",
                "Запит: {query}\n\nДокументи:\n{documents}\n\n"
                "Поверни {top_n} номери:",
            ),
        ])
        chain = prompt | self.llm | StrOutputParser()
        raw = chain.invoke(
            {"query": query, "documents": numbered, "top_n": self.top_n}
        )

        selected: list[int] = []
        for token in re.findall(r"\d+", raw):
            index = int(token)
            if 0 <= index < len(documents) and index not in selected:
                selected.append(index)
            if len(selected) == self.top_n:
                break

        # Якщо модель відповіла некоректно, зберігаємо порядок retriever.
        for index in range(len(documents)):
            if len(selected) == self.top_n:
                break
            if index not in selected:
                selected.append(index)

        return [documents[index] for index in selected]


class ProLanceDB(LanceDB):
    """LanceDB, який зберігає оригінальні метадані документів.

    langchain-lancedb 0.1.0 перезаписує metadata["source"] шляхом до бази;
    для навчального прикладу зручніше бачити власні метадані.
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


def build_store(embeddings: OllamaEmbeddings) -> ProLanceDB:
    """Rebuild the vector table from FACTS and return the store."""
    try:
        embeddings.embed_query("ping")
    except Exception as exc:
        raise SystemExit(
            "Cannot get embeddings from Ollama.\n"
            "1) Start the server: ollama serve\n"
            "2) Pull the model:   ollama pull bge-m3\n"
            f"Details: {exc}"
        ) from exc

    metadatas = [
        {"source": "apple_history", "fact": index}
        for index in range(len(FACTS))
    ]
    ids = [f"apple_history:{index}" for index in range(len(FACTS))]

    db = lancedb.connect(DB_DIR)
    if TABLE_NAME in db.table_names():
        db.drop_table(TABLE_NAME)

    store = ProLanceDB(
        embedding_function=embeddings,
        uri=str(DB_DIR),
        table_name=TABLE_NAME,
    )
    store.add_texts(FACTS, metadatas=metadatas, ids=ids)
    return store


def build_reranker(llm: ChatOpenAI) -> BaseDocumentCompressor:
    try:
        from langchain_community.document_compressors import FlashrankRerank

        reranker = FlashrankRerank(
            model=FLASHRANK_MODEL,
            top_n=RERANK_TOP_N,
        )
        print("Реранкер: FlashrankRerank")
        return reranker
    except Exception as exc:
        print(
            "Реранкер: LLMRerank — безкоштовна заміна FlashrankRerank "
            f"(flashrank недоступний: {type(exc).__name__})"
        )
        return LLMRerank(llm=llm)


def format_docs(docs: Sequence[Document]) -> str:
    return "\n".join(f"- {doc.page_content}" for doc in docs)


def build_chain(store: ProLanceDB, llm: ChatOpenAI) -> Any:
    rewrite_chain = REWRITE_PROMPT | llm | StrOutputParser()

    base_retriever = store.as_retriever(
        search_kwargs={"k": CANDIDATE_K}
    )
    reranker = build_reranker(llm)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=base_retriever,
    )

    answer_chain = ANSWER_PROMPT | llm | StrOutputParser()

    rag_chain = (
        RunnablePassthrough.assign(search_query=rewrite_chain)
        | RunnablePassthrough.assign(
            docs=lambda x: compression_retriever.invoke(x["search_query"])
        )
        | RunnablePassthrough.assign(
            context=lambda x: format_docs(x["docs"])
        )
        | RunnablePassthrough.assign(
            answer=lambda x: answer_chain.invoke(
                {"question": x["question"], "context": x["context"]}
            )
        )
    )
    return rag_chain


def run_query(rag_chain: Any, question: str) -> dict[str, Any]:
    return rag_chain.invoke({"question": question})


def print_result(result: dict[str, Any]) -> None:
    print(f"\nОРИГІНАЛЬНИЙ ЗАПИТ: {result['question']}")
    print(f"ПЕРЕПИСАНИЙ ЗАПИТ: {result['search_query'].strip()}")
    print(f"\nВІДІБРАНО РЕРАНКЕРОМ ({len(result['docs'])}):")
    for number, doc in enumerate(result["docs"], start=1):
        print(f"  {number}. {doc.page_content}")
    print(f"\nВІДПОВІДЬ: {result['answer'].strip()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Advanced RAG demo (module 9)")
    parser.add_argument(
        "--query",
        default=DEFAULT_QUESTION,
        help="Запит користувача (за замовчуванням — тестовий запит із завдання)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Інтерактивний режим: кілька запитань поспіль",
    )
    args = parser.parse_args()

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    store = build_store(embeddings)
    print(f"LanceDB: {len(FACTS)} фактів про Apple, кандидатів k={CANDIDATE_K}\n")

    llm = ChatOpenAI(
        model=MODEL,
        api_key=MODEL_API_KEY,
        base_url=BASE_URL,
        temperature=0,
        # Модель витрачає reasoning-токени, тому ліміт має бути із запасом.
        max_tokens=2000,
    )
    rag_chain = build_chain(store, llm)

    if not args.interactive:
        print_result(run_query(rag_chain, args.query))
        return

    print("Введіть 'exit' для виходу.\n")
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
        print_result(run_query(rag_chain, question))


if __name__ == "__main__":
    main()
