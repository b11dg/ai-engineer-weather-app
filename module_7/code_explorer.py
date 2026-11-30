"""Semantic code explorer: local embeddings (Ollama) + LanceDB.

Run:
    ollama serve            # in a separate terminal
    ollama pull bge-m3      # once
    python module_7/code_explorer.py

The script reads every Python file in module_7/my_project, splits it into
Python-aware chunks, embeds the chunks with the local bge-m3 model and stores
them in module_7/.lancedb. The database is rebuilt on every start.
"""

import json
from pathlib import Path

import lancedb
from langchain_core.documents import Document
from langchain_lancedb import LanceDB
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR / "my_project"
DB_DIR = BASE_DIR / ".lancedb"
TABLE_NAME = "code_chunks"
EMBEDDING_MODEL = "bge-m3"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80
TOP_K = 2


class CodeLanceDB(LanceDB):
    """LanceDB connector that keeps the stored ``source`` metadata.

    langchain-lancedb 0.1.0 overwrites ``metadata["source"]`` with the database
    URI, so retrieval uses the same search but returns the original metadata.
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


def load_chunks() -> tuple[list[str], list[dict], list[str]]:
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    texts: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    for path in sorted(PROJECT_DIR.glob("*.py")):
        chunks = splitter.split_text(path.read_text(encoding="utf-8"))
        for index, chunk in enumerate(chunks):
            texts.append(chunk)
            metadatas.append({"source": path.name})
            ids.append(f"{path.name}:{index}")
        print(f"  {path.name}: {len(chunks)} chunks")

    if not texts:
        raise SystemExit(f"No Python files found in {PROJECT_DIR}")

    return texts, metadatas, ids


def build_store(embeddings: OllamaEmbeddings) -> CodeLanceDB:
    try:
        embeddings.embed_query("ping")
    except Exception as exc:
        raise SystemExit(
            "Cannot get embeddings from Ollama.\n"
            "1) Start the server: ollama serve\n"
            "2) Pull the model:   ollama pull bge-m3\n"
            f"Details: {exc}"
        ) from exc

    db = lancedb.connect(DB_DIR)
    if TABLE_NAME in db.table_names():
        db.drop_table(TABLE_NAME)

    store = CodeLanceDB(
        embedding_function=embeddings,
        uri=str(DB_DIR),
        table_name=TABLE_NAME,
    )

    print("Chunking and embedding:")
    texts, metadatas, ids = load_chunks()
    store.add_texts(texts, metadatas=metadatas, ids=ids)
    print(f"\nStored {len(texts)} chunks in {DB_DIR}")
    return store


def search_loop(store: CodeLanceDB) -> None:
    prompt = "Що ви хочете знайти у коді? (або 'exit' для виходу): "
    while True:
        try:
            query = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() == "exit":
            break

        results = store.similarity_search(query, k=TOP_K)
        if not results:
            print("Нічого не знайдено.\n")
            continue

        for number, doc in enumerate(results, start=1):
            source = doc.metadata.get("source", "unknown")
            print(f"\n--- Результат {number} | файл: {source} ---")
            print(doc.page_content)
        print()


def main() -> None:
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    store = build_store(embeddings)
    search_loop(store)


if __name__ == "__main__":
    main()
