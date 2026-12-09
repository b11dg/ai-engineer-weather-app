# AI Engineer Course

Homework for the AI Engineer course, organized by module.

**Repository:** https://github.com/b11dg/ai-engineer-weather-app

## Modules

| Module | Project | Location |
|--------|---------|----------|
| 1 | Weather Assistant: real current weather for a city, described by an LLM | [`module_1/`](module_1/README.md) |
| 2 | Temperature Arena: same prompt at temperature 0 and 1, compared | [`module_2/`](module_2/README.md) |
| 3 | Support Message Extractor: customer message to a structured JSON ticket | [`module_3/`](module_3/README.md) |
| 4 | Smart Inventory Agent: Function Calling with a mock warehouse, in a desktop GUI | [`module_4/`](module_4/README.md) |
| 5 | Content Pipeline: two LangChain chains (title, then intro) joined with LCEL | [`module_5/`](module_5/README.md) |
| 6 | Comment Moderator: a LangGraph state machine that routes a comment to a toxic, question or normal handler | [`module_6/`](module_6/README.md) |
| 7 | Code Explorer: semantic search over local Python files with Ollama embeddings and LanceDB | [`module_7/`](module_7/README.md) |
| 8 | Router Support RAG Bot: answers FAQ questions with local Ollama embeddings, LanceDB and a strict prompt | [`module_8/`](module_8/README.md) |
| 9 | Advanced RAG: step-back query rewriting plus local Flashrank reranking over Apple history facts in LanceDB | [`module_9/`](module_9/README.md) |
| 10 | Research Agent: a ReAct agent that searches Wikipedia, writes a requested text and saves it to a file | [`module_10/`](module_10/README.md) |
| 11 | Startup Team: a LangGraph supervisor that routes a business idea through an Architect and a Coder | [`module_11/`](module_11/README.md) |
| 12 | Offline Confidential RAG: a private text file answered by local `bge-m3` embeddings and a local `llama3.2` in Ollama | [`module_12/`](module_12/README.md) |
| 13 | Fine-Tuning Dataset Builder: 20 persona dialogues validated and converted to `messages` JSONL | [`module_13/`](module_13/README.md) |
| 14 | Chat API: FastAPI chat with an LLM, per-user in-memory history and `X-API-Key` protection | [`module_14/`](module_14/README.md) |

Modules 1–6, 8–11 and 14 use free OpenRouter models (`:free` suffix), so no credits are charged. Modules 7 and 12 run fully locally with Ollama and need no API key. Modules 8 and 9 combine local `bge-m3` embeddings in Ollama with a free OpenRouter model, so they need both. All modules share one `.env` in the repo root; modules 1–8, 10–12 and 14 use the root `venv` and `requirements.txt`, while module 9 has its own Python 3.12 venv (`module_9/venv`) and `module_9/requirements.txt` because Flashrank needs `onnxruntime`.

## Setup

- Python 3.9+ for modules 1–8; Python 3.11+ for modules 10–12 and 14; Python 3.12 for module 9 (Flashrank/`onnxruntime`)
- OpenRouter API key for modules 1–6, 8–11 and 14 (get one at https://openrouter.ai)
- `X-API-Key` value for module 14 (set `API_KEY` in `.env`; defaults to `secret-api-key`)
- [Ollama](https://ollama.com) with the `bge-m3` model for modules 7–9 and 12, and the `llama3.2` chat model for module 12 (local, no API key)

```bash
# 1. Clone the repository
git clone https://github.com/b11dg/ai-engineer-weather-app.git
cd ai-engineer-weather-app

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API key
cp .env.example .env
# Edit .env and set MODEL_API_KEY to your OpenRouter API key

# 5. Modules 7–9 and 12: start Ollama (separate terminal) and pull the models once
ollama serve
ollama pull bge-m3            # embeddings for modules 7–9 and 12
ollama pull llama3.2          # local chat model for module 12, ~2.0 GB

# 6. Module 9 only: separate Python 3.12 venv for Flashrank/onnxruntime
python3.12 -m venv module_9/venv
module_9/venv/bin/pip install -r module_9/requirements.txt
```

---

## Module 1: Weather Assistant

Gets real current weather for a city from [Open-Meteo](https://open-meteo.com) (free, no key) and has NVIDIA Nemotron 3.5 Lightning (free tier, `nvidia/nemotron-3.5-lightning:free`) turn it into a short, friendly answer via the OpenRouter API. Details (in Russian) are in [`module_1/README.md`](module_1/README.md).

```
$ python module_1/weather.py
In which city are you interested in the weather? London
At 7°C in London, it feels more like 3.6°C with a clear sky and 52% humidity. ...
```

## Module 2: Temperature Arena

Sends the same prompt to NVIDIA Nemotron 3 Ultra (free tier, `nvidia/nemotron-3-ultra-550b-a55b:free`) at temperature 0.0 and 1.0 and prints both answers for comparison. Details, observations and conclusions (in Russian) are in [`module_2/README.md`](module_2/README.md).

```bash
python module_2/arena.py
```

## Module 3: Support Message Extractor

A customer types a support message in the terminal. NVIDIA Nemotron 3.5 Super VL (free tier, `nvidia/nemotron-3.5-super-vl:free`) reads it with a System Prompt and, in JSON Mode, returns a structured ticket: name, email, order ID, category, sentiment, urgency, summary, requested actions and a draft reply. The script parses the JSON, prints it nicely, handles invalid JSON with try/except, and appends every ticket to `module_3/data.json` (created on the first run). It also guards against prompt injection and limits the message and the answer to 4000 characters each. It calls OpenRouter through the `openai` library. Details (in Russian) are in [`module_3/README.md`](module_3/README.md).

```bash
python module_3/extractor.py
```

## Module 4: Smart Inventory Agent

A desktop chat window (PyQt6, Windows/macOS/Linux) where a customer asks whether products are in stock. NVIDIA Nemotron 3.5 Super VL (free tier, `nvidia/nemotron-3.5-super-vl:free`) gets a `check_inventory` tool whose JSON Schema is generated from a Pydantic model (`"strict": true`, `"additionalProperties": false`). The app intercepts the model's `tool_calls`, validates the arguments with the same Pydantic model, runs a local mock warehouse function, sends the results back as `tool` messages and streams the final answer (`stream=True`) into the window. An agent log panel shows every step of the loop. Details (in Russian) are in [`module_4/README.md`](module_4/README.md).

```bash
python module_4/smart_agent.py        # GUI
python module_4/smart_agent.py --cli  # terminal, no window
```

## Module 5: Content Pipeline

Two LangChain chains joined into one pipeline with LCEL. Chain 1 (`prompt1 | model | StrOutputParser()`) turns a `{topic}` into one catchy article title. Chain 2 turns that `{title}` into a short intro paragraph. `RunnablePassthrough.assign()` passes the output of chain 1 into chain 2 as `title` and keeps the topic and the title in the result, so the script prints the whole thing. By default it runs `overall_chain.invoke()` and prints the text when it is done; with `--stream` it runs `overall_chain.stream()` and prints the title and the intro piece by piece as the model writes them. The model is NVIDIA Nemotron 3.5 Super VL (free tier, `nvidia/nemotron-3.5-super-vl:free`), called through `ChatOpenAI` from `langchain-openai` pointed at OpenRouter. Details (in Russian) are in [`module_5/README.md`](module_5/README.md).

```bash
python module_5/content_pipeline.py           # invoke(): print the result when done
python module_5/content_pipeline.py --stream  # stream(): print the text as it is generated
```

## Module 6: Comment Moderator

A LangGraph state machine that moderates blog comments. `AgentState` is a `TypedDict` with `comment`, `category` and `final_response`. The `analyze_comment` node asks NVIDIA Nemotron 3.5 Super VL (free tier, `nvidia/nemotron-3.5-super-vl:free`) for exactly one word — `TOXIC`, `QUESTION` or `NORMAL` — and a conditional edge routes on it: `toxic_handler` deletes the comment with a fixed reply, `qa_handler` asks the model for a polite answer, and `NORMAL` goes straight to `END`. The script runs the graph on three comments and prints every final state. Details (in Russian) are in [`module_6/README.md`](module_6/README.md).

```bash
python module_6/moderator_graph.py
```

## Module 7: Code Explorer

A local semantic search over a small Python codebase. The script reads the two files in `module_7/my_project/`, splits them with `RecursiveCharacterTextSplitter.from_language(Language.PYTHON)` and embeds every chunk locally with `OllamaEmbeddings(model="bge-m3")` (1024-dimensional vectors). The chunks are stored in a local LanceDB table at `module_7/.lancedb` with `{"source": "<filename>"}` metadata. An interactive `input()` loop asks what to find in the code, runs `similarity_search(query, k=2)` and prints the top-2 chunks with their source file. The database is rebuilt on every run and is ignored by Git.

> Intel Mac note: the latest LanceDB releases no longer publish macOS x86_64 wheels, so the project pins `lancedb==0.25.3`, the last release that has one. No alternative database was needed.

```bash
ollama serve            # separate terminal
ollama pull bge-m3      # once, ~1.2 GB
python module_7/code_explorer.py
```

Details, the LanceDB workaround and a real session are in [`module_7/README.md`](module_7/README.md).

## Module 8: Router Support RAG Bot

A retrieval-augmented chatbot that answers only from a local router FAQ. `faq_router.txt` is split into section-aware chunks, embedded locally with `OllamaEmbeddings(model="bge-m3")` and stored in a LanceDB table at `module_8/.lancedb`. An LCEL chain (`Retriever -> Prompt -> LLM -> StrOutputParser`) sends the top-4 chunks and the question to NVIDIA Nemotron 3.5 Super VL (free tier, `nvidia/nemotron-3.5-super-vl:free`) through OpenRouter. A strict System Prompt allows facts from the retrieved context only; anything off-topic gets exactly `Вибачте, я можу допомогти лише з налаштуванням роутера.` An interactive `while True` loop keeps the dialogue going. The database is rebuilt on every run and is ignored by Git.

```bash
ollama serve            # separate terminal
ollama pull bge-m3      # once, ~1.2 GB
python module_8/rag_router_bot.py
```

Details, the section-based chunking and the three test queries are in [`module_8/README.md`](module_8/README.md).

## Module 9: Advanced RAG with Step-Back Rewriting and Reranking

A retrieval-augmented pipeline over 15 short facts about Apple's history. The user question first goes through a custom LCEL chain (`prompt | llm | StrOutputParser`) that rewrites it into an encyclopedia-style search query. The rewritten query goes to a `ContextualCompressionRetriever`: LanceDB returns the top 10 candidates, and `FlashrankRerank` keeps the 3 most relevant. A final LLM answers only from that context; the default test question is «Коли вони випустили свій перший комп'ютер?».

The reranker runs locally and needs no API key, but `flashrank` depends on `onnxruntime`, which has no wheel for Python 3.15 on macOS Intel. Module 9 therefore uses a separate Python 3.12 venv. In environments without Flashrank the script falls back to a free LLM reranker, but the primary path is `FlashrankRerank` with `ms-marco-MiniLM-L-12-v2`.

```bash
ollama serve            # separate terminal
ollama pull bge-m3      # once, ~1.2 GB
python3.12 -m venv module_9/venv
module_9/venv/bin/pip install -r module_9/requirements.txt

module_9/venv/bin/python module_9/pro_rag.py
module_9/venv/bin/python module_9/pro_rag.py --query "Коли Apple представила iPhone?"
module_9/venv/bin/python module_9/pro_rag.py --interactive
```

Example output:

```text
ПЕРЕПИСАНИЙ ЗАПИТ: Коли компанія Apple випустила свій перший комп'ютер?
1. Першим продуктом Apple став Apple I ... випущений у 1976 році ...
ВІДПОВІДЬ: Першим комп'ютером компанії став Apple I, який випустили у 1976 році.
```

Details, the step-back prompt, the reranker model choice and the full run are in [`module_9/README.md`](module_9/README.md).

## Module 10: Research Agent

An autonomous ReAct agent that takes a task from the terminal: what to find on Wikipedia, how much text to write and which file to save it to. `search_wikipedia` returns a short article summary via the `wikipedia` library, and `save_to_file` writes the text into `module_10/` and returns `"Успішно збережено"`. The agent is built with `langchain.agents.create_agent` — the new home of LangGraph's `create_react_agent` — on NVIDIA Nemotron 3 Ultra 550B A55B (free tier, `nvidia/nemotron-3-ultra-550b-a55b:free`) through OpenRouter. The script prints every Thought, Action, Action Input and Observation, then reports which files were created or updated. A guardrail stops the run after 5 Wikipedia searches with `"Не удалось найти такую информацию."`; the limit is the `MAX_SEARCH_ATTEMPTS` constant.

```bash
source venv/bin/activate
pip install -r requirements.txt
python module_10/research_agent.py
```

Example task:

```text
Найди в Википедии информацию о компании SpaceX. Напиши 2 абзаца и сохрани в файл spacex_report.txt
```

Details (in Russian) are in [`module_10/README.md`](module_10/README.md).

## Module 11: Startup Team

A multi-agent LangGraph system with three LLM roles. At startup the script asks the user what to build (a game, a program or another idea), and that answer becomes the shared goal. The **Architect** reads that goal and writes a technical plan (classes, functions, data structures, logic, error handling) without any code. The **Coder** writes Python code strictly from that plan. The **Supervisor** is an LLM manager called after each worker; it picks the next role from `Architect -> Coder -> FINISH` using structured output (`Literal["Architect", "Coder", "FINISH"]`). All roles share one `StateGraph`: `START -> supervisor`, a conditional edge to `architect` or `coder`, and both workers route back to `supervisor`. Deterministic fallbacks keep the order correct, and `MAX_WORKER_TURNS = 6` stops runaway loops. The script prints every role's output, the full message history and the final code. The model is NVIDIA Nemotron 3 Ultra 550B A55B (free tier, `nvidia/nemotron-3-ultra-550b-a55b:free`) through OpenRouter.

```bash
source venv/bin/activate
pip install -r requirements.txt
python module_11/startup_team.py
# non-interactive alternative: pass the idea as an argument
python module_11/startup_team.py "Я хочу консольну гру 'Хрестики-нулики' на Python."
```

Details and a real test run (in Russian) are in [`module_11/README.md`](module_11/README.md).

## Module 12: Offline Confidential RAG

A fully local RAG chatbot over a private file. `module_12/private_data.txt` is a fictional confidential financial report for a made-up company. The script splits it into chunks, embeds them locally with `OllamaEmbeddings(model="bge-m3")` and stores them in a LanceDB table at `module_12/.lancedb`. A classic LCEL chain (`Retriever -> Prompt -> ChatOllama -> StrOutputParser`) sends the top-3 chunks and the question to a local `llama3.2` model in Ollama, which answers only from that context. An interactive `while True` loop keeps the dialogue going. No API key and no internet are needed once the models are pulled.

```bash
ollama serve              # separate terminal
ollama pull bge-m3        # once, ~1.2 GB
ollama pull llama3.2    # once, ~2.0 GB
python module_12/offline_rag.py
```

Example questions:

```text
Ваше запитання: Який чистий прибуток компанії за 2025 рік?
Ваше запитання: З яким фондом і на яких умовах ведуться інвестиційні переговори?
```

Details, the prompt and a real test run (in Russian) are in [`module_12/README.md`](module_12/README.md).

## Module 13: Fine-Tuning Dataset Builder

A small, dependency-free dataset pipeline for supervised fine-tuning. `module_13/raw.json` holds 20 Ukrainian dialogues with one consistent persona: a polite electronics-store consultant. `module_13/dataset_builder.py` reads that file, checks every record for all three roles (`system`, `user`, `assistant`), counts the words in each assistant answer and prints `Warning: Занадто коротка відповідь у рядку X` when an answer has fewer than five words. Problem rows are excluded, and valid rows are written to `module_13/valid_dataset.jsonl` in OpenAI-style `messages` format (`system -> user -> assistant`). The script then re-reads the output to verify the role order and exits non-zero if any issue was found. The first run caught three problems (two too-short answers and one missing assistant reply); after fixing `raw.json`, all 20 rows validate.

```bash
python3 module_13/dataset_builder.py
```

Details (in Ukrainian) are in [`module_13/README.md`](module_13/README.md).

## Module 14: FastAPI Chat API

A small HTTP chat backend. `module_14/api_server.py` starts a FastAPI app, keeps conversations in a global `fake_db` dict keyed by `user_id` and calls an OpenRouter model with `ChatOpenAI.invoke()`. `POST /chat` loads the user's previous messages, appends the new one, stores both the message and the answer, and returns `{"response": "..."}`. `GET /history/{user_id}` returns the stored conversation or `404` for an unknown user. Both endpoints require the `X-API-Key` header, checked against the `API_KEY` environment variable (default `secret-api-key`). Swagger UI is available at `/docs`.

```bash
# from module_14/
uvicorn api_server:app --reload

# or from the repo root
uvicorn module_14.api_server:app --reload
```

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: secret-api-key" \
  -d '{"user_id": "123", "message": "Привіт, як справи?"}'

curl http://localhost:8000/history/123 -H "X-API-Key: secret-api-key"
```

Details (in Ukrainian) are in [`module_14/README.md`](module_14/README.md).

## Project Structure

```
.
├── module_1/
│   ├── weather.py      # Module 1: weather assistant
│   └── README.md       # Module 1 description
├── module_2/
│   ├── arena.py        # Module 2: temperature arena
│   └── README.md       # Module 2 description and findings
├── module_3/
│   ├── extractor.py    # Module 3: support message to JSON ticket
│   └── README.md       # Module 3 description
├── module_4/
│   ├── smart_agent.py  # Module 4: Function Calling agent with a GUI
│   └── README.md       # Module 4 description
├── module_5/
│   ├── content_pipeline.py  # Module 5: two LCEL chains in one pipeline (--stream to stream)
│   └── README.md            # Module 5 description
├── module_6/
│   ├── moderator_graph.py   # Module 6: LangGraph comment moderation graph
│   └── README.md            # Module 6 description
├── module_7/
│   ├── code_explorer.py     # Module 7: local embeddings + LanceDB semantic code search
│   ├── my_project/          # two Python files used as the search corpus
│   │   ├── arena.py
│   │   └── moderator_graph.py
│   └── README.md            # Module 7 description
├── module_8/
│   ├── rag_router_bot.py    # Module 8: LCEL RAG bot over the router FAQ
│   ├── faq_router.txt       # router FAQ used as the knowledge base
│   └── README.md            # Module 8 description
├── module_9/
│   ├── pro_rag.py           # Module 9: step-back rewriting + Flashrank reranking
│   ├── requirements.txt     # Module 9 Python 3.12 dependencies
│   └── README.md            # Module 9 description
├── module_10/
│   ├── research_agent.py    # Module 10: ReAct agent over Wikipedia + file saving
│   └── README.md            # Module 10 description
├── module_11/
│   ├── startup_team.py      # Module 11: supervisor routing Architect -> Coder -> FINISH
│   └── README.md            # Module 11 description
├── module_12/
│   ├── offline_rag.py       # Module 12: local RAG over a private file (Ollama + LanceDB)
│   ├── private_data.txt     # fictional confidential report used as the knowledge base
│   └── README.md            # Module 12 description
├── module_13/
│   ├── raw.json             # Module 13: 20 source dialogues for one persona
│   ├── dataset_builder.py   # Module 13: validation + conversion to messages JSONL
│   ├── valid_dataset.jsonl  # Module 13: final validated dataset
│   └── README.md            # Module 13 description
├── module_14/
│   ├── api_server.py        # Module 14: FastAPI chat API with in-memory history
│   └── README.md            # Module 14 description
├── requirements.txt    # Python dependencies for modules 1–8, 10–12 and 14 (shared)
├── .env.example        # Environment variables template
├── .env                # Your API key (not committed)
├── .gitignore          # Git ignore rules
└── venv/               # Virtual environment for modules 1–8, 10–12 and 14 (not committed)
```

`module_7/.lancedb/`, `module_8/.lancedb/`, `module_9/.lancedb/` and `module_12/.lancedb/` are created on the first run and are ignored by Git. `module_9/venv/` is the Python 3.12 environment for module 9 and is ignored by Git too.

## Dependencies

- `requests` - HTTP library for API calls (OpenRouter, Open-Meteo)
- `python-dotenv` - Load environment variables from .env file
- `openai` - OpenAI-compatible client, used with OpenRouter in modules 3 and 4
- `pydantic` - data models; module 4 builds the tool's JSON Schema from one and validates tool arguments
- `langchain-core` - prompts, output parser and LCEL runnables for modules 5, 8, 9, 10, 11 and 12
- `langchain-openai` - `ChatOpenAI` chat model, used with OpenRouter in modules 5, 6, 8, 9, 10, 11 and 14
- `fastapi` - HTTP API framework for the module 14 chat server, including the `/docs` Swagger UI
- `uvicorn` - ASGI server that runs the module 14 FastAPI app
- `langchain` - `create_agent` for the ReAct agent in module 10 (the supported successor of LangGraph's `create_react_agent`)
- `langgraph` - state graph with conditional edges for the comment moderator in module 6 and the supervisor/worker team in module 11; also the graph runtime under `create_agent` in module 10
- `wikipedia` - Wikipedia search and summary client for module 10
- `PyQt6` - cross-platform GUI for module 4 (pinned to 6.9, the last Qt line that runs on macOS 12)
- `lancedb` - local vector database for modules 7–9 and 12 (pinned to 0.25.3, the last release with macOS Intel x86_64 wheels)
- `langchain-lancedb` - LangChain connector for LanceDB in modules 7–9 and 12 (pinned to 0.1.0)
- `langchain-ollama` - local `bge-m3` embeddings for modules 7–9 and 12, plus the local `ChatOllama` chat model (`llama3.2`) for module 12
- `langchain-text-splitters` - recursive text splitter for modules 7 (Python-aware), 8 (section-aware FAQ chunks) and 12 (private report chunks)
- `langchain-classic` - `ContextualCompressionRetriever` for module 9
- `langchain-community` - `FlashrankRerank` wrapper for module 9 (installed in `module_9/venv`)
- `flashrank` - local cross-encoder reranker for module 9 (installed in `module_9/venv`)
- `onnxruntime` - inference runtime used by Flashrank; the Python 3.12 macOS Intel wheel is installed as its dependency in `module_9/venv`
- `Ollama` (external runtime, not a pip package) - serves the `bge-m3` embedding model locally for modules 7–9 and 12 and the `llama3.2` chat model for module 12; the models are stored in `~/.ollama/models`

## License

MIT
