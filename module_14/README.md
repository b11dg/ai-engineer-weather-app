# Модуль 14. Chat API на FastAPI

> Це завдання модуля 14. Огляд усіх модулів є в [кореневому README](../README.md).

HTTP-бекенд чату: FastAPI приймає повідомлення, дістає історію користувача з
глобального словника `fake_db`, викликає LLM через `ChatOpenAI.invoke()` і
зберігає пару «повідомлення — відповідь».

- **Файл:** [`api_server.py`](api_server.py)
- **API:** OpenRouter, безкоштовна модель `nvidia/nemotron-3.5-super-vl:free` (ключ `MODEL_API_KEY` у `../.env`)
- **Захист:** заголовок `X-API-Key` (значення з `API_KEY`, за замовчуванням `secret-api-key`)
- **Бібліотеки:** `fastapi`, `uvicorn`, `langchain-openai`, `python-dotenv`

## Як працює

```
POST /chat
   │  {"user_id": "123", "message": "..."}
   ▼
fake_db.get(user_id, [])  ──►  System + історія + нове повідомлення
   │
   ▼
ChatOpenAI.invoke(messages)  ──►  текст відповіді
   │
   ▼
fake_db[user_id] += [user message, assistant answer]
   │
   ▼
{"response": "..."}
```

`fake_db` — звичайний `dict[str, list[dict]]`:

```python
fake_db = {
    "123": [
        {"role": "user", "content": "Привіт, як справи?"},
        {"role": "assistant", "content": "Привіт! У мене все добре..."},
    ]
}
```

Історія живе в пам'яті процесу: після перезапуску сервера вона очищується.

## Ендпоінти

### `POST /chat`

Приймає JSON:

```json
{"user_id": "123", "message": "Привіт, як справи?"}
```

Повертає:

```json
{"response": "Привіт! У мене все добре, дякую. А у тебе?"}
```

### `GET /history/{user_id}`

Повертає всю історію користувача:

```json
{
  "user_id": "123",
  "history": [
    {"role": "user", "content": "Привіт, як справи?"},
    {"role": "assistant", "content": "Привіт! У мене все добре, дякую. А у тебе?"}
  ]
}
```

Якщо користувача немає в `fake_db` — `404 Not Found`:

```json
{"detail": "No history for user 999"}
```

## Захист API-ключем

Обидва ендпоінти підключені через `Depends(verify_api_key)`. Ключ читається з
заголовка `X-API-Key` (`APIKeyHeader`) і порівнюється з `API_KEY` через
`secrets.compare_digest`. Без ключа або з неправильним ключем — `401 Unauthorized`.

```python
API_KEY = os.getenv("API_KEY", "secret-api-key")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
```

У `.env` можна задати власний ключ:

```bash
API_KEY=change-me
```

## Запуск

```bash
# з папки module_14
uvicorn api_server:app --reload

# або з кореня проєкту
uvicorn module_14.api_server:app --reload
```

Після запуску Swagger UI доступний на
[http://localhost:8000/docs](http://localhost:8000/docs). Натисніть **Authorize**
і введіть значення `X-API-Key`, щоб виконувати запити прямо зі сторінки.

## Перевірка через curl

```bash
# 1. Без ключа — 401
curl -i http://localhost:8000/history/123

# 2. Чат — 200 і відповідь LLM
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: secret-api-key" \
  -d '{"user_id": "123", "message": "Привіт, як справи?"}'

# 3. Історія — 200
curl http://localhost:8000/history/123 -H "X-API-Key: secret-api-key"

# 4. Невідомий користувач — 404
curl http://localhost:8000/history/999 -H "X-API-Key: secret-api-key"
```

## Результат перевірки

```text
docs:200
openapi:200
no-key:401
{"response":"Привіт! У мене все добре, дякую. А у тебе? Чим можу допомогти?"}
chat:200
```

Після другого повідомлення в історії того самого `user_id` вже чотири записи:
два повідомлення користувача і дві відповіді асистента. LLM отримує попередню
історію, тому відповідь продовжує діалог, а не починає його заново.
