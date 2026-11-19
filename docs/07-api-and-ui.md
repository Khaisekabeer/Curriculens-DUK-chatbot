# 07 · API & web UI

Code: [duk_tutor/api.py](../duk_tutor/api.py), [duk_tutor/static/index.html](../duk_tutor/static/index.html)

## 1. Why an API?

The terminal chatbot only works on your machine. An **HTTP API** lets any client
(the web page, a mobile app, a Telegram bot, another service) use the tutor. It is
also what we put inside a Docker container.

## 2. FastAPI in 5 ideas

```python
app = FastAPI()

@app.post("/api/chat", response_model=ChatResponse)   # 1. decorator = route
def chat(req: ChatRequest, request: Request):           # 2. type hints = validation
    ...
```

1. **Routes** are plain functions decorated with `@app.get` / `@app.post`.
2. **Pydantic models** (`ChatRequest`) describe the JSON body. FastAPI validates it
   automatically: `{"message": ""}` → `422 Unprocessable Entity`, because of
   `Field(min_length=1)`. No manual `if` checks.
3. **Automatic docs**: open http://localhost:8000/docs for an interactive Swagger UI.
4. **Lifespan**: code that runs once at startup/shutdown. We load the `Tutor` (three
   neural networks + indexes, ~10 s) there, not per request.
5. **App factory** `create_app(tutor=None)`: tests pass a `FakeTutor`, production
   builds the real one. This is **dependency injection**: the API doesn't care which
   tutor it gets, as long as it has `.stream()` and `.answer()`.

## 3. Endpoints

| Method | Path | Returns |
|---|---|---|
| GET | `/` | the chat page |
| GET | `/api/health` | `{"status","chunks","llm_model","llm_available"}`, used by Docker's healthcheck |
| GET | `/api/meta` | years available for the filter, model names |
| POST | `/api/chat` | full answer JSON (simple clients, scripts) |
| POST | `/api/chat/stream` | **Server-Sent Events** stream |

Try it:
```bash
curl -X POST localhost:8000/api/chat -H "Content-Type: application/json" \
     -d "{\"message\": \"What are the modules of Web Engineering?\"}"
```

## 4. Server-Sent Events (SSE)

SSE is the simplest way to stream from server to browser: a normal HTTP response
with `Content-Type: text/event-stream` that **stays open** and sends lines like:

```
data: {"type": "sources", "sources": [...], "search_query": "..."}

data: {"type": "token", "text": "Web"}

data: {"type": "token", "text": " Engineering"}

data: {"type": "done", "timings": {...}}

```

Each event is `data: <json>` followed by a **blank line**. ChatGPT's API streams
exactly this way.

**SSE vs WebSockets:** WebSockets are two-way and more complex. We only need
server→client during an answer, so SSE (plain HTTP, works through proxies) is the
right tool.

**Sync generator in a threadpool:** `sse()` is a normal (non-async) generator.
Starlette runs it in a worker thread, so while one student's answer is being
generated, other requests are still served. Writing it `async` would *block the
event loop*, because the Ollama client and the models are synchronous.

`X-Accel-Buffering: no` tells reverse proxies like nginx not to buffer the stream.

## 5. The browser side

`EventSource` (the browser's built-in SSE client) only supports GET, and we need
POST with a JSON body. So the page reads the stream manually:

```js
const reader = res.body.getReader();
buffer += decoder.decode(value, { stream: true });
const events = buffer.split("\n\n");
buffer = events.pop();          // the last piece may be an incomplete event
```

This keeps any half-received event until the rest arrives. A network packet can
end in the middle of an event.

**Conversation memory lives in the browser**: the page keeps `history` and sends it
with every request. The server is **stateless**, so it can be restarted or scaled to
several copies without losing anyone's chat.

## 6. Security: XSS

The LLM's output is Markdown that we turn into HTML. If the model (or a malicious
PDF passing through it) emitted `<img src=x onerror="steal()">`, inserting it with
`innerHTML` would run that script, a **Cross-Site Scripting (XSS)** attack. Every
piece of HTML goes through `DOMPurify.sanitize()` first, which strips scripts and
event handlers.

Other production hardening to consider: rate limiting, authentication, restricting
`cors_origins` instead of `"*"`, and a request size limit (`max_length=4000` on messages).

## 7. Running

```bash
uvicorn app:app --reload --port 8000      # --reload restarts on code changes (dev only)
pytest tests/test_api.py -v               # API tests with the fake tutor (milliseconds)
```
