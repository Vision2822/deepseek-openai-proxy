# DeepSeek → OpenAI Proxy

Drop-in OpenAI-compatible API server that proxies to DeepSeek's web chat,
with multi-turn session tracking and automatic PoW solving.

## Features

- **OpenAI-compatible** — works with any client that speaks `/v1/chat/completions`
- **Multi-turn** — automatically threads conversations via DeepSeek's `parent_message_id`
- **Streaming** — full SSE streaming support
- **Thinking mode** — use model `deepseek-reasoner` to get `reasoning_content`
- **PoW** — auto-downloads and runs the official WASM solver (pure-Python fallback)

## Quick Start

```bash
# Clone
git clone https://github.com/youruser/deepseek-openai-proxy.git
cd deepseek-openai-proxy

# Configure
cp .env.example .env
# Edit .env and set DEEPSEEK_BEARER_TOKEN

# Install & run
pip install -r requirements.txt
python server.py
```

The proxy listens on `http://localhost:3000`.

## Usage

Point any OpenAI-compatible client at the proxy:

```bash
curl http://localhost:3000/v1/chat/completions \
  -H "Authorization: Bearer sk-proxy-secret" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-chat",
    "stream": true,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

## Docker

```bash
docker build -t deepseek-proxy .
docker run -p 3000:3000 --env-file .env deepseek-proxy
```

## Environment Variables

| Variable                | Required | Default           | Description                           |
| ----------------------- | -------- | ----------------- | ------------------------------------- |
| `DEEPSEEK_BEARER_TOKEN` | **Yes**  | —                 | Bearer token from `chat.deepseek.com` |
| `PROXY_API_KEY`         | No       | `sk-proxy-secret` | Key your clients send                 |
| `PORT`                  | No       | `3000`            | Listen port                           |
| `DEBUG`                 | No       | `0`               | Set `1` for verbose SSE logging       |

## Endpoints

| Method | Path                   | Description                        |
| ------ | ---------------------- | ---------------------------------- |
| `GET`  | `/v1/models`           | List available models              |
| `POST` | `/v1/chat/completions` | Chat completion (streaming or not) |
| `GET`  | `/health`              | Health check + session stats       |
| `GET`  | `/sessions`            | List active sessions               |
| `POST` | `/sessions/clear`      | Clear all sessions                 |

## Getting Your Bearer Token

1. Open [chat.deepseek.com](https://chat.deepseek.com) and log in
2. Open DevTools → Network tab
3. Send any message and find a request to `/api/v0/chat/completion`
4. Copy the `Authorization: Bearer <token>` header value

## Project Structure

```
config.py      → Configuration & logging
pow.py         → PoW solvers (WASM + Python fallback)
deepseek.py    → DeepSeek API client & SSE parser
sessions.py    → Multi-turn session manager
server.py      → Flask app & OpenAI-compatible routes
```
