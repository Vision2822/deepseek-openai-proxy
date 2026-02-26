# DeepSeek to OpenAI Proxy

A drop-in OpenAI-compatible API server that proxies requests to DeepSeek's web chat API, with multi-turn session tracking and automatic proof-of-work solving.

## Features

- **OpenAI-compatible** — works with any client that speaks `/v1/chat/completions`
- **Multi-turn** — automatically threads conversations via DeepSeek's `parent_message_id`
- **Streaming** — full SSE streaming support
- **Thinking mode** — use model `deepseek-reasoner` to get `reasoning_content`
- **Proof-of-Work** — auto-downloads and runs the official WASM solver (pure-Python fallback included)

## Quick Start

```bash
git clone https://github.com/Vision2822/deepseek-openai-proxy.git
cd deepseek-openai-proxy

cp .env.example .env
# Edit .env and set DEEPSEEK_BEARER_TOKEN (see below for how to get it)

pip install -r requirements.txt
python server.py
```

The proxy listens on `http://localhost:3000`.

## Getting Your Bearer Token

You need a DeepSeek auth token to use this proxy. There are a few ways to obtain it.

If you're comfortable with browser DevTools, the quickest method is to run this in the console:

```js
JSON.parse(localStorage.getItem("userToken")).value;
```

That output is your token.

### Method 1: From LocalStorage (Recommended)

1. Visit [chat.deepseek.com](https://chat.deepseek.com) and log in.
2. Open browser DevTools (`F12` or right-click → Inspect).
3. Navigate to the **Application** tab (click `>>` if it's not visible).
4. In the left sidebar, expand **Local Storage**.
5. Click on `https://chat.deepseek.com`.
6. Find the key named `userToken`.
7. Copy the `value` field — this is your authentication token.

### Method 2: From the Network Tab

1. Visit [chat.deepseek.com](https://chat.deepseek.com) and log in.
2. Open browser DevTools (`F12`).
3. Go to the **Network** tab.
4. Send any message in the chat.
5. Click on any request to `/api/v0/chat/completion`.
6. In the request headers, copy the `Authorization` value (without the `Bearer ` prefix).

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
| `PROXY_API_KEY`         | No       | `sk-proxy-secret` | API key your clients must send        |
| `PORT`                  | No       | `3000`            | Server listen port                    |
| `DEBUG`                 | No       | `0`               | Set to `1` for verbose SSE logging    |

## Endpoints

| Method | Path                   | Description                                  |
| ------ | ---------------------- | -------------------------------------------- |
| `GET`  | `/v1/models`           | List available models                        |
| `POST` | `/v1/chat/completions` | Chat completion (streaming or non-streaming) |
| `GET`  | `/health`              | Health check with session stats              |
| `GET`  | `/sessions`            | List active sessions                         |
| `POST` | `/sessions/clear`      | Clear all sessions                           |

## Project Structure

```
config.py      — Configuration and logging
pow.py         — PoW solvers (WASM + Python fallback)
deepseek.py    — DeepSeek API client and SSE parser
sessions.py    — Multi-turn session manager
server.py      — Flask app and OpenAI-compatible routes
```

## License

MIT
