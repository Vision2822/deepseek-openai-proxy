"""
flask app that exposes openai compatible endpoints
and proxies everything to deepseek web chat

this is the entry point
run this file to start the server

we support both streaming and non streaming responses
+ multi turn conversations via the session manager
+ thinking mode if u use deepseek-reasoner as the model

the main endpoint is /v1/chat/completions
which works exactly like openai's api
so any client that speaks openai can use this as a drop in replacement
"""

import json
import uuid
import time
import traceback

from flask import Flask, request, Response, stream_with_context, jsonify

from config import PROXY_API_KEY, BEARER_TOKEN, DEBUG, PORT, log
from sessions import SessionManager
from deepseek import send_completion, extract_tokens
from pow import get_solver

app = Flask(__name__)
sessions = SessionManager()


def _check_auth():
    """
    check if the request has a valid api key
    returns an error response if not
    returns none if all good
    """
    auth = request.headers.get("Authorization", "")
    if auth != f"Bearer {PROXY_API_KEY}":
        return jsonify({"error": {"message": "invalid api key"}}), 401
    return None


# routes

@app.route("/v1/models", methods=["GET"])
def list_models():
    """
    list available models
    we expose two - deepseek-chat for normal and deepseek-reasoner for thinking mode
    """
    if err := _check_auth():
        return err
    return jsonify({
        "object": "list",
        "data": [
            {"id": "deepseek-chat",     "object": "model", "created": 1700000000, "owned_by": "deepseek"},
            {"id": "deepseek-reasoner", "object": "model", "created": 1700000000, "owned_by": "deepseek"},
        ],
    })


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    """
    the main endpoint
    takes openai format messages and proxies to deepseek

    see the flow is
    1. figure out if this is a continuation or new conversation
    2. if new and theres a system message prepend it to the prompt
    3. solve pow and send completion to deepseek
    4. stream or collect the response
    5. save the turn so the next request can continue the conversation

    model deepseek-reasoner enables thinking mode
    which gives u reasoning_content in the response
    """
    if err := _check_auth():
        return err

    body       = request.get_json()
    model      = body.get("model", "deepseek-chat")
    messages   = body.get("messages", [])
    stream     = body.get("stream", False)
    thinking   = model == "deepseek-reasoner"
    search     = body.get("search_enabled", False)

    prompt     = messages[-1].get("content", "") if messages else ""
    sys_msgs   = [m for m in messages if m["role"] == "system"]
    non_system = [m for m in messages if m["role"] != "system"]

    try:
        session_id, parent_id, is_new = sessions.get_session(non_system)

        # only prepend system prompt on first turn
        # after that deepseek already has the context from the session
        if is_new and sys_msgs:
            prompt = f"[System: {sys_msgs[0]['content']}]\n\n{prompt}"

        comp = send_completion(
            session_id, prompt,
            thinking_enabled=thinking,
            search_enabled=search,
            parent_message_id=parent_id,
        )

        rid = f"chatcmpl-{uuid.uuid4()}"
        ts  = int(time.time())

        if stream:
            return Response(
                stream_with_context(
                    _stream_chunks(comp, rid, ts, model, non_system, session_id)
                ),
                content_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        return _full_response(comp, rid, ts, model, non_system, session_id)

    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": {"message": str(exc), "type": "server_error"}}), 500


@app.route("/health", methods=["GET"])
def health():
    """health check plus session stats"""
    return jsonify({"status": "ok", **sessions.stats()})


@app.route("/sessions", methods=["GET"])
def list_sessions():
    """see whats going on with active sessions"""
    return jsonify(sessions.stats())


@app.route("/sessions/clear", methods=["POST"])
def clear_sessions():
    """nuke all sessions start fresh"""
    return jsonify({"cleared": sessions.clear()})


# response builders below

def _full_response(comp, rid, ts, model, non_system, session_id):
    """
    non streaming response
    we collect all tokens first then return one big json
    + save the turn for session reuse
    """
    text, think_text, resp_msg_id = "", "", None

    for tok in extract_tokens(comp):
        if tok["type"] == "token":
            text += tok["content"]
        elif tok["type"] == "thinking_token":
            think_text += tok["content"]
        elif tok["type"] == "meta" and tok["event"] == "ready":
            resp_msg_id = tok["response_message_id"]
        elif tok["type"] == "done":
            break

    if resp_msg_id:
        sessions.save_turn(
            non_system + [{"role": "assistant", "content": text}],
            session_id, resp_msg_id,
        )

    msg = {"role": "assistant", "content": text}
    if think_text:
        msg["reasoning_content"] = think_text

    return jsonify({
        "id": rid, "object": "chat.completion", "created": ts, "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": -1, "completion_tokens": -1, "total_tokens": -1},
    })


def _stream_chunks(comp, rid, ts, model, non_system, session_id):
    """
    streaming response generator
    yields sse chunks as they come in from deepseek

    we save the turn right before the final chunk
    so the session is ready for the next request immediately
    """
    def _chunk(delta, finish=None):
        return "data: " + json.dumps({
            "id": rid, "object": "chat.completion.chunk",
            "created": ts, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }) + "\n\n"

    # initial chunk with role
    yield _chunk({"role": "assistant", "content": ""})

    full_text, resp_msg_id = "", None

    for tok in extract_tokens(comp):
        if tok["type"] == "token":
            full_text += tok["content"]
            yield _chunk({"content": tok["content"]})

        elif tok["type"] == "thinking_token":
            yield _chunk({"reasoning_content": tok["content"]})

        elif tok["type"] == "meta" and tok["event"] == "ready":
            resp_msg_id = tok["response_message_id"]

        elif tok["type"] == "done":
            if resp_msg_id:
                sessions.save_turn(
                    non_system + [{"role": "assistant", "content": full_text}],
                    session_id, resp_msg_id,
                )
            yield _chunk({}, finish="stop")
            break

    yield "data: [DONE]\n\n"


# entry point

if __name__ == "__main__":
    # init the pow solver on startup
    # this downloads the wasm if needed
    get_solver()

    log.info("=" * 50)
    log.info("deepseek -> openai proxy")
    log.info("  token  : %s", "set" if BEARER_TOKEN else "NOT SET")
    log.info("  debug  : %s", "on" if DEBUG else "off")
    log.info("  listen : http://0.0.0.0:%d", PORT)
    log.info("=" * 50)

    app.run(host="0.0.0.0", port=PORT, debug=DEBUG)