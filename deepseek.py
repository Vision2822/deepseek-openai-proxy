"""
deepseek web api client

deepseek has a web chat api thats not the same as their official api
this talks to chat.deepseek.com directly
the same backend their website uses

we handle three things here
- creating chat sessions
- sending completions with pow
- parsing the sse stream they send back

the sse format is a bit weird
they use custom event types like "ready" and "close"
and the data events use this json diff format with v o p fields
v is the value
o is the operation like APPEND
p is the path

we normalize all that into simple token dicts
so the rest of the code doesnt have to deal with it
"""

import json
import base64
import requests

from config import DEEPSEEK_BASE, BEARER_TOKEN, DEBUG, log
import pow as pow_solver


# headers that deepseek expects
# we pretend to be chrome on windows
# the x-headers are what their web client sends
def _headers(pow_response=None):
    h = {
        "accept": "*/*",
        "accept-language": "en-US,en;q=0.7",
        "authorization": f"Bearer {BEARER_TOKEN}",
        "content-type": "application/json",
        "origin": DEEPSEEK_BASE,
        "referer": f"{DEEPSEEK_BASE}/",
        "user-agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/132.0.0.0 Safari/537.36"
        ),
        "x-app-version": "20241129.1",
        "x-client-locale": "en_US",
        "x-client-platform": "web",
        "x-client-version": "1.0.0-always",
    }
    if pow_response:
        h["x-ds-pow-response"] = pow_response
    return h


def create_session():
    """
    create a new chat session on deepseek
    returns the session id
    every conversation needs its own session
    """
    r = requests.post(
        f"{DEEPSEEK_BASE}/api/v0/chat_session/create",
        headers=_headers(),
        json={},
    )
    r.raise_for_status()
    sid = r.json()["data"]["biz_data"]["id"]
    log.info("created session %s", sid)
    return sid


def _fetch_challenge():
    """get a fresh pow challenge from deepseek"""
    r = requests.post(
        f"{DEEPSEEK_BASE}/api/v0/chat/create_pow_challenge",
        headers=_headers(),
        json={"target_path": "/api/v0/chat/completion"},
    )
    r.raise_for_status()
    return r.json()["data"]["biz_data"]["challenge"]


def _solve_pow():
    """
    fetch a challenge then solve it then encode the result
    returns a base64 string that goes in the x-ds-pow-response header
    this has to happen before every single completion request
    """
    ch = _fetch_challenge()
    answer = pow_solver.solve(ch)
    payload = {
        "algorithm": ch["algorithm"],
        "challenge": ch["challenge"],
        "salt": ch["salt"],
        "answer": answer,
        "signature": ch["signature"],
        "target_path": ch["target_path"],
    }
    return base64.b64encode(json.dumps(payload).encode()).decode()


def send_completion(
    session_id,
    prompt,
    *,
    thinking_enabled=False,
    search_enabled=False,
    parent_message_id=None,
):
    """
    send a chat completion request to deepseek
    returns the raw streaming response

    parent_message_id is the key thing here
    see deepseek threads messages using parent ids
    first message in a session has no parent
    but every message after that needs to point to the previous assistant response
    thats how it knows which message you are replying to
    """
    pow_header = _solve_pow()
    body = {
        "chat_session_id": session_id,
        "parent_message_id": parent_message_id,
        "prompt": prompt,
        "ref_file_ids": [],
        "thinking_enabled": thinking_enabled,
        "search_enabled": search_enabled,
        "preempt": False,
    }

    if DEBUG:
        log.debug(
            "completion -> session=%s parent=%s prompt=%.60s",
            session_id[:8], parent_message_id, prompt,
        )

    r = requests.post(
        f"{DEEPSEEK_BASE}/api/v0/chat/completion",
        headers=_headers(pow_header),
        json=body,
        stream=True,
    )
    log.info("completion http %d", r.status_code)
    r.raise_for_status()
    return r


# sse parsing below
# deepseek sends server sent events in a custom format
# we parse that into clean token dicts

def _iter_sse(response):
    """
    low level sse parser
    reads the raw byte stream and yields (event_type, parsed_json) tuples

    sse format is basically
    event: something
    data: {"json": "here"}
    then a blank line to separate events

    we handle all the newline edge cases here
    so nothing else has to worry about it
    """
    buf = ""
    for chunk in response.iter_content(chunk_size=4096, decode_unicode=True):
        if not chunk:
            continue
        buf += chunk.replace("\r\n", "\n").replace("\r", "\n")
        while "\n\n" in buf:
            raw, buf = buf.split("\n\n", 1)
            if not raw.strip():
                continue
            etype, data_lines = None, []
            for line in raw.split("\n"):
                if line.startswith("event:"):
                    etype = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())
            if data_lines:
                try:
                    parsed = json.loads("\n".join(data_lines))
                    if DEBUG:
                        log.debug("sse %s -> %.200s", etype, json.dumps(parsed))
                    yield etype, parsed
                except json.JSONDecodeError:
                    pass


def extract_tokens(response):
    """
    high level token extractor
    takes the raw sse stream and turns it into simple dicts

    the dicts look like this
    {"type": "token", "content": "hello"}           - normal text
    {"type": "thinking_token", "content": "hmm"}    - reasoning content
    {"type": "meta", "event": "ready", ...}         - metadata with message ids
    {"type": "done"}                                 - stream is finished

    the meta event is important
    thats where we get response_message_id
    which becomes parent_message_id for the next turn
    thats how multi turn works

    now the actual data format is a bit funky
    first event is usually a full snapshot with v as a dict
    after that its incremental updates with o=APPEND and v as a string
    we handle both cases here
    """
    for etype, data in _iter_sse(response):
        if etype == "close":
            yield {"type": "done"}
            return

        if etype == "ready":
            yield {
                "type": "meta",
                "event": "ready",
                "response_message_id": data.get("response_message_id"),
                "request_message_id": data.get("request_message_id"),
            }
            continue

        # skip other named events we dont care about
        if etype is not None:
            continue

        v, o, p = data.get("v"), data.get("o"), data.get("p")

        # full snapshot - first event usually
        # v is a dict with response.fragments
        if isinstance(v, dict) and "response" in v:
            for frag in v["response"].get("fragments", []):
                ct = frag.get("content", "")
                if ct:
                    kind = (
                        "thinking_token"
                        if frag.get("type") == "THINKING"
                        else "token"
                    )
                    yield {"type": kind, "content": ct}
            continue

        # incremental append - most events are this
        # v is just the new text to append
        # p tells us if its thinking or normal content
        if o == "APPEND" and isinstance(v, str):
            kind = (
                "thinking_token"
                if p and "thinking" in p.lower()
                else "token"
            )
            yield {"type": kind, "content": v}
            continue

        # bare string with no operation
        # sometimes happens just treat it as a normal token
        if isinstance(v, str) and p is None and o is None:
            yield {"type": "token", "content": v}