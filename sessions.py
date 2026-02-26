"""
multi turn session manager

this is the thing that makes conversations work across multiple messages

see the problem is openai clients send the full message history every time
like [user, assistant, user, assistant, user]
but deepseek uses session ids and parent message ids to thread conversations

so we need to figure out if a new request is a continuation of an existing
conversation or a brand new one

the way we do this is by matching message prefixes
when a request comes in we take all messages except the last user message
thats the "context" - everything that happened before
then we look through our stored sessions and find one whose stored messages
match that context exactly

if we find a match we reuse that session and set parent_message_id
to the last response_message_id we got from deepseek
thats how deepseek knows which message we are replying to

if no match we create a fresh session

after each turn we save the full message history including the new
assistant response so the next turn can find us

+ we have a ttl so old sessions get cleaned up
+ we cap the total number of sessions so we dont leak memory
"""

import time
import threading

from config import log, DEBUG
from deepseek import create_session


class SessionManager:
    def __init__(self, max_sessions=50, ttl_seconds=1800):
        self._lock = threading.Lock()
        self._sessions = {}   # session_id -> state dict
        self._max = max_sessions
        self._ttl = ttl_seconds

    def get_session(self, non_system_messages):
        """
        figure out which deepseek session to use for this request
        returns (session_id, parent_message_id or none, is_new)

        if theres only one message its definitely a new conversation
        no need to even check

        otherwise we strip the last user message to get the context
        and try to match it against stored sessions
        """
        if len(non_system_messages) <= 1:
            return create_session(), None, True

        context = [
            {"role": m["role"], "content": m["content"]}
            for m in non_system_messages[:-1]
        ]

        with self._lock:
            self._evict_expired()
            for entry in self._sessions.values():
                if self._matches(entry["messages_so_far"], context):
                    entry["last_used"] = time.time()
                    entry["turn_count"] += 1
                    log.info(
                        "reusing session %s (turn %d, parent=%s)",
                        entry["session_id"][:8],
                        entry["turn_count"],
                        entry["last_response_message_id"],
                    )
                    return (
                        entry["session_id"],
                        entry["last_response_message_id"],
                        False,
                    )

        # no match so we make a new one
        sid = create_session()
        self._maybe_evict_oldest()
        return sid, None, True

    def save_turn(self, all_messages, session_id, response_message_id):
        """
        save a completed turn so the next request can find this session

        all_messages should include everything up to and including the
        new assistant response
        thats important because the next request will send all of that
        plus a new user message
        and when we strip the last user message we should get exactly
        what we stored here
        thats how the matching works
        """
        stored = [
            {"role": m["role"], "content": m["content"]}
            for m in all_messages
        ]
        with self._lock:
            prev = self._sessions.get(session_id, {})
            self._sessions[session_id] = {
                "session_id": session_id,
                "last_response_message_id": response_message_id,
                "last_used": time.time(),
                "turn_count": prev.get("turn_count", 0) + 1,
                "messages_so_far": stored,
            }
        if DEBUG:
            log.debug(
                "saved session %s (%d msgs, next_parent=%s)",
                session_id[:8], len(stored), response_message_id,
            )

    def stats(self):
        """current state of all sessions for the health endpoint"""
        with self._lock:
            return {
                "active_sessions": len(self._sessions),
                "sessions": [
                    {
                        "id": v["session_id"][:8] + "...",
                        "turns": v["turn_count"],
                        "messages": len(v.get("messages_so_far", [])),
                        "parent_msg_id": v.get("last_response_message_id"),
                        "idle_seconds": int(time.time() - v["last_used"]),
                    }
                    for v in self._sessions.values()
                ],
            }

    def clear(self):
        """nuke everything and return how many we cleared"""
        with self._lock:
            n = len(self._sessions)
            self._sessions.clear()
            return n

    # internals below

    @staticmethod
    def _matches(stored, context):
        """
        check if stored messages match the context exactly
        same length same roles same content
        pretty straightforward
        """
        if len(stored) != len(context):
            return False
        return all(
            s["role"] == c["role"] and s["content"] == c["content"]
            for s, c in zip(stored, context)
        )

    def _evict_expired(self):
        """remove sessions that have been idle too long"""
        now = time.time()
        dead = [k for k, v in self._sessions.items()
                if now - v["last_used"] > self._ttl]
        for k in dead:
            self._sessions.pop(k)

    def _maybe_evict_oldest(self):
        """if we are at capacity kick out the oldest session"""
        with self._lock:
            if len(self._sessions) >= self._max:
                oldest = min(
                    self._sessions,
                    key=lambda k: self._sessions[k]["last_used"],
                )
                self._sessions.pop(oldest)