"""Per-visitor state held in memory.

Every browser generates a random id (stored in localStorage) and sends it as ``X-Session-Id``.
That keeps one visitor's upload and trained model separate from everyone else's on a shared
Render instance. State lives in RAM: it is lost on restart/redeploy and the number of live
sessions is capped, so the least recently used one is evicted first.
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from fastapi import Header, HTTPException

MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "8"))
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_HOURS", "3")) * 3600
_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def new_job() -> dict:
    return {"state": "idle", "progress": 0.0, "message": "", "error": None}


@dataclass
class Session:
    sid: str
    listings: object = None
    report: dict | None = None
    calendar: object = None
    factors: object = None
    bundle: object = None
    source: str = "none"
    job: dict = field(default_factory=new_job)
    last_used: float = field(default_factory=time.time)


_store: "OrderedDict[str, Session]" = OrderedDict()
_guard = threading.Lock()


def get_session(x_session_id: str = Header(..., alias="X-Session-Id")) -> Session:
    if not _ID_PATTERN.match(x_session_id):
        raise HTTPException(400, "Missing or malformed X-Session-Id header.")
    now = time.time()
    with _guard:
        for sid in [k for k, v in _store.items() if now - v.last_used > SESSION_TTL_SECONDS]:
            del _store[sid]
        sess = _store.get(x_session_id)
        if sess is None:
            sess = Session(sid=x_session_id)
            _store[x_session_id] = sess
            while len(_store) > MAX_SESSIONS:
                oldest = next(iter(_store))
                if oldest == x_session_id:
                    break
                del _store[oldest]
        sess.last_used = now
        _store.move_to_end(x_session_id)
        return sess
