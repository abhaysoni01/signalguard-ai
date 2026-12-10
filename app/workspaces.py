"""Single-worker browser workspace dispatcher. Cookies contain only random handles."""
import secrets
import time
from collections import deque
from dataclasses import dataclass, field

from starlette.requests import Request
from starlette.responses import JSONResponse


@dataclass
class Entry:
    app: object
    last: float
    active: int = 0
    researching: bool = False
    writes: deque = field(default_factory=deque)


class BrowserWorkspaces:
    def __init__(self, app, factory):
        self.app = app
        self.factory = factory
        self.entries = {}
        self.first = True

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"].startswith("/assets/") or scope["path"] == "/healthz":
            return await self.app(scope, receive, send)
        req = Request(scope)
        now = time.monotonic()
        for key, value in list(self.entries.items()):
            if not value.active and now - value.last > 1800:
                del self.entries[key]
        key = req.cookies.get("sg_workspace")
        fresh = key not in self.entries
        if fresh:
            if len(self.entries) >= 16:
                return await JSONResponse({"detail": "All demo workspaces are occupied."}, 503)(scope, receive, send)
            key = secrets.token_urlsafe(32)
            self.entries[key] = Entry(self.app if self.first else self.factory(), now)
            self.first = False
        entry = self.entries[key]
        entry.last = now
        research = req.method == "POST" and (scope["path"].endswith(("/analyses", "/shocks")) or scope["path"] == "/api/v1/simulation/run")
        if research and (entry.researching or sum(e.researching for e in self.entries.values()) >= 3):
            return await JSONResponse({"detail": "Research capacity in use. Retry after the current run."}, 429)(scope, receive, send)
        if req.method == "POST":
            while entry.writes and entry.writes[0] < now - 60:
                entry.writes.popleft()
            if len(entry.writes) >= 12 or entry.active >= 4:
                return await JSONResponse({"detail": "Workspace busy. Retry shortly."}, 429)(scope, receive, send)
            entry.writes.append(now)
        async def respond(message):
            if message["type"] == "http.response.start":
                headers = list(message["headers"])
                headers.append((b"cache-control", b"no-store"))
                if fresh:
                    cookie = f"sg_workspace={key}; Path=/; HttpOnly; SameSite=Strict"
                    if scope["scheme"] == "https":
                        cookie += "; Secure"
                    headers.append((b"set-cookie", cookie.encode()))
                message = {**message, "headers": headers}
            await send(message)
        if research:
            entry.researching = True
        entry.active += 1
        try:
            await entry.app(scope, receive, respond)
        finally:
            if research:
                entry.researching = False
            entry.active -= 1
            entry.last = time.monotonic()

