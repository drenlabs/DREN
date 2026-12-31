# SPDX-License-Identifier: GPL-3.0-only
"""Google desktop sign-in for read-only plugins. Call these blocking functions off the UI thread.

Credentials live only in their owning process. Use the OS browser for consent.
https://developers.google.com/identity/protocols/oauth2/native-app
"""
from __future__ import annotations

from base64 import urlsafe_b64encode
from dataclasses import dataclass, field
import hashlib
from http.client import HTTPException, HTTPSConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import secrets
from threading import Event, Lock
from time import monotonic
from urllib.parse import parse_qs, urlencode


_SCOPES = frozenset("https://www.googleapis.com/auth/" + name for name in (
    "gmail.readonly", "calendar.events.readonly", "drive.metadata.readonly"))
_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_TIMEOUT = 180
_LIMIT = 64 * 1024
_CLIENT_ERROR = "Choose the downloaded Google OAuth client JSON for a Desktop app."
_TOKEN_ERROR = "Google didn't return a valid sign-in. Connect again."
_EXPIRED = "Google access has expired or was revoked. Connect again."


class PluginAuthError(ValueError):
    """Safe to display. Never include Google payloads, browser URLs or local paths."""


@dataclass(frozen=True)
class Client:
    client_id: str
    client_secret: str = field(default="", repr=False)

    def __post_init__(self):
        if (not isinstance(self.client_id, str)
                or not re.fullmatch(r"[a-zA-Z0-9_-]{1,256}\.apps\.googleusercontent\.com", self.client_id)
                or not isinstance(self.client_secret, str)
                or not re.fullmatch(r"[\x21-\x7e]{0,512}", self.client_secret)):
            raise PluginAuthError(_CLIENT_ERROR)


@dataclass(eq=False, repr=False)
class Grant:
    client: Client
    scope: str
    _access: str
    _refresh: str
    _expires: float
    _lock: Lock = field(default_factory=Lock, init=False)


def _check(cancelled: Event):
    if cancelled.is_set():
        raise PluginAuthError("Google connection cancelled.")


def load_client(path: str) -> Client:
    """Import only public desktop client configuration, never its supplied endpoints."""
    try:
        source = Path(path)
        if source.is_file():
            with source.open("rb") as stream:
                data = stream.read(_LIMIT + 1)
            if len(data) <= _LIMIT:
                record = json.loads(data.decode("utf-8-sig"))["installed"]
                return Client(record["client_id"], record.get("client_secret", ""))
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        pass
    raise PluginAuthError(_CLIENT_ERROR)


class _Callback(BaseHTTPRequestHandler):
    def log_message(self, *args):
        # Default logging would disclose the authorization code and state.
        pass

    def do_GET(self):
        server = self.server
        valid = False
        if self.path.startswith("/?") and self.headers.get_all("Host") == [server.host_header]:
            try:
                fields = parse_qs(self.path[2:], keep_blank_values=True, max_num_fields=24,
                                  encoding="ascii", errors="strict")
            except ValueError:
                fields = {}
            states = fields.get("state", [])
            codes = fields.get("code", [])
            errors = fields.get("error", [])
            if (len(states) == 1 and states[0].isascii() and secrets.compare_digest(states[0], server.state)
                    and fields.get("iss", ["https://accounts.google.com"]) == ["https://accounts.google.com"]):
                if len(codes) == 1 and not errors and re.fullmatch(r"[\x21-\x7e]{1,4096}", codes[0]):
                    server.code = codes[0]
                    valid = True
                elif len(errors) == 1 and not codes:
                    server.denied = True
                    valid = True
        message = (b"Return to DREN to finish connecting. You can close this tab." if server.code
                   else b"Sign-in cancelled. Return to DREN." if valid
                   else b"Invalid sign-in request.")
        self.send_response(200 if valid else 400)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
        self.send_header("Content-Length", str(len(message)))
        self.end_headers()
        self.wfile.write(message)


class _Loopback(HTTPServer):
    allow_reuse_address = False
    timeout = .15

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Callback)
        self.host_header = f"127.0.0.1:{self.server_port}"
        self.state = secrets.token_urlsafe(32)
        self.code = ""
        self.denied = False

    def get_request(self):
        sock, address = super().get_request()
        sock.settimeout(.75)
        return sock, address

    def handle_error(self, *args):
        # Disconnects (e.g. a browser's speculative connection) are harmless.
        pass


def _post(fields, cancelled, *, revoke_token=False):
    """Pinned HTTPS destination, form body only, no redirects or URL query tokens."""
    _check(cancelled)
    conn = HTTPSConnection("oauth2.googleapis.com", timeout=12)
    try:
        conn.request("POST", "/revoke" if revoke_token else "/token", body=urlencode(fields),
                     headers={"Content-Type": "application/x-www-form-urlencoded"})
        response = conn.getresponse()
        raw = response.read(_LIMIT + 1)
        status = response.status
    except (HTTPException, OSError):
        raise PluginAuthError("Could not reach Google. Check the connection and try again.") from None
    finally:
        conn.close()
    if revoke_token:
        if status != 200:
            raise PluginAuthError("Google did not confirm revocation. Check your Google Account connections.")
        return
    _check(cancelled)
    try:
        data = json.loads(raw) if len(raw) <= _LIMIT else None
    except (ValueError, RecursionError):
        data = None
    if not isinstance(data, dict):
        raise PluginAuthError(_TOKEN_ERROR)
    if status != 200:
        if data.get("error") == "invalid_grant":
            raise PluginAuthError(_EXPIRED)
        if data.get("error") in ("invalid_client", "unauthorized_client"):
            raise PluginAuthError(_CLIENT_ERROR)
        raise PluginAuthError(_TOKEN_ERROR)
    return data


def _token(client, scope, cancelled, *, previous="", **fields):
    if client.client_secret:
        fields["client_secret"] = client.client_secret
    fields["client_id"] = client.client_id
    start = monotonic()
    data = _post(fields, cancelled)
    # A refresh may omit the scope when it is unchanged. Never accept extra scopes.
    returned = data.get("scope", scope if previous else "")
    if not isinstance(returned, str) or returned.split() != [scope]:
        raise PluginAuthError("Google did not confirm the requested read-only permission. Connect again.")
    access = data.get("access_token")
    refresh = data.get("refresh_token", previous)
    lifetime = data.get("expires_in")
    if (not isinstance(access, str) or not re.fullmatch(r"[A-Za-z0-9._~+/\-]{1,8192}=*", access)
            or not isinstance(refresh, str) or not re.fullmatch(r"[\x21-\x7e]{0,8192}", refresh)
            or not isinstance(data.get("token_type"), str) or data["token_type"].lower() != "bearer"
            or type(lifetime) is not int or not 0 < lifetime <= 86400):
        raise PluginAuthError(_TOKEN_ERROR)
    return Grant(client, scope, access, refresh, start + lifetime)


def authorize(client: Client, scope: str, open_browser, cancelled: Event) -> Grant:
    """Emit the system-browser URL. The callback should hand it off and return promptly."""
    _check(cancelled)
    if not isinstance(client, Client):
        raise PluginAuthError(_CLIENT_ERROR)
    if not isinstance(scope, str) or scope not in _SCOPES:
        raise PluginAuthError("Choose one supported read-only Google permission.")
    verifier = secrets.token_urlsafe(64)
    challenge = urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=")
    try:
        with _Loopback() as server:
            redirect = f"http://{server.host_header}/"
            params = dict(response_type="code", client_id=client.client_id, scope=scope,
                          redirect_uri=redirect, state=server.state, code_challenge_method="S256",
                          code_challenge=challenge, access_type="offline", prompt="select_account")
            deadline = monotonic() + _TIMEOUT
            try:
                opened = open_browser(_AUTH_URL + "?" + urlencode(params))
            except Exception:
                opened = False
            if opened is False:
                raise PluginAuthError("Could not open your system browser. Check your default browser.")
            while not server.code and not server.denied:
                _check(cancelled)
                if monotonic() >= deadline:
                    raise PluginAuthError("Google sign-in timed out. Connect again.")
                server.handle_request()
            if server.denied:
                raise PluginAuthError("Google sign-in was declined. Check the account and consent settings.")
    except OSError:
        raise PluginAuthError("Could not open a local sign-in callback. Check loopback access.") from None
    return _token(client, scope, cancelled, code=server.code, redirect_uri=redirect,
                  grant_type="authorization_code", code_verifier=verifier)


def access_token(grant: Grant, cancelled: Event) -> str:
    """Refresh only in memory, rechecking the permission before updating the grant."""
    with grant._lock:
        _check(cancelled)
        if monotonic() + 30 >= grant._expires:
            if not grant._refresh:
                raise PluginAuthError(_EXPIRED)
            new = _token(grant.client, grant.scope, cancelled, previous=grant._refresh,
                         grant_type="refresh_token", refresh_token=grant._refresh)
            grant._access, grant._refresh, grant._expires = new._access, new._refresh, new._expires
        return grant._access


def revoke(grant: Grant, cancelled: Event) -> None:
    """Explicit user action only. Google revocation affects the whole Google project."""
    with grant._lock:
        _check(cancelled)
        token = grant._refresh or grant._access
        if token:
            _post({"token": token}, cancelled, revoke_token=True)
            grant._refresh = grant._access = ""
            grant._expires = 0
