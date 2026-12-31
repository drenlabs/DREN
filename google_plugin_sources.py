# SPDX-License-Identifier: GPL-3.0-only
"""User-directed Google searches and plain text previews. No model-initiated requests."""
import base64
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.errors import HeaderParseError
from email.header import decode_header
import http.client
import json
import re
from threading import Event
from time import monotonic
from urllib.parse import urlencode

from agent_research import _Page


SCOPES = {
    "gmail": "https://www.googleapis.com/auth/gmail.readonly",
    "calendar": "https://www.googleapis.com/auth/calendar.events.readonly",
    "drive": "https://www.googleapis.com/auth/drive.metadata.readonly",
}
_ENDPOINTS = {
    "gmail": ("gmail.googleapis.com", "/gmail/v1/users/me/messages"),
    "calendar": ("www.googleapis.com", "/calendar/v3/calendars/primary/events"),
    "drive": ("www.googleapis.com", "/drive/v3/files"),
}
_LIMIT = 8
_MAX_RESPONSE = 2 * 1024 * 1024
_MAX_PREVIEW = 3900  # Leave room for the source label in a 4 KiB quoted passage.
_EVENT_FIELDS = "id,status,summary,start,end,location"
_FILE_FIELDS = "id,name,mimeType,modifiedTime,trashed"
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069\ud800-\udfff]")


@dataclass(frozen=True)
class PluginItem:
    key: str
    title: str
    subtitle: str
    snippet: str


class PluginSourceError(ValueError):
    def __init__(self, message, *, expired=False):
        super().__init__(message)
        self.expired = expired


def _check(cancelled, deadline):
    if cancelled.is_set():
        raise PluginSourceError("Request cancelled.")
    if monotonic() >= deadline:
        raise PluginSourceError("Google took too long to respond. Try again.")


def _key(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,1024}", value):
        raise PluginSourceError("Invalid item identifier. Search again.")
    return value


class _Reader:
    """One HTTPS connection per search or preview. Never follow a server redirect."""
    def __init__(self, service, token, cancelled):
        if not isinstance(service, str) or service not in _ENDPOINTS:
            raise PluginSourceError("Choose a supported Google service.")
        if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9._~+/=-]{1,4096}", token):
            raise PluginSourceError("Reconnect this Google account.", expired=True)
        self.cancelled = cancelled
        self.deadline = monotonic() + 25
        _check(cancelled, self.deadline)
        host, self.path = _ENDPOINTS[service]
        self.connection = http.client.HTTPSConnection(host, timeout=7)
        self.headers = {"Authorization": "Bearer " + token, "Accept": "application/json"}

    def close(self):
        self.connection.close()

    def get(self, key=None, **params):
        _check(self.cancelled, self.deadline)
        path = self.path if key is None else self.path + "/" + _key(key)
        path += "?" + urlencode(params, doseq=True)
        try:
            self.connection.request("GET", path, headers=self.headers)
            with self.connection.getresponse() as response:
                if response.status == 401:
                    raise PluginSourceError("Sign in to Google again.", expired=True)
                if response.status == 403:
                    raise PluginSourceError("Google denied access. Check the enabled API and account permissions.")
                if response.status == 404:
                    raise PluginSourceError("This item is no longer available. Search again.")
                if response.status == 429:
                    raise PluginSourceError("Google’s request limit was reached. Try again later.")
                if response.status != 200:
                    raise PluginSourceError("Google could not complete the request. Try again.")
                if response.headers.get_content_type() != "application/json":
                    raise PluginSourceError("Google returned an unexpected response.")
                data = bytearray()
                while True:
                    _check(self.cancelled, self.deadline)
                    chunk = response.read1(64 * 1024)
                    if not chunk:
                        break
                    if len(data) + len(chunk) > _MAX_RESPONSE:
                        raise PluginSourceError("This result is too large to preview.")
                    data.extend(chunk)
            _check(self.cancelled, self.deadline)
            result = json.loads(data)
        except PluginSourceError:
            raise
        except (OSError, http.client.HTTPException):
            raise PluginSourceError("Could not reach Google. Check your connection and try again.") from None
        except (ValueError, RecursionError):
            raise PluginSourceError("Google returned an invalid response.") from None
        if not isinstance(result, dict) or "error" in result or (key is not None and result.get("id") != key):
            raise PluginSourceError("Google returned an unexpected result. Search again.")
        return result


def _rows(data, name):
    rows = data.get(name, [])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise PluginSourceError("Google returned an invalid list.")
    return rows


def _plain(s):
    if not isinstance(s, str):
        return ""
    return _CONTROLS.sub("", s.replace("\r\n", "\n").replace("\r", "\n")).strip()


def _line(s, limit=240):
    text = " ".join(_plain(s).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _html_text(s):
    # Reuse the research reader. Ignore scripts, hidden text, remote images and all target URLs.
    parser = _Page()
    try:
        parser.feed(_plain(s)[:256 * 1024])
        parser.close()
    except (AssertionError, ValueError):
        raise PluginSourceError("The HTML could not be converted to text.") from None
    return "\n".join(line.strip() for line in " ".join(parser.parts).splitlines() if line.strip())


def _decode(data, charset):
    # Do not allow a sender to select arbitrary codecs or transforms.
    if charset and re.fullmatch(r"(?i)(?:iso-?8859-\d{1,2}|windows-125\d|cp125\d|gb18030|gbk|big5|shift[_-]jis|euc-jp)", charset):
        try:
            return data.decode(charset, "replace")
        except LookupError:
            pass
    return data.decode("utf-8", "replace")


def _header(part, name):
    for row in _rows(part, "headers"):
        if _line(row.get("name")).casefold() == name:
            raw = _line(row.get("value"), 2048)
            try:
                return _line("".join(_decode(value, charset) if isinstance(value, bytes) else value
                                     for value, charset in decode_header(raw)))
            except (HeaderParseError, ValueError):
                return raw[:240]
    return ""


def _mail_item(message):
    part = message.get("payload")
    if not isinstance(part, dict):
        raise PluginSourceError("This email has no readable headers.")
    return PluginItem(_key(message.get("id")), _header(part, "subject") or "(No subject)",
                      _header(part, "from"), _header(part, "date"))


def _mail_body(part, depth=0):
    """Pick one inline body, preferring text/plain over an HTML alternative."""
    if depth > 12 or part.get("filename") or _header(part, "content-disposition").lower().startswith("attachment"):
        return "", ""
    mime = _line(part.get("mimeType")).lower()
    if mime.startswith("multipart/"):
        fallback = ""
        for child in _rows(part, "parts"):
            kind, text = _mail_body(child, depth + 1)
            if text and kind == "text/plain":
                return kind, text
            fallback = fallback or text
        return "text/html", fallback
    body = part.get("body")
    if mime not in ("text/plain", "text/html") or not isinstance(body, dict) or body.get("attachmentId"):
        return "", ""
    data = body.get("data")
    if not isinstance(data, str) or not data:
        return "", ""
    try:
        raw = base64.b64decode(data + "=" * (-len(data) % 4), altchars=b"-_", validate=True)
    except ValueError:
        return "", ""
    charset = re.search(r"""(?i)\bcharset\s*=\s*["']?([-\w]+)""", _header(part, "content-type"))
    return mime, _plain(_decode(raw, charset[1] if charset else None))


def _when(event):
    start, end = event.get("start"), event.get("end")
    if not isinstance(start, dict) or not isinstance(end, dict):
        return "Time unavailable"
    if start.get("date"):
        try:
            first = date.fromisoformat(start["date"])
            # Google all-day event end dates are exclusive.
            last = date.fromisoformat(end.get("date")) - timedelta(days=1)
        except (TypeError, ValueError, OverflowError):
            return "Time unavailable"
        return (str(first) if first == last else f"{first} – {last}") + " (all day)"
    values = []
    for when in (start, end):
        stamp = _line(when.get("dateTime"), 40).replace("T", " ", 1)
        zone = _line(when.get("timeZone"), 64)
        if stamp:
            values.append(stamp + (" " + zone if zone and not re.search(r"Z$|[+-]\d\d:\d\d$", stamp) else ""))
    return " – ".join(values) or "Time unavailable"


def _event_item(row):
    return PluginItem(_key(row.get("id")), _line(row.get("summary")) or "(Untitled event)",
                      _when(row), _line(row.get("location")))


def _drive_item(row):
    return PluginItem(_key(row.get("id")), _line(row.get("name")) or "(Untitled file)",
                      _line(row.get("modifiedTime")).replace("T", " ", 1),
                      _line(row.get("mimeType")).removeprefix("application/vnd.google-apps."))


def _drive_link(row):
    # Drop query strings (including resource keys) and fragments. Keep only direct first-party paths.
    url = row.get("webViewLink")
    if not isinstance(url, str):
        return ""
    path = re.split(r"[?#]", url, maxsplit=1)[0]
    if re.fullmatch(r"https://(?:docs|drive)\.google\.com/(?:file/d|document/d|spreadsheets/d|presentation/d|"
                    r"forms/d|drawings/d|drive/folders)/" + re.escape(_key(row.get("id"))) +
                    r"(?:/(?:edit|view|preview))?/?", path):
        return path
    return ""


def search(service: str, token: str, query: str, cancelled: Event) -> list[PluginItem]:
    """Fetch one page of metadata. Message bodies are fetched only by preview()."""
    if not isinstance(query, str) or len(query) > 400 or _CONTROLS.search(query) or "\n" in query:
        raise PluginSourceError("Enter a single-line search of up to 400 characters.")
    query = query.strip()
    terms = {"q": query} if query else {}
    with closing(_Reader(service, token, cancelled)) as api:
        if service == "gmail":
            page = api.get(maxResults=_LIMIT, fields="messages(id)", **terms)
            items = []
            for row in _rows(page, "messages")[:_LIMIT]:
                mail = api.get(_key(row.get("id")), format="metadata", metadataHeaders=["Subject", "From", "Date"],
                               fields="id,payload(headers)")
                items.append(_mail_item(mail))
            return items
        if service == "calendar":
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            page = api.get(maxResults=_LIMIT, singleEvents="true", orderBy="startTime", timeMin=now,
                           fields=f"items({_EVENT_FIELDS})", **terms)
            return [_event_item(event) for event in _rows(page, "items")[:_LIMIT] if event.get("status") != "cancelled"]
        clause = "trashed = false"
        if query:
            name = query.replace("\\", "\\\\").replace("'", "\\'")
            clause += f" and name contains '{name}'"
        page = api.get(pageSize=_LIMIT, spaces="drive", orderBy="modifiedTime desc",
                       q=clause, fields=f"files({_FILE_FIELDS})")
        return [_drive_item(file) for file in _rows(page, "files")[:_LIMIT] if not file.get("trashed")]


def preview(service: str, token: str, item: PluginItem, cancelled: Event) -> str:
    """Re-read just the selected resource. Never follow attachment or file download links."""
    if not isinstance(item, PluginItem):
        raise PluginSourceError("Select an item to preview.")
    key = _key(item.key)
    with closing(_Reader(service, token, cancelled)) as api:
        if service == "gmail":
            row = api.get(key, format="full", fields="id,payload")
            mail = _mail_item(row)
            kind, text = _mail_body(row["payload"])
            if kind == "text/html":
                text = _html_text(text)
            body = text or "[No readable inline message. Attachments are omitted.]"
            result = f"Subject: {mail.title}\nFrom: {mail.subtitle}\nDate: {mail.snippet}\n\n{body}"
        elif service == "calendar":
            row = api.get(key, fields=_EVENT_FIELDS + ",description")
            if row.get("status") == "cancelled":
                raise PluginSourceError("This event was cancelled. Search again.")
            event = _event_item(row)
            result = f"Event: {event.title}\nWhen: {event.subtitle}"
            if event.snippet:
                result += "\nLocation: " + event.snippet
            result += "\n\n" + _html_text(row.get("description"))
        else:
            row = api.get(key, fields=_FILE_FIELDS + ",size,webViewLink")
            if row.get("trashed"):
                raise PluginSourceError("This file is in the trash. Search again.")
            file = _drive_item(row)
            result = f"File: {file.title}\nType: {file.snippet}\nModified: {file.subtitle}"
            size = _line(row.get("size"))
            if re.fullmatch(r"[0-9]{1,20}", size):
                result += f"\nSize: {size} bytes"
            if link := _drive_link(row):
                result += "\n" + link
        _check(cancelled, api.deadline)
    result = _plain(result)
    raw = result.encode("utf-8")
    if len(raw) <= _MAX_PREVIEW:
        return result
    suffix = "\n[Excerpt shortened]"
    return raw[:_MAX_PREVIEW - len(suffix)].decode("utf-8", "ignore").rstrip() + suffix
