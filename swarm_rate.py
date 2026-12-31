# SPDX-License-Identifier: GPL-3.0-only
"""In-memory API concurrency feedback for a single provider/account. No retries."""
from datetime import datetime
from email.utils import parsedate_to_datetime
from math import ceil
import re
from time import monotonic, time


# https://developers.openai.com/api/docs/guides/rate-limits#rate-limits-in-headers
# https://console.groq.com/docs/rate-limits
# https://platform.claude.com/docs/en/api/rate-limits
_QUOTAS = (
    *((f"x-ratelimit-remaining-{k}", f"x-ratelimit-reset-{k}", k != "requests")
      for k in ("requests", "tokens", "project-tokens")),
    *((f"anthropic-ratelimit-{k}-remaining", f"anthropic-ratelimit-{k}-reset", k != "requests")
      for k in ("requests", "tokens", "input-tokens", "output-tokens")),
)
_UNITS = {"ms": .001, "s": 1, "m": 60, "h": 3600, "d": 86400}
_INTERVAL = re.compile(r"([0-9]{1,10}(?:\.[0-9]+)?)(ms|s|m|h|d)")


def _text(value):
    if isinstance(value, str):
        return value.strip().lower()
    # Qt returns QByteArray pairs. Avoid converting arbitrary numbers via bytes(n).
    try:
        return memoryview(value).tobytes().decode("ascii", "replace").strip().lower()
    except (TypeError, ValueError):
        return ""


def _seconds(value, wall):
    """Relative seconds, compound intervals, RFC 3339 or HTTP-date (RFC 9110)."""
    if not value or len(value) > 96:
        return None
    if re.fullmatch(r"[0-9]{1,10}(?:\.[0-9]+)?", value):
        return float(value)
    if value[-1] in _UNITS:
        seconds = 0.
        pos = 0
        for part in _INTERVAL.finditer(value):
            if pos != part.start():
                return None
            seconds += float(part[1]) * _UNITS[part[2]]
            pos = part.end()
        return seconds if pos == len(value) else None
    try:
        date = (parsedate_to_datetime(value) if "," in value
                else datetime.fromisoformat(value.upper().replace("Z", "+00:00")))
        if date.tzinfo:
            return max(0., date.timestamp() - wall())
    except (TypeError, ValueError, OverflowError, OSError):
        pass
    return None


class ApiPacer:
    """Keep one per connection across runs. All deadlines use monotonic time."""

    def __init__(self, *, clock=monotonic, wall=time):
        self._clock, self._wall = clock, wall
        self._window = 4
        self._good = self._strikes = 0
        self._tokens = None
        self._until = 0.
        self._remaining = {}

    def delay_ms(self):
        """Time until new requests may start. Bound each timer to Qt's int range."""
        return min(2_147_483_647, max(0, ceil((self._until - self._clock()) * 1000)))

    def capacity(self, local_limit):
        """Maximum total requests in flight, including any already running."""
        now = self._clock()
        if now < self._until:
            return 0
        limit = min(self._window, max(0, local_limit))
        for count, until, tokens in self._remaining.values():
            if now < until:
                # A future request's length is unknown. Allow a single probe
                # with positive headroom when the previous answer was expensive.
                slots = max(1, count // (self._tokens or 2048)) if tokens else count
                limit = min(limit, slots)
        return limit

    def observe(self, status, headers=None):
        """Call once per HTTP generation response. Retain only numerical limits."""
        pairs = headers.items() if hasattr(headers, "items") else headers or ()
        data = {_text(k): _text(v) for k, v in pairs}
        now = self._clock()
        retry = _seconds(data.get("retry-after"), self._wall) if status in (429, 503) else None
        for key, reset, tokens in _QUOTAS:
            value = data.get(key, "")
            prior = self._remaining.get(key)
            active = prior is not None and now < prior[1]
            if re.fullmatch(r"[0-9]{1,18}", value):
                count = int(value)
                if active and count > prior[0]:
                    # Parallel requests can finish out of order. A larger
                    # count cannot reopen the current window or move its reset.
                    continue
                seconds = _seconds(data.get(reset), self._wall)
                until = now + ((retry or 60) if seconds is None else max(.001, seconds))
            elif active:
                # Some routes return rate headers intermittently.
                count, until, _ = prior
                count = max(0, count - ((self._tokens or 2048) if tokens else 1))
            else:
                continue
            self._remaining[key] = (count, until, tokens)
            if count == 0:
                self._until = max(self._until, until)
        if status == 429 or retry is not None:
            self._window = max(1, self._window // 2)
            self._good = 0
            self._strikes = min(self._strikes + 1, 7)
            delay = retry if retry else min(60, 2 ** (self._strikes - 1))
            self._until = max(self._until, now + delay)

    def success(self, tokens=None):
        """One successful model turn. Grow by one slot per clean window."""
        if type(tokens) is int and tokens > 0:
            self._tokens = tokens if self._tokens is None else (3 * self._tokens + tokens + 3) // 4
        if self.delay_ms():
            return
        self._strikes = 0
        self._good += 1
        if self._good >= self._window:
            self._window += 1
            self._good = 0
