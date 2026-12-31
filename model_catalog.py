# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Read Ollama's public library and its tag pages without contacting model publishers."""
from __future__ import annotations

import codecs
import hashlib
import json
from html.parser import HTMLParser
import re

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest


LIBRARY = "https://ollama.com/library"
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", re.ASCII)
NUMBER_UNIT = r"\d+(?:\.\d+)?\s*(?:[KMGT]i?B|B)"
SIZE = re.compile(rf"{NUMBER_UNIT}(?:\s*[-–]\s*{NUMBER_UNIT})?", re.I | re.ASCII)
PARAMETERS = re.compile(r"e?(?:\d+x)?\d+(?:\.\d+)?[mbt]", re.I | re.ASCII)
CONTEXT = re.compile(r"([\d,.]+[KMB]?) context window", re.I | re.ASCII)
INPUT = re.compile(r"([A-Za-z]+(?:, [A-Za-z]+)*) input", re.ASCII)
QUANT = re.compile(r"(?:^|-)(iq[1-4](?:_[a-z0-9]+)*|q[1-8](?:_[a-z0-9]+)*|bf16|fp(?:16|32)|f(?:16|32))$", re.I | re.ASCII)
MAX_PAGE_BYTES = 16 * 1024 * 1024


class _CatalogPage(HTMLParser):
    """Both mobile and desktop links point to the same tag. Keep the richer row."""

    def __init__(self, family):
        super().__init__(convert_charrefs=True)
        self.family = family
        self.entries = {}
        self.name = ""
        self.parts = []
        self.first_paragraph = None
        self.reading_paragraph = False
        self.badges = []
        self.badge_parts = None

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.name = ""
            href = dict(attrs).get("href") or ""
            href = href.removeprefix("https://ollama.com/")
            href = "/" + href if href.startswith("library/") else href
            if not href.startswith("/library/"):
                return
            ref = href[len("/library/"):]
            if self.family:
                model, separator, variant = ref.partition(":")
                if model != self.family or not separator or not NAME.fullmatch(variant):
                    return
            elif not NAME.fullmatch(ref):
                return
            self.name = ref
            self.parts = []
            self.first_paragraph = None
            self.reading_paragraph = False
            self.badges = []
            self.badge_parts = None
        elif self.name and not self.family and tag == "span":
            if "rounded-md" in (dict(attrs).get("class") or "").split():
                self.badge_parts = []
        elif self.name and tag == "p" and self.first_paragraph is None:
            self.first_paragraph = []
            self.reading_paragraph = True

    def handle_data(self, data):
        if self.name:
            if self.family:
                self.parts.append(data)
            if self.badge_parts is not None:
                self.badge_parts.append(data)
            if self.reading_paragraph:
                self.first_paragraph.append(data)

    def handle_endtag(self, tag):
        if tag == "span" and self.badge_parts is not None:
            self.badges.append("".join(self.badge_parts).strip())
            self.badge_parts = None
        if tag == "p":
            self.reading_paragraph = False
        if tag != "a" or not self.name:
            return
        if self.family:
            self._store_variant()
        else:
            description = " ".join("".join(self.first_paragraph or []).split())
            entry = self.entries.setdefault(self.name, {
                "name": self.name, "description": "", "capabilities": [], "parameters": [],
            })
            for badge in self.badges:
                if PARAMETERS.fullmatch(badge):
                    entry["parameters"].append(badge[:-1] + badge[-1].upper())
                elif re.fullmatch(r"[a-z][a-z-]{0,30}", badge):
                    entry["capabilities"].append(badge)
            if description:
                entry["description"] = description[:1000]
        self.name = ""

    def _store_variant(self):
        tag = self.name.split(":", 1)[1].lower()
        quant = QUANT.search(tag)
        entry = self.entries.setdefault(self.name, {
            "name": self.name, "size": "", "cloud": tag == "cloud" or tag.endswith("-cloud"),
            "context": "", "input": "", "quantization": quant.group(1).upper() if quant else "",
        })
        # Mobile rows carry the download size or a cloud usage tier after the digest.
        for field in "".join(self.parts).split("•")[1:]:
            field = " ".join(field.split())
            if SIZE.fullmatch(field):
                entry["size"] = field
            elif match := CONTEXT.fullmatch(field):
                entry["context"] = match.group(1)
            elif match := INPUT.fullmatch(field):
                entry["input"] = match.group(1)
            elif field.lower().endswith(" usage"):
                entry["cloud"] = True

    def results(self):
        self.close()
        if not self.entries:
            raise ValueError("Ollama returned no recognizable model variants." if self.family else
                             "Ollama returned no recognizable library models.")
        return list(self.entries.values())


REGISTRY = "https://registry.ollama.ai/v2/library"
CONFIG_MEDIA = {"application/vnd.docker.container.image.v1+json", "application/vnd.oci.image.config.v1+json"}
MANIFEST_LIMIT = 128 * 1024
CONFIG_LIMIT = 64 * 1024


def _weight_bytes(manifest):
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        return None
    weights = {"application/vnd.ollama.image." + kind for kind in ("model", "projector", "adapter")}
    total = 0
    has_model = False
    for layer in layers:
        if not isinstance(layer, dict):
            return None
        media = layer.get("mediaType")
        if isinstance(media, str) and media in weights:
            size = layer.get("size")
            if type(size) is not int or size <= 0:
                return None
            total += size
            has_model |= media == "application/vnd.ollama.image.model"
    return total if has_model else None


def _config_descriptor(body):
    # Only the image config may be fetched. All layers, including weights, are ignored.
    manifest = json.loads(body)
    value = manifest.get("config", {}) if isinstance(manifest, dict) else {}
    if (not isinstance(value, dict) or not isinstance(value.get("mediaType"), str)
            or value["mediaType"] not in CONFIG_MEDIA
            or not re.fullmatch(r"sha256:[a-f0-9]{64}", str(value.get("digest")))
            or type(value.get("size")) is not int or not 0 < value["size"] <= CONFIG_LIMIT):
        raise ValueError("No supported registry config.")
    return value["digest"], value["size"]


def _tag_fields(body, digest, size):
    if len(body) != size or hashlib.sha256(body).hexdigest() != digest[7:]:
        raise ValueError("Registry config does not match its manifest.")
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError("Invalid registry config.")
    fields = {}
    for source, dest in (("model_type", "parameters"), ("file_type", "quantization"),
                         ("model_family", "architecture"), ("model_format", "format")):
        value = data.get(source)
        if isinstance(value, str) and value.strip() and len(value) <= 96 and value.isprintable():
            fields[dest] = value.upper() if dest == "format" else value.strip()
    return fields


def _registry_redirect(url):
    # The registry signs short-lived blob URLs on its Cloudflare storage account.
    return (url.scheme() == "https" and not url.userInfo() and url.port(-1) in (-1, 443)
            and url.host() in ("registry.ollama.ai", "registry.ollama.com",
                               "dd20bb891979d25aebc8bec07b2b3bbc.r2.cloudflarestorage.com"))


class ModelCatalog(QObject):
    """One cancellable catalog lookup at a time. Superseded lookups emit nothing."""
    families_ready = Signal(list)
    variants_ready = Signal(str, list)
    tag_ready = Signal(str, dict)
    failed = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.manager = QNetworkAccessManager(self)
        self.reply = None
        self.tag_reply = None

    def cancel_tag(self):
        reply, self.tag_reply = self.tag_reply, None
        if reply is not None:
            reply.abort()

    def load_tag(self, name):
        self.cancel_tag()
        family, separator, tag = name.partition(":")
        if separator and NAME.fullmatch(family) and NAME.fullmatch(tag):
            self._request_tag(name, QUrl(f"{REGISTRY}/{family}/manifests/{tag}"))

    def _request_tag(self, name, url, digest="", size=MANIFEST_LIMIT, redirects=0):
        request = QNetworkRequest(url)
        request.setRawHeader(b"Accept", b"application/json, application/vnd.docker.distribution.manifest.v2+json")
        request.setAttribute(QNetworkRequest.RedirectPolicyAttribute, QNetworkRequest.ManualRedirectPolicy)
        reply = self.manager.get(request)
        self.tag_reply = reply
        reply.setReadBufferSize(size + 1)
        timer = QTimer(reply)
        timer.setSingleShot(True)
        timer.timeout.connect(reply.abort)
        timer.start(9000)
        body = bytearray()

        def read():
            if self.tag_reply is reply:
                body.extend(bytes(reply.readAll()))
                if len(body) > size:
                    self.cancel_tag()

        def finish():
            timer.stop()
            reply.deleteLater()
            if self.tag_reply is not reply:
                return
            read()
            if self.tag_reply is not reply:
                return
            self.tag_reply = None
            if reply.error() != QNetworkReply.NoError:
                return
            redirect = reply.attribute(QNetworkRequest.RedirectionTargetAttribute)
            if redirect:
                target = url.resolved(redirect)
                if redirects < 3 and _registry_redirect(target):
                    self._request_tag(name, target, digest, size, redirects + 1)
                return
            if reply.attribute(QNetworkRequest.HttpStatusCodeAttribute) != 200:
                return
            try:
                if digest:
                    self.tag_ready.emit(name, _tag_fields(body, digest, size))
                else:
                    manifest = json.loads(body)
                    if isinstance(manifest, dict):
                        weights = _weight_bytes(manifest)
                        if weights:
                            self.tag_ready.emit(name, {"weight_bytes": weights, "manifest_digest": hashlib.sha256(body).hexdigest()})
                    key, length = _config_descriptor(body)
                    family = name.partition(":")[0]
                    self._request_tag(name, QUrl(f"{REGISTRY}/{family}/blobs/{key}"), key, length)
            except (ValueError, RecursionError):
                pass  # The tag list remains usable if optional registry metadata is absent.

        reply.readyRead.connect(read)
        reply.finished.connect(finish)

    def load_families(self):
        self._load("")

    def load_variants(self, family):
        if not isinstance(family, str) or not NAME.fullmatch(family):
            self.cancel()
            self.failed.emit(family if isinstance(family, str) else "", "Invalid Ollama model name.")
            return
        self._load(family)

    def cancel(self):
        self.cancel_tag()
        reply, self.reply = self.reply, None
        if reply is not None:
            reply.abort()

    def _load(self, family):
        self.cancel()
        url = LIBRARY + (f"/{family}/tags" if family else "")
        request = QNetworkRequest(QUrl(url))
        request.setRawHeader(b"Accept", b"text/html")
        request.setRawHeader(b"User-Agent", b"DREN-Model-Insights")
        request.setAttribute(QNetworkRequest.RedirectPolicyAttribute, QNetworkRequest.SameOriginRedirectPolicy)
        reply = self.manager.get(request)
        self.reply = reply
        reply.setReadBufferSize(128 * 1024)
        page = _CatalogPage(family)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        received = 0
        error = ""
        timer = QTimer(reply)
        timer.setSingleShot(True)

        def abort(message):
            nonlocal error
            error = message
            reply.abort()

        def read_available():
            nonlocal received
            if self.reply is not reply or error:
                return
            data = bytes(reply.readAll())
            received += len(data)
            if received > MAX_PAGE_BYTES:
                abort("The Ollama catalog page exceeded the download limit.")
                return
            try:
                page.feed(decoder.decode(data))
            except (ValueError, AssertionError):
                abort("Ollama returned an unreadable library page.")

        def finish():
            nonlocal error
            timer.stop()
            reply.deleteLater()
            if self.reply is not reply:
                return
            if reply.error() != QNetworkReply.NoError and not error:
                error = reply.errorString()
            read_available()
            self.reply = None
            if not error:
                try:
                    page.feed(decoder.decode(b"", final=True))
                    entries = page.results()
                except (ValueError, AssertionError) as exc:
                    error = str(exc)
            if error:
                self.failed.emit(family, error)
            elif family:
                self.variants_ready.emit(family, entries)
            else:
                self.families_ready.emit(entries)

        reply.readyRead.connect(read_available)
        reply.finished.connect(finish)
        timer.timeout.connect(lambda: abort("The Ollama library request timed out."))
        timer.start(30000)
