# SPDX-License-Identifier: GPL-3.0-only
"""Stable destination fingerprints for resuming private, session-local grants.

A match never grants a permission on its own. The caller must also verify the
session, current capabilities and allowed tools. Missing identity fails closed.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import stat

from backend import loopback_endpoint
from local_models import local_catalog
from provider_settings import (CLI_PROVIDERS, account_fingerprint, auth_method, provider_route,
                               requires_api_key, validated_base_url)
from runtime_paths import state_dir


def _identity(*parts):
    payload = json.dumps(["session-route-v1", *parts], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _private(info):
    return os.name != "posix" or (info.st_uid == os.getuid() and not info.st_mode & 0o077)


def _provider_key():
    """Only needed for key-authenticated APIs. Keep the random salt out of preferences."""
    folder = state_dir() / "session-bindings"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or not _private(info):
        raise OSError("Unsafe session directory")
    path = folder / "provider.key"
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    if path.is_symlink():
        raise OSError("Unsafe session key")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | flags, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "wb") as stream:
            stream.write(os.urandom(32))
    with os.fdopen(os.open(path, os.O_RDONLY | flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not _private(info) or info.st_nlink != 1 or info.st_size != 32:
            raise OSError("Unsafe session key")
        key = stream.read(33)
        if len(key) != 32:
            raise OSError("Incomplete session key")
        return key


def _api_binding(profile, store):
    provider, identifier = profile["provider"], profile["id"]
    if not identifier or not store or provider in CLI_PROVIDERS:
        # A CLI manages its own sign-in. DREN cannot verify its current account.
        return None
    lookup = getattr(store, "profile", None)
    current = lookup(identifier) if callable(lookup) else next(
        (p for p in store.profiles() if p["id"] == identifier), None)
    if not current or current != profile:
        return None
    endpoint = validated_base_url(provider, profile["base_url"])
    route = [identifier, provider, endpoint, profile["model"], *provider_route(profile)]
    if provider == "chatgpt":
        account = store.account
        if account.state != "connected":
            return None
        reference = account_fingerprint(account.email)
        if not reference or reference != profile.get("account_ref"):
            return None
        return _identity("account", route, reference)
    # credential_version() deliberately only identifies an in-process key.
    # Use the actual selected credential, including any environment fallback.
    credential = "" if auth_method(profile) == "none" else store.api_key(identifier)
    if not isinstance(credential, str) or (not credential and requires_api_key(provider)):
        return None
    if not credential:
        return _identity("unauthenticated", route)
    if len(credential) > 8192 or not credential.isascii() or not credential.isprintable() or " " in credential:
        return None
    stamp = hmac.digest(_provider_key(), credential.encode("ascii"), "sha256")
    return _identity("api", route, stamp.hex())


def _checkpoint_binding(tag):
    path = Path(tag["path"]).expanduser()
    if not path.is_absolute():
        return None
    # Rebuild DREN's bounded index/config and shard metadata fingerprint. No
    # inference, weight tensor reads or model download on the UI thread.
    records = local_catalog(path)
    if not records or (tag.get("digest") and tag["digest"] != records[0]["digest"]):
        return None
    model = records[0]
    extra = []
    for name in ("tokenizer.json", "tokenizer.model", "special_tokens_map.json",
                 "generation_config.json", "vocab.json", "merges.txt", "added_tokens.json"):
        try:
            info = (path / name).stat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode):
            return None
        extra.append((name, info.st_size, info.st_mtime_ns))
    if tag.get("adapter_path"):
        adapter = Path(tag["adapter_path"]).expanduser()
        if not adapter.is_absolute():
            return None
        extra.append((str(adapter.resolve()), tag.get("adapter_scale")))
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            info = (adapter / name).stat()
            if not stat.S_ISREG(info.st_mode):
                return None
            extra.append((name, info.st_size, info.st_mtime_ns))
    return _identity("local", model["path"], model["digest"], extra)


def route_binding(tag, endpoint="", store=None) -> str | None:
    """Opaque match key for a live DREN tag, or None when access must stay off."""
    try:
        backend = tag.get("backend")
        if backend == "api":
            return _api_binding(tag["api_profile"], store)
        if backend == "local":
            return _checkpoint_binding(tag)
        if backend not in (None, "ollama") or not endpoint:
            return None
        name, digest = tag.get("name"), tag.get("digest")
        if (not isinstance(name, str) or not name.strip() or name.casefold().endswith((":cloud", "-cloud"))
                or not isinstance(digest, str) or not digest.strip() or tag.get("remote_model")
                or tag.get("remote_host") or not loopback_endpoint(endpoint)):
            return None
        return _identity("ollama", validated_base_url("custom", endpoint), name, digest)
    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError, OSError, OverflowError):
        # A removed checkpoint, unsafe state folder or missing profile should not
        # prevent loading ordinary conversation text or selecting a model.
        return None


def chat_binding(page) -> str | None:
    tag = page.tag
    if tag.get("backend") == "local":
        profile = getattr(page, "profile", {})
        tag = {**tag, "adapter_path": profile.get("adapter_path"), "adapter_scale": profile.get("adapter_scale")}
    return route_binding(tag, page.ollama_client.endpoint, page.provider_store)


def swarm_binding(page) -> str | None:
    model, source = page.selected_model
    if not model or (model, source) != (page.confirmed_model, page._confirmed_source):
        return None
    if source.startswith("api:"):
        profile = page.selected_api_profile
        if not profile or profile.get("model") != model or source != "api:" + profile.get("id", ""):
            return None
        return route_binding({"backend": "api", "api_profile": profile}, store=page._api_store)
    if source:
        return route_binding({"backend": "local", "path": source})
    key = page._installed_identities.get(model)
    # MainWindow.cache_key is (name, digest). A plain model picker list lacks a digest.
    if not isinstance(key, tuple) or len(key) != 2 or key[0] != model:
        return None
    return route_binding({"name": model, "digest": key[1]}, page.endpoint)
