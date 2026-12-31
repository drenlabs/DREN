# SPDX-License-Identifier: GPL-3.0-only
"""Browse public Hugging Face repositories and install a pinned local checkpoint."""
from __future__ import annotations

import hashlib
import http.client
import json
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from hub_diffusion import diffusion_candidate, ensure_access, selected_files, verified_pipeline_folder
from diffusion_worker import pipeline_index
from local_models import HEADER_LIMIT, checkpoint_inventory, local_catalog, read_json
from model_data import human_bytes

HUB = "https://huggingface.co"
FILES = {"README.md", "LICENSE", "LICENSE.md", "LICENSE.txt", "config.json", "generation_config.json", "model.safetensors", "model.safetensors.index.json",
         "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
         "tokenizer.model", "spiece.model", "vocab.json", "vocab.txt", "merges.txt", "chat_template.jinja"}
MARKER = ".dren-model.json"


def hub_directory():
    return Path.home() / "Models" / "DREN-Hub"


def checkpoint_directory(repo):
    if not isinstance(repo, str) or not re.fullmatch(r"[\w-]+(?:[.][\w-]+)*(?:/[\w-]+(?:[.][\w-]+)*)?", repo, re.ASCII) or "--" in repo or len(repo) > 190:
        raise ValueError("Invalid Hugging Face repository name.")
    # Prefix also keeps Windows device names out of the filesystem namespace.
    return hub_directory() / ("hf-" + repo.replace("/", "--"))


def installed_checkpoints():
    root = hub_directory()
    models = []
    if not root.is_dir():
        return models
    for marker in sorted(root.glob("hf-*/" + MARKER)):
        try:
            if marker.is_symlink() or marker.parent.is_symlink() or marker.stat().st_size > 1024:
                continue
            record = json.loads(marker.read_bytes())
            if record.get("kind") == "diffusion":
                continue
            repo = record["repo"]
            if checkpoint_directory(repo) == marker.parent:
                for model in local_catalog(marker.parent):
                    models.append({**model, "name": repo + " · local", "hub_repo": repo})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return models


def installed_pipelines():
    pipelines = {}
    for marker in sorted(hub_directory().glob("hf-*/" + MARKER)):
        try:
            if marker.is_symlink() or marker.parent.is_symlink() or marker.stat().st_size > 1024:
                continue
            record = json.loads(marker.read_bytes())
            if record.get("kind") != "diffusion" or checkpoint_directory(record["repo"]) != marker.parent:
                continue
            if (marker.parent/"model_index.json").is_file():
                pipelines[record["repo"]] = marker.parent
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return pipelines


class _Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        host = urlsplit(newurl)
        if (host.scheme != "https" or host.username or host.password or
                not any(host.hostname == h or (host.hostname or "").endswith("." + h)
                        for h in ("huggingface.co", "hf.co", "xethub.hf.co", "cloudfront.net"))):
            raise ValueError("Unexpected model download redirect.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url, *, headers=None, timeout=15):
    request = Request(url, headers={"User-Agent": "DREN-model-browser/2.18", **(headers or {})})
    return build_opener(_Redirect()).open(request, timeout=timeout)


def _metadata(url, limit=8 * 1024**2):
    with _open(url) as response:
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Model metadata is too large.")
        link = response.headers.get("Link", "")
    return json.loads(data), link


def _manifest(data, *, index_root, stop):
    files = {item["rfilename"]: item for item in data["siblings"]
             if item.get("rfilename") in FILES or re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", item.get("rfilename", ""))}
    if data.get("gated") or data.get("private") or data.get("disabled"):
        raise ValueError("Installation requires unrestricted public download access.")
    if data.get("pipeline_tag") != "text-generation":
        raise ValueError("DREN installs Hugging Face text-generation checkpoints.")
    if "config.json" not in files or not ("model.safetensors" in files or "model.safetensors.index.json" in files):
        raise ValueError("This repository has no supported root safetensors checkpoint.")
    if not any(name.endswith(".safetensors") for name in files):
        raise ValueError("This repository lists a safetensors index but has no supported weight shards.")
    if not files.keys() & {"tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json", "vocab.txt"}:
        raise ValueError("This repository does not include a supported tokenizer.")
    if "model.safetensors" in files:
        files = {k:v for k,v in files.items() if not k.startswith("model-") and k != "model.safetensors.index.json"}
    if any(type(f.get("size")) is not int or f["size"] < 0 for f in files.values()):
        raise ValueError("The Hub did not provide complete file sizes.")
    for name, limit in (("config.json", 1024**2), ("tokenizer_config.json", 1024**2),
                        ("generation_config.json", 1024**2), ("chat_template.jinja", 1024**2),
                        ("README.md", 4 * 1024**2)):
        if name in files and files[name]["size"] > limit:
            if name == "README.md":
                del files[name]
            else:
                raise ValueError(f"{name} exceeds the supported metadata size.")
    index_name = "model.safetensors.index.json"
    if index_name in files:
        # Publishers can leave old shards alongside a newer checkpoint. Select
        # files from the pinned index before estimating space or pulling weights.
        entry = files[index_name]
        if not 0 < entry["size"] <= HEADER_LIMIT:
            raise ValueError("Unsupported safetensors index size.")
        repo, revision = data.get("id"), data.get("sha")
        checksum, expected = _file_hash(entry)
        target = index_root / index_name
        _download_file(f"{HUB}/{quote(repo)}/resolve/{revision}/{index_name}", target,
                       entry["size"], checksum, expected, stop, lambda _: None)
        mapping = read_json(target, HEADER_LIMIT).get("weight_map")
        if (not isinstance(mapping, dict) or not mapping or
                any(not tensor or not isinstance(shard, str) or not shard.endswith(".safetensors")
                    or shard not in files for tensor, shard in mapping.items())):
            raise ValueError("The safetensors index is invalid or references missing shards.")
        required = set(mapping.values())
        files = {k: v for k, v in files.items() if not k.endswith(".safetensors") or k in required}
    return dict(sorted(files.items(), key=lambda item: item[0] != "config.json"))


def _diffusion_manifest(repo, data, stop):
    ensure_access(data)
    checkpoint_directory(repo)
    revision = data.get("sha")
    if not re.fullmatch(r"[a-f0-9]{40}", revision or "") or data.get("id", "").casefold() != repo.casefold():
        raise ValueError("The repository or revision could not be verified.")
    entry = next((f for f in data["siblings"] if f.get("rfilename") == "model_index.json"), {})
    size = entry.get("size")
    if type(size) is not int or not 0 < size <= 1024**2:
        raise ValueError("A supported Diffusers model_index.json is required.")
    with tempfile.TemporaryDirectory(prefix="dren-pipeline-index-") as tmp:
        root = Path(tmp)
        checksum, expected = _file_hash(entry)
        _download_file(f"{HUB}/{quote(repo)}/resolve/{revision}/model_index.json", root/"model_index.json",
                       size, checksum, expected, stop, lambda _: None)
        index = pipeline_index(root)
    return selected_files(data, index)


def _variant(repo, data):
    revision = data.get("sha")
    if (not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision)
            or not isinstance(data.get("id"), str) or data["id"].casefold() != repo.casefold()):
        return {"name": repo, "revision": "", "unavailable": "The repository or revision could not be verified."}
    config = data.get("config") or {}
    card = data.get("cardData") or {}
    count = (data.get("safetensors") or {}).get("total")
    row = dict(name=repo, revision=data["sha"], task=data.get("pipeline_tag") or "",
               architecture=", ".join(config.get("architectures") or []) or config.get("model_type") or "",
               parameters=f"{count:,}" if isinstance(count, int) else "", license=str(card.get("license") or ""),
               downloads=data.get("downloads",0), updated=data.get("lastModified","")[:10],
               context=str(config.get("max_position_embeddings") or ""), format="safetensors", size="")
    try:
        if diffusion_candidate(data):
            # The Hub's parameter summary can describe one root checkpoint instead
            # of the selected VAE, text encoder, UNet, and safety checker together.
            row.update(kind="diffusion", format="Diffusers (safetensors)", architecture="StableDiffusionPipeline",
                       parameters="")
            files = _diffusion_manifest(repo, data, threading.Event())
        else:
            with tempfile.TemporaryDirectory(prefix="dren-shard-index-") as tmp:
                files = _manifest(data, index_root=Path(tmp), stop=threading.Event())
        row["size"] = human_bytes(sum(f["size"] for f in files.values()))
        row["weight_bytes"] = sum(f["size"] for path, f in files.items() if path.endswith(".safetensors"))
    except ValueError as exc:
        row["unavailable"] = str(exc)
        row["format"] = "safetensors" if data.get("safetensors") else ""
        if row.get("kind") == "diffusion":
            row["architecture"] = ""
    return row


def _card_summary(repo, revision):
    url = f"{HUB}/{quote(repo)}/resolve/{revision}/README.md"
    with _open(url) as response:
        excerpt = response.read(48 * 1024).decode("utf-8", "replace")
    if excerpt.startswith("---"):
        parts = re.split(r"(?m)^---\s*$", excerpt, maxsplit=2)
        excerpt = parts[2] if len(parts) == 3 else ""
    # Work from prose paragraphs. Cards often contain TOCs, fenced examples
    # with blank lines, badge images and inline links ahead of the summary.
    excerpt = re.sub(r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[^\n]*$|\Z)", "", excerpt)
    for paragraph in re.split(r"\n\s*\n", excerpt):
        paragraph = paragraph.strip()
        if not paragraph or paragraph[0] in "#-!|<>`" or re.match(r"(?:\d+[.)]|[*+])\s", paragraph):
            continue
        paragraph = re.sub(r"\[([^\]\n]+)\]\([^()\s]+\)", r"\1", paragraph)
        if "http" in paragraph or "<" in paragraph or "](#" in paragraph:
            continue
        paragraph = " ".join(paragraph.replace("**", "").replace("`", "").split())
        if len(paragraph) >= 48:
            summary = re.split(r"(?<=[.!?])\s+", paragraph, maxsplit=1)[0]
            return summary[:300].rsplit(" ", 1)[0] + "…" if len(summary) > 300 else summary
    return ""


class _Task(QRunnable):
    def __init__(self, work, signal, key):
        super().__init__()
        self.work, self.signal, self.key = work, signal, key

    def run(self):
        try:
            result, error = self.work(), ""
        except Exception as exc:
            # Avoid including signed redirect URLs in errors.
            result, error = None, (f"Hub returned HTTP {exc.code}." if hasattr(exc, "code") else str(exc)[:300])
        try:
            self.signal.emit(self.key, result, error)
        except RuntimeError:
            pass  # Window was destroyed before this network request finished.


class HubCatalog(QObject):
    families_ready = Signal(list)
    variants_ready = Signal(str, list)
    failed = Signal(str, str)
    _done = Signal(object, object, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._done.connect(self._finish)
        self._list_key = self._detail_key = None
        self._rows, self._next = [], ""
        self._loading = False

    @property
    def has_more(self):
        return bool(self._next)

    def cancel(self):
        self._list_key = self._detail_key = None
        self._loading = False

    def load_families(self, query="", task=""):
        self.cancel()
        self._rows = []
        parameters = {"search": query.strip()[:200], "sort": "downloads", "limit": 50}
        if task == "text-generation":
            parameters.update(pipeline_tag=task, filter="safetensors")
        elif task == "text-to-image":
            parameters.update(pipeline_tag=task, filter="diffusers:StableDiffusionPipeline")
        self._next = HUB + "/api/models?" + urlencode(parameters)
        self.load_more()

    def load_more(self):
        if self._loading or not self._next:
            return
        self._loading = True
        self._list_key = key = object()
        url = self._next
        def page():
            data, link = _metadata(url)
            if not isinstance(data, list):
                raise ValueError("Invalid Hugging Face catalog response.")
            rows = []
            for item in data:
                repo = item["id"]
                try:
                    checkpoint_directory(repo)
                except ValueError:
                    continue
                rows.append({"name": repo, "description": item.get("pipeline_tag", "").replace("-", " ") if item.get("pipeline_tag") else ""})
            next_url = next((u for u in re.findall(r'<([^>]+)>;\s*rel="next"', link)
                             if u.startswith(HUB + "/api/models?")), "")
            return rows, next_url
        QThreadPool.globalInstance().start(_Task(page, self._done, key))

    def load_variants(self, family):
        checkpoint_directory(family)
        self._family = family
        self._detail_key = key = object()
        def detail():
            data, _ = _metadata(f"{HUB}/api/models/{quote(family)}?blobs=true")
            row = _variant(family, data)
            revision = row["revision"]
            if not row.get("unavailable") and row.get("kind") != "diffusion" and re.fullmatch(r"[a-f0-9]{40}", revision):
                # Hub metadata often omits context length; use the publisher's pinned config.
                try:
                    cfg, _ = _metadata(f"{HUB}/{quote(family)}/resolve/{revision}/config.json", 1024**2)
                    settings = cfg.get("text_config") or cfg
                    length = settings.get("max_position_embeddings") or settings.get("n_positions")
                    if type(length) is int and length > 0:
                        row["context"] = f"{length:,} tokens"
                    dtype = settings.get("dtype") or settings.get("torch_dtype")
                    if isinstance(dtype, str):
                        row["format"] += f" ({dtype})"
                except (OSError, ValueError, AttributeError):
                    pass
            if any(f.get("rfilename") == "README.md" for f in data.get("siblings", ())) and re.fullmatch(r"[a-f0-9]{40}", revision):
                try:
                    row["description"] = _card_summary(family, revision)
                except (OSError, ValueError):
                    pass
            return [row]
        QThreadPool.globalInstance().start(_Task(detail, self._done, key))

    def _finish(self, key, result, error):
        if key is self._list_key:
            self._loading = False
            if error:
                self.failed.emit("", error)
            else:
                rows, self._next = result
                known = {r["name"] for r in self._rows}
                self._rows.extend(row for row in rows if row["name"] not in known)
                self.families_ready.emit(list(self._rows))
        elif key is self._detail_key:
            if error:
                self.failed.emit(self._family, error)
            else:
                self.variants_ready.emit(self._family, result)


def _file_hash(entry):
    size = entry["size"]
    if lfs := entry.get("lfs"):
        checksum, expected = hashlib.sha256(), lfs.get("sha256")
    else:
        checksum, expected = hashlib.sha1(f"blob {size}\0".encode()), entry.get("blobId")
    if not expected:
        raise ValueError("Missing checksum for " + entry["rfilename"])
    return checksum, expected


def _download_file(url, target, size, checksum, expected, stop, progress):
    # Pin the revision and verify every byte even when continuing a dropped transfer.
    offset, retries = 0, 0
    initial_hash = checksum.copy()
    block = 8 * 1024**2
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as out:
        while offset < size:
            if stop.is_set():
                raise ValueError("Cancelled")
            end = min(size, offset + block) - 1
            ranged = size > block or offset > 0
            headers = {"Range": f"bytes={offset}-{end}"} if ranged else {}
            request_url = url + (f"?download=true&part={offset}" if ranged else "")
            try:
                with _open(request_url, headers=headers, timeout=15) as response:
                    status = getattr(response, "status", 200)
                    if status == 206:
                        expected_range = f"bytes {offset}-{end}/{size}"
                        if response.headers.get("Content-Range") != expected_range:
                            raise ValueError("Unexpected byte range for " + target.name)
                    elif status == 200:
                        # Servers may ignore Range and return the entire representation.
                        # Restart both the staged file and its Git/LFS hash together.
                        if offset:
                            out.seek(0)
                            out.truncate()
                            checksum = initial_hash.copy()
                            offset = 0
                        end = size - 1
                    else:
                        raise ValueError(f"Unexpected HTTP {status} for {target.name}.")
                    while True:
                        if stop.is_set():
                            raise ValueError("Cancelled")
                        # read1 returns available socket data, so a slow transfer
                        # does not have to fill an entire 256 KiB block to cancel.
                        chunk = response.read1(256 * 1024)
                        if not chunk:
                            break
                        if offset + len(chunk) > end + 1:
                            raise ValueError("Unexpected download size for " + target.name)
                        try:
                            out.write(chunk)
                        except OSError as exc:
                            raise ValueError(f"Could not save {target.name}: {exc.strerror or exc}") from exc
                        checksum.update(chunk)
                        offset += len(chunk)
                        progress(offset)
                if offset != end + 1:
                    raise ConnectionError("Download ended early")
                retries = 0
            except (OSError, URLError, http.client.HTTPException) as exc:
                if isinstance(exc, HTTPError):
                    exc.close()
                    if exc.code not in (408, 429, 500, 502, 503, 504):
                        raise
                if retries >= 2:
                    raise
                retries += 1
                if stop.wait(retries):
                    raise ValueError("Cancelled") from exc
        if stop.is_set():
            raise ValueError("Cancelled")
        if checksum.hexdigest() != expected:
            raise ValueError("File verification failed for " + target.name)


def _install(repo, revision, stop, progress):
    if stop.is_set():
        raise ValueError("Cancelled")
    dest = checkpoint_directory(repo)
    if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
        raise ValueError("Select a published model revision.")
    data, _ = _metadata(f"{HUB}/api/models/{quote(repo)}/revision/{revision}?blobs=true")
    if data.get("sha") != revision or data.get("id", "").casefold() != repo.casefold():
        raise ValueError("The requested repository or revision could not be verified.")
    diffusion = diffusion_candidate(data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise ValueError("The checkpoint directory already exists.")
    done, last_update = 0, 0
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".downloading-") as staging:
        stage = Path(staging) / "checkpoint"
        stage.mkdir()
        files = _diffusion_manifest(repo, data, stop) if diffusion else _manifest(data, index_root=stage, stop=stop)
        if not diffusion:
            # _manifest already verified and staged the index, if present.
            done = files.pop("model.safetensors.index.json", {}).get("size", 0)
        total = done + sum(f["size"] for f in files.values())
        if shutil.disk_usage(dest.parent).free < total - done + 16 * 1024**2:
            raise ValueError("There is not enough free disk space for this checkpoint.")
        configs_checked = False
        for name, entry in files.items():
            if stop.is_set():
                raise ValueError("Cancelled")
            size = entry["size"]
            if diffusion and name.endswith(".safetensors") and not configs_checked:
                verified_pipeline_folder(stage)
                configs_checked = True
            checksum, expected = _file_hash(entry)
            url = f"{HUB}/{quote(repo)}/resolve/{revision}/{name}"
            def updated(received):
                nonlocal last_update
                if time.monotonic() - last_update > .12 or received == size:
                    progress(name, done + received, total)
                    last_update = time.monotonic()
            _download_file(url, stage / name, size, checksum, expected, stop, updated)
            done += size
            if not diffusion and name == "config.json":
                try:
                    read_json(stage / name)
                except ValueError as exc:
                    raise ValueError(f"Invalid config.json. {exc}") from exc
        marker = {"repo": repo, "revision": revision}
        if diffusion:
            marker["kind"] = "diffusion"
        else:
            try:
                if not local_catalog(stage) or not checkpoint_inventory(stage)[0]:
                    raise ValueError("No model weights found.")
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"Invalid safetensors checkpoint. {exc}") from exc
        (stage / MARKER).write_text(json.dumps(marker), encoding="utf-8")
        if stop.is_set():
            raise ValueError("Cancelled")
        stage.rename(dest)


class HubInstaller(QObject):
    progress = Signal(str, object, object)
    finished = Signal(str, str)
    _done = Signal(object, object, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stop = None
        self._done.connect(self._finish)

    @property
    def busy(self):
        return self._stop is not None

    def start(self, revision, model):
        if self.busy:
            return False
        stop = self._stop = threading.Event()
        def run():
            _install(model, revision, stop, self.progress.emit)
        QThreadPool.globalInstance().start(_Task(run, self._done, model))
        return True

    def _finish(self, model, result, error):
        self._stop = None
        self.finished.emit(model, error)

    def cancel(self):
        if self._stop:
            self._stop.set()

    close = cancel
