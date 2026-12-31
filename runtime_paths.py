# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Platform paths and explicit optional runtimes; importing never creates files.

Environment overrides take precedence over runtime.json. The GUI and external
model worker may use different Python installations, especially in frozen builds.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import warnings


APP_DIRECTORY = "dren-public"
_DLL_LOCK = threading.RLock()
_DLL_CONTEXT = {"users": 0, "restore": None}


def _platform_directories():
    home = Path.home()
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData/Local") / "DREN/ModelInsightsPublic"
        roaming = Path(os.environ.get("APPDATA") or home / "AppData/Roaming") / "DREN/ModelInsightsPublic"
        return roaming, local, local / "Cache"
    if sys.platform == "darwin":
        support = home / "Library/Application Support/DREN/ModelInsightsPublic"
        return support, support, home / "Library/Caches/DREN/ModelInsightsPublic"
    # Separate public installs from development profiles and saved queues.
    return (Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / APP_DIRECTORY,
            home / ".local/share/dren-public-state",
            Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache") / APP_DIRECTORY)


def config_path():
    override = os.environ.get("DREN_CONFIG_FILE")
    return Path(os.path.expandvars(override)).expanduser() if override else _platform_directories()[0] / "runtime.json"


def runtime_config():
    path = config_path()
    try:
        if not path.is_file():
            return {}
        if path.stat().st_size > 64 * 1024:
            raise ValueError("runtime configuration exceeds 64 KiB")
        result = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(result, dict):
            raise ValueError("runtime configuration must contain a JSON object")
        return result
    except (OSError, ValueError) as error:
        warnings.warn(f"DREN runtime configuration could not be read: {error}", RuntimeWarning, stacklevel=2)
        return {}


def configured_path(environment, key):
    """Resolve an explicitly configured path, never a shell command."""
    value = os.environ.get(environment)
    from_config = not value
    if from_config:
        value = runtime_config().get(key)
    if not isinstance(value, str) or not value.strip():
        return None
    value = os.path.expandvars(value.strip())
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (config_path().parent if from_config else Path.cwd()) / path
    # Resolving the final symlink would turn a venv Python into its system
    # interpreter and silently discard the configured runtime packages.
    return Path(os.path.abspath(path))


def state_dir():
    return configured_path("DREN_STATE_DIR", "stateDir") or _platform_directories()[1]


def cache_dir():
    return configured_path("DREN_CACHE_DIR", "cacheDir") or _platform_directories()[2]


def mac_cuda_notice(action):
    return f"{action} requires NVIDIA CUDA and is unavailable on macOS." if sys.platform == "darwin" else ""


def checkpoint_path():
    configured = configured_path("DREN_CHECKPOINT", "checkpoint")
    if configured:
        return configured
    return state_dir() / "models/checkpoint"


def worker_python():
    configured = configured_path("DREN_WORKER_PYTHON", "workerPython")
    if configured:
        return configured
    managed = state_dir() / ("runtime/Scripts/python.exe" if sys.platform == "win32" else "runtime/bin/python")
    if managed.is_file() or getattr(sys, "frozen", False):
        # A frozen DREN executable cannot interpret Python worker source files.
        return managed
    return Path(sys.executable)


def worker_script(name):
    path = Path(name)
    if path.is_absolute():
        return path
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return root / path


def memory_command():
    """Memory integration is opt-in both in configuration and the tool UI."""
    backend = configured_path("DREN_MEMORY_BACKEND", "memoryBackend")
    if backend is None:
        raise ValueError("Shared context is not configured. Set DREN_MEMORY_BACKEND or memoryBackend in runtime.json.")
    python = configured_path("DREN_MEMORY_PYTHON", "memoryPython") or worker_python()
    if not backend.is_file() or not python.is_file():
        raise ValueError("The configured shared context backend or Python interpreter is missing.")
    return [str(python), "-B", str(backend)]


def user_instance_id():
    if hasattr(os, "getuid"):
        return str(os.getuid())
    # Stable per profile, no username or home path exposed in the socket name.
    identity = os.path.normcase(str(Path.home().resolve()))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


def set_taskbar_identity(application_id):
    """Identify source and frozen Windows launches as DREN, not python.exe."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        shell = ctypes.WinDLL("shell32", use_last_error=True)
        shell.SetCurrentProcessExplicitAppUserModelID.argtypes = [ctypes.c_wchar_p]
        shell.SetCurrentProcessExplicitAppUserModelID.restype = ctypes.c_long
        return shell.SetCurrentProcessExplicitAppUserModelID(application_id) == 0
    except (OSError, AttributeError):
        return False


def nvidia_smi():
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if sys.platform == "win32":
        candidates = [Path(os.environ.get("WINDIR", "C:/Windows")) / "System32/nvidia-smi.exe",
                      Path(os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles", "C:/Program Files"))
                      / "NVIDIA Corporation/NVSMI/nvidia-smi.exe"]
    else:
        candidates = [Path("/usr/bin/nvidia-smi")]
    return next((str(path) for path in candidates if path.is_file()), None)


def worker_environment(environment=None):
    env = dict(os.environ if environment is None else environment)
    if sys.platform == "darwin":
        # Worker imports must not create __pycache__ in the installed bundle.
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    if sys.platform.startswith("linux"):
        preloads = [p for p in re.split(r"[\s:]+", env.get("LD_PRELOAD", ""))
                    if p and p != "/usr/NX/lib/libnxegl.so"]
        if preloads:
            env["LD_PRELOAD"] = " ".join(preloads)
        else:
            env.pop("LD_PRELOAD", None)
    if getattr(sys, "frozen", False):
        # PyInstaller's GUI library path must not replace the worker's own runtime.
        for key in ("LD_LIBRARY_PATH", "LIBPATH"):
            if key + "_ORIG" in env:
                env[key] = env[key + "_ORIG"]
            else:
                env.pop(key, None)
        for key in ("PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
            env.pop(key, None)
    env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
                "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                "UNSLOTH_DISABLE_STATISTICS": "1"})
    return env


def _reset_windows_dll_directory():
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetDllDirectoryW.argtypes = [wintypes.DWORD, wintypes.LPWSTR]
    kernel.GetDllDirectoryW.restype = wintypes.DWORD
    kernel.SetDllDirectoryW.argtypes = [wintypes.LPCWSTR]
    kernel.SetDllDirectoryW.restype = wintypes.BOOL
    size = kernel.GetDllDirectoryW(0, None)
    buffer = ctypes.create_unicode_buffer(size + 1)
    kernel.GetDllDirectoryW(len(buffer), buffer)
    previous = buffer.value
    if not kernel.SetDllDirectoryW(None):
        raise OSError(ctypes.get_last_error(), "Could not reset the external worker DLL path")
    return lambda: kernel.SetDllDirectoryW(previous or None)


@contextmanager
def external_process_context():
    """Keep a frozen Windows GUI's DLL directory out of external Python children."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        yield
        return
    # Tool calls can spawn from another thread while the GUI starts a model.
    # The DLL directory is process-global: restore it after the last overlapping
    # launch, without blocking the GUI on a running tool subprocess.
    with _DLL_LOCK:
        if not _DLL_CONTEXT["users"]:
            _DLL_CONTEXT["restore"] = _reset_windows_dll_directory()
        _DLL_CONTEXT["users"] += 1
    try:
        yield
    finally:
        with _DLL_LOCK:
            _DLL_CONTEXT["users"] -= 1
            if not _DLL_CONTEXT["users"]:
                restore, _DLL_CONTEXT["restore"] = _DLL_CONTEXT["restore"], None
                restore()


def start_external_process(process, python, arguments):
    with external_process_context():
        process.start(str(python), arguments)
        # QProcess may launch asynchronously. Restore the GUI's DLL path only
        # after Windows has created the child, without waiting for worker work.
        if sys.platform == "win32" and getattr(sys, "frozen", False):
            if not process.waitForStarted(3000):
                raise OSError("External runtime did not start: " + process.errorString())
