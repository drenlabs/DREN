# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""One bounded CPU weight operation, controlled over the training stdin protocol."""
import json
import os
import signal
import sys
import threading

OUT = sys.stdout
STOP = threading.Event()


def emit(kind, **data):
    OUT.write(json.dumps({"type": kind, **data}, ensure_ascii=False, allow_nan=False)+"\n")
    OUT.flush()


def stop(*_):
    STOP.set()


def controls():
    while True:
        line = sys.stdin.readline(4097)
        if not line:
            stop()
            return
        if len(line) > 4096:
            continue
        try:
            value = json.loads(line)
            if isinstance(value, dict) and value.get("command") == "cancel":
                stop()
        except (ValueError, UnicodeError):
            continue


def main():
    sys.stdout = sys.stderr
    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        from weight_programming import apply_edit, inspect_adapter, parse_json, preview_edit
        raw = sys.stdin.readline(1024**2+1)
        if len(raw.encode("utf-8")) > 1024**2:
            raise ValueError("Weight worker requests are limited to 1 MiB")
        request = parse_json(raw)
        if not isinstance(request, dict):
            raise ValueError("Weight request must be an object")
        threading.Thread(target=controls, daemon=True).start()
        if STOP.is_set():
            raise InterruptedError("Weight operation cancelled")
        task = request.get("task")
        progress = lambda **data: emit("progress", **data)
        if task == "inspect":
            result = {"status": "inventory", **inspect_adapter(request["source_dir"])}
        elif task == "preview":
            result = preview_edit(request["source_dir"], request["output_root"], request["recipe"], STOP.is_set, progress)
        elif task == "apply":
            result = apply_edit(request["source_dir"], request["output_root"], request["recipe"], request.get("preview"), STOP.is_set, progress)
        else:
            raise ValueError("Choose inspect, preview or apply")
        emit("result", result=result)
    except InterruptedError as error:
        emit("result", result={"status": "cancelled", "message": str(error)})
    except Exception as error:
        emit("error", message=f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
