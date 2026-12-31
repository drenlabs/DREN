# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Local QLoRA supervised training with measured progress and adapter-only output."""
import json
import os
import signal
import sys
import threading

OUT = sys.stdout
STOP = False
PAUSE = False


def emit(kind, **data):
    OUT.write(json.dumps({"type": kind, **data}, ensure_ascii=False, allow_nan=False)+"\n")
    OUT.flush()


def stop(*_):
    global STOP, PAUSE
    STOP = True
    PAUSE = False


def pause(*_):
    global PAUSE
    if not STOP:
        PAUSE = True


def run(request):
    if STOP or PAUSE:
        return {"status": "cancelled", "message": "Stopped before training started; no checkpoint was created."}
    from gpu_runtime import training_gpu_context
    # Reserve physical UUIDs and mask CUDA before importing any ML package.
    # A single worker owns all selected GPUs, so existing stdin cancellation,
    # pause and forced process termination also cover model-parallel training.
    with training_gpu_context(request.get("plan", {})) as topology:
        from training_engine import run_training
        return run_training({**request, "_gpu_topology": topology}, emit, lambda: STOP, lambda: PAUSE and not STOP)


def read_controls(stream):
    """Cooperative controls work on Windows without Unix-only process signals."""
    while True:
        line = stream.readline(4097)
        if not line:
            stop()  # The parent closed its pipe; do not leave orphan training.
            return
        if len(line) > 4096:
            continue
        try:
            request = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(request, dict):
            continue
        if request.get("command") == "cancel":
            stop()
        elif request.get("command") == "pause":
            pause()


def main():
    global OUT
    OUT = sys.stdout
    sys.stdout = sys.stderr
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, pause)
    os.environ.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                       "UNSLOTH_DISABLE_STATISTICS": "1", "TOKENIZERS_PARALLELISM": "false", "WANDB_DISABLED": "true"})
    try:
        request = json.loads(sys.stdin.readline(1024**2))
        threading.Thread(target=read_controls, args=(sys.stdin,), daemon=True).start()
        result = run(request)
        emit("result", result=result)
    except InterruptedError as error:
        from training_engine import update_run
        update_run(status="cancelled", message=str(error))
        emit("result", result={"status": "cancelled", "message": str(error)})
    except Exception as error:
        import traceback
        traceback.print_exc(file=sys.stderr)
        from training_engine import record_failure
        record_failure(error)
        emit("error", message=f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
