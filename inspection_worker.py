# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""One-shot local tokenizer, dataset and numeric tensor inspection."""
import json
import math
import os
from pathlib import Path
import statistics
import struct
import sys

OUT = sys.stdout
sys.stdout = sys.stderr
from local_models import checkpoint_inventory, read_json
from model_settings import dataset_summary


def tensor_sample(request):
    root = Path(request["path"]).resolve()
    tensors, _ = checkpoint_inventory(root)
    tensor = next((t for t in tensors if t["name"] == request["name"]), None)
    if tensor is None:
        raise ValueError("Tensor was not found in this checkpoint")
    path = root/tensor["source_file"]
    offset, count = int(request.get("offset", 0)), int(request.get("count", 256))
    if offset < 0 or not 1 <= count <= 1024:
        raise ValueError("Use a nonnegative offset and 1–1024 sample values")
    decoded = request.get("decoded", True)
    shape = tensor.get("logical_shape", tensor["shape"]) if decoded else tensor["shape"]
    total = math.prod(shape)
    if offset >= total:
        raise ValueError(f"Offset must be smaller than {total:,} elements")
    count = min(count, total-offset)
    if decoded and tensor.get("quantization"):
        if tensor["stored_bytes"] > 64*1024**2:
            raise ValueError("This tensor exceeds the 64 MiB packed CPU decoder limit; stored-value mode is available")
        try:
            import torch
            import bitsandbytes.functional as F
            from safetensors import safe_open
        except (ImportError, OSError) as error:
            raise ValueError("NF4 decoding needs PyTorch, bitsandbytes and safetensors in the model worker. "
                             "Turn off Decode quantized weights to inspect stored values.") from error
        name = tensor["name"]
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            packed = handle.get_tensor(name)
        state = {}
        related = [row for row in tensors if row["name"].startswith(name+".")]
        if sum(row["stored_bytes"] for row in related) > 64*1024**2:
            raise ValueError("Quantization state exceeds the 64 MiB CPU decoder limit")
        for source in sorted({row["source_file"] for row in related}):
            with safe_open(str(root/source), framework="pt", device="cpu") as handle:
                for row in related:
                    if row["source_file"] == source:
                        state[row["name"][len(name)+1:]] = handle.get_tensor(row["name"])
        quant_state = F.QuantState.from_dict(state, device=torch.device("cpu"))
        unpacked = F.dequantize_4bit(packed, quant_state=quant_state)
        values = unpacked.reshape(-1)[offset:offset+count].float().tolist()
        interpretation = "Decoded NF4 values on CPU, using the stored double-quantization state"
    else:
        formats = {"F64": "d", "F32": "f", "F16": "e", "BF16": "H", "U8": "B", "I8": "b", "I16": "h", "I32": "i", "I64": "q", "BOOL": "?"}
        dtype = tensor["type"]
        if dtype not in formats:
            raise ValueError(f"Numeric preview does not support stored dtype {dtype}")
        code = formats[dtype]
        size = struct.calcsize("<"+code)
        if (offset+count)*size > tensor["stored_bytes"]:
            raise ValueError("Stored payload does not match the declared tensor shape/dtype")
        with path.open("rb") as handle:
            header_length = struct.unpack("<Q", handle.read(8))[0]
            handle.seek(8+header_length+tensor["data_offsets"][0]+offset*size)
            raw = handle.read(count*size)
        if len(raw) != count*size:
            raise ValueError("Tensor sample is truncated")
        values = list(struct.unpack("<"+str(count)+code, raw))
        if dtype == "BF16":
            values = [struct.unpack("<f", struct.pack("<I", value << 16))[0] for value in values]
        interpretation = "Stored numerical values; packed U8 data is encoded storage" if not decoded else "Native stored numerical values"
    finite = [float(x) for x in values if math.isfinite(x)]
    stats = {"min": min(finite), "max": max(finite), "mean": statistics.fmean(finite),
             "std": statistics.pstdev(finite), "rms": math.sqrt(statistics.fmean(x*x for x in finite))} if finite else {}
    histogram = [0]*24
    if finite:
        span = stats["max"]-stats["min"] or 1
        for value in finite:
            histogram[min(23, int((value-stats["min"])/span*24))] += 1
    return {"tensor": tensor, "shape": shape, "offset": offset, "total_elements": total,
            "values": [x if math.isfinite(x) else None for x in values], "sample_statistics": stats,
            "non_finite": len(values)-len(finite), "histogram": histogram, "interpretation": interpretation}


def tokenizer_task(request):
    from transformers import AutoTokenizer
    path = request["path"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    mode = request.get("mode", "encode")
    text = request.get("text", "")
    if not isinstance(text, str) or len(text) > 64000:
        raise ValueError("Tokenizer input must be text up to 64,000 characters")
    if mode == "decode":
        ids = [int(x) for x in text.replace(",", " ").split()]
        if len(ids) > 4096 or any(x < 0 or x >= len(tokenizer) for x in ids):
            raise ValueError("Supply up to 4,096 valid tokenizer IDs")
        rendered = tokenizer.decode(ids, skip_special_tokens=False)
    elif mode == "vocabulary":
        vocab = tokenizer.get_vocab()
        matches = [(piece, token_id) for piece, token_id in vocab.items() if text.casefold() in piece.casefold()]
        matches.sort(key=lambda item: item[1])
        return {"mode": mode, "match_count": len(matches), "tokens": [{"piece": p, "id": i} for p, i in matches[:200]],
                "tokenizer_entries": len(vocab), "special_tokens": tokenizer.special_tokens_map}
    else:
        rendered = text
        if mode == "format":
            messages = request.get("messages") or [{"role": "user", "content": text}]
            rendered = tokenizer.apply_chat_template(messages, chat_template=request.get("chat_template") or None,
                                                     tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, add_special_tokens=bool(request.get("add_special_tokens", False)))
    return {"mode": mode, "rendered": rendered, "token_count": len(ids),
            "tokens": [{"id": token_id, "piece": tokenizer.convert_ids_to_tokens(token_id)} for token_id in ids[:1024]],
            "omitted": max(0, len(ids)-1024), "special_tokens": tokenizer.special_tokens_map,
            "tokenizer_entries": len(tokenizer), "model_vocab_size": read_json(Path(path)/"config.json").get("vocab_size")}


def adapter_statistics(path):
    import torch
    from safetensors import safe_open
    path = Path(path)/"adapter_model.safetensors"
    entries = []
    total = 0
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for name in handle.keys():
            value = handle.get_tensor(name).float()
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite adapter values in {name}")
            count = value.numel()
            total += count
            entries.append({"name": name, "shape": list(value.shape), "elements": count,
                            "l2": value.norm().item(), "rms": value.square().mean().sqrt().item(),
                            "nonzero_fraction": value.count_nonzero().item()/count,
                            "sample": value.reshape(-1)[:8].tolist()})
    return {"tensor_count": len(entries), "elements": total, "tensors": entries}


def main():
    os.environ.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    try:
        request = json.loads(sys.stdin.readline(1024**2))
        task = request["task"]
        if task == "tensor":
            result = tensor_sample(request)
        elif task == "tokenizer":
            result = tokenizer_task(request)
        elif task == "dataset":
            from training_data import dataset_audit
            result = dataset_audit(request["path"], model_path=request.get("model_path"),
                                   template=request.get("chat_template", ""), token_limit=int(request.get("token_limit", 1000)),
                                   sequence_length=int(request.get("sequence_length", 1024)))
        elif task == "runs":
            from training_data import list_runs
            result = {"runs": list_runs(request["path"])}
        elif task == "adapter_stats":
            result = adapter_statistics(request["path"])
        elif task == "build_dataset":
            from workspace_data import build_dataset
            result = build_dataset(request)
        else:
            raise ValueError("Unknown inspection task")
        OUT.write(json.dumps({"type": "result", "result": result}, ensure_ascii=False, allow_nan=False)+"\n")
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        if isinstance(error, ModuleNotFoundError) and error.name in {"torch", "transformers", "safetensors"}:
            message = f"Inspection needs {error.name} in the model worker. Check workerPython in runtime.json."
        OUT.write(json.dumps({"type": "error", "message": message})+"\n")
    OUT.flush()


if __name__ == "__main__":
    main()
