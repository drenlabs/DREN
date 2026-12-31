# SPDX-License-Identifier: GPL-3.0-only
"""Local admission and active-context estimates. Quantities are bytes."""
from dataclasses import dataclass, replace
import os

from swarm_memory import Memory

MIB = 1024**2
# Reserve space for the incoming stream and its decoded copy, including
# queued work and transcript state. An estimate, not a device allocation.
AGENT_BYTES = 32 * MIB
UNKNOWN_CONTEXT = 512 * MIB
MODES = ("auto", "vram", "mixed")
INT_MAX = 2**31 - 1


@dataclass(frozen=True)
class Capacity:
    agents: int
    parallel: int
    pool: int | None
    load: int
    context: int
    kind: str
    estimated: bool

    @property
    def turns(self):
        # One shared budget. Leave room for the lead to combine results and
        # keep the historical 256-turn range for small, multi-turn teams.
        return min(INT_MAX, max(256, 6 * self.agents))


def host_slots(memory: Memory):
    # Missing counters allow a small startup window. Measured zero does not.
    return 4 if memory.ram_available is None else memory.ram_available * 85 // 100 // AGENT_BYTES


def placement_ceiling(memory: Memory, **options):
    """Upper bound for deciding whether a resample is worth waiting for.

    Never use this estimate for dispatch or grant credit from another GPU.
    """
    ceiling = replace(memory, ram_available=memory.ram_total if memory.ram_available is not None
                      and memory.ram_total is not None else memory.ram_available,
                      vram_available=memory.vram_total if memory.vram_available is not None
                      and memory.vram_total is not None else memory.vram_available)
    return calculate(ceiling, **options)


def calculate(memory: Memory, *, mode="auto", remote=False, native=False, requested=4):
    """Count shared weights once, reserve one active context before admitting a
    queue, then charge only simultaneous turns for additional KV caches.
    Active requests can drain when a later sample calls for fewer slots.
    """
    if mode not in MODES or (remote and mode != "auto"):
        raise ValueError("Choose an available swarm memory mode.")
    ram, vram = memory.ram_available, memory.vram_available
    host = None if ram is None else ram * 85 // 100
    host_count = host_slots(memory)
    if remote:
        count = min(INT_MAX, host_count)
        return Capacity(count, min(requested, count), host, 0, 0, "api", host is None)
    cpu = memory.unified or memory.vram_total == 0
    if mode != "auto" and (vram is None or cpu):
        return Capacity(0, 0, None, 0, 0, "unavailable", True)
    if memory.unified and host is None:
        # No separate VRAM pool to query. Keep a small serial startup
        # window as for missing system counters, never for measured zero.
        return Capacity(host_count, min(requested, 1), None, 0, 0, "unified", True)
    mixed = mode == "mixed"
    if mixed and host is None:
        return Capacity(0, 0, None, 0, 0, "unavailable", True)
    kind = ("unified" if memory.unified else "ram" if cpu else "mixed" if mixed else
            "vram" if vram is not None else "unknown")
    if kind == "unknown":
        # Stale or missing GPU telemetry cannot justify increasing concurrency.
        slots = 1 if native or memory.vram_total else 4
        return Capacity(min(INT_MAX, host_count), min(requested, host_count, slots), host, 0, 0, kind, True)
    pool = host if cpu else vram * 85 // 100 + (host if mixed else 0)
    weights = memory.weights or 0
    credit = memory.resident if cpu or mixed else memory.resident_vram
    load = max(0, weights - (credit or 0))
    context = memory.context_bytes or UNKNOWN_CONTEXT
    warm = (memory.warm_context and not load and (mixed or memory.unified or
            (cpu and memory.resident_vram == 0) or
            (not cpu and memory.resident_vram == memory.resident)))
    free = (pool or 0) - load + (context if warm else 0)
    count = min(INT_MAX, host_count, max(0, (free - context) // AGENT_BYTES))
    if warm and host_count:
        count = max(1, count)
    # Auto delegates placement to the runtime. On low VRAM it may offload,
    # but don't budget RAM as extra accelerator space without user opt-in.
    if (mode == "auto" and not native and not cpu and count == 0 and host_count
            and host is not None and pool + host >= load + context + AGENT_BYTES):
        return Capacity(1, 1, pool, load, context, "tight", True)
    available = free - min(requested, count) * AGENT_BYTES
    slots = max(0, available // context)
    if warm and count:
        slots = max(1, slots)
    if not memory.context_bytes:
        slots = min(slots, 4)
    if not cpu and vram is not None and mixed:
        # System RAM can carry offloaded weights. Do not assume it can
        # host a GPU's KV cache or increase GPU throughput.
        slots = min(slots, max(1, (vram * 85 // 100 - min(load, vram)) // context))
    slots = min(requested, count, slots, 1 if native else max(1, os.cpu_count() or 1))
    return Capacity(count, slots, pool, load, context, kind,
                    not memory.weights or not memory.context_bytes or host is None)


def available_slots(memory, *, requested, mode, native, remote, shared, reserved):
    """Return the run's total allowed requests and whether other teams filled RAM.

    Other requests to the same local runtime share the load and warm context
    credit. Calculate their aggregate ceiling first, then deduct occupied slots.
    All providers also compete for the host's per-agent memory allowance,
    including the queued and retained roles of teams that are running.
    """
    plan = calculate(memory, requested=requested + shared, mode=mode, native=native, remote=remote)
    host = host_slots(memory)
    return max(0, min(plan.parallel - shared, host - reserved)), host <= reserved
