# SPDX-License-Identifier: GPL-3.0-only
"""Read the operating system's device inventory without opening a model runtime."""
import json
import os
from pathlib import Path
import platform
import re
import shlex
import socket
import subprocess
import sys

from gpu_runtime import query_gpus
from model_data import human_bytes, system_memory
from runtime_paths import external_process_context


def _read(path):
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return ""


def _command(args, timeout=8):
    with external_process_context():
        result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout,
                                check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return result.stdout.decode("utf-8-sig", errors="replace")


def _linux(info):
    devices = info["devices"]
    sys_root = Path("/sys")
    dmi = sys_root / "class/dmi/id"
    info["machine"] = _read(dmi / "product_version") or _read(dmi / "product_name")
    cpu_fields = dict(line.split(":", 1) for line in _read(Path("/proc/cpuinfo")).splitlines() if ":" in line)
    cpu = {key.strip(): value.strip() for key, value in cpu_fields.items()}
    info["cpu"] = cpu.get("model name") or cpu.get("Hardware") or info["cpu"]

    try:
        pci = _command(["lspci", "-Dmm"])
    except (OSError, subprocess.SubprocessError):
        pci = ""
    if pci:
        for line in pci.splitlines():
            fields = shlex.split(line)
            if len(fields) < 4:
                continue
            slot, kind, vendor, name = fields[:4]
            group = "PCI devices"
            if kind.startswith(("VGA", "Display", "3D")):
                group = "Graphics"
            elif "Audio" in kind or "audio" in kind:
                group = "Audio"
            elif "Network" in kind or "Ethernet" in kind:
                group = "Network"
            devices.append((group, f"{vendor} {name}", f"{kind} ({slot})"))
    else:
        for entry in sorted((sys_root / "bus/pci/devices").glob("*")):
            vendor, product = _read(entry / "vendor"), _read(entry / "device")
            group = "Graphics" if _read(entry / "class").startswith("0x03") else "PCI devices"
            devices.append((group, f"PCI {vendor}:{product}", entry.name))

    for drive in sorted((sys_root / "class/block").glob("*")):
        if (drive / "partition").exists() or not (drive / "device").exists():
            continue
        sectors = _read(drive / "size")
        size = human_bytes(int(sectors) * 512, 1) if sectors.isdigit() else ""
        devices.append(("Storage", _read(drive / "device/model") or drive.name, f"{drive.name}  {size}".rstrip()))
    for usb in sorted((sys_root / "bus/usb/devices").glob("*")):
        if not (usb / "idProduct").is_file() or usb.name.startswith("usb"):
            continue
        product = _read(usb / "product") or f"USB {_read(usb / 'idVendor')}:{_read(usb / 'idProduct')}"
        devices.append(("USB", product, _read(usb / "manufacturer")))
    for display in sorted((sys_root / "class/drm").glob("card*-*")):
        if _read(display / "status") == "connected":
            modes = _read(display / "modes").splitlines()
            devices.append(("Displays", display.name.split("-", 1)[-1], modes[0] if modes else "Connected"))
    for supply in sorted((sys_root / "class/power_supply").glob("*")):
        kind = _read(supply / "type")
        if kind:
            devices.append(("Power", _read(supply / "model_name") or supply.name, kind))


# Select only the fields shown. Serial numbers, hardware IDs and network addresses are unnecessary.
_WINDOWS = """
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$ProgressPreference = 'SilentlyContinue'
[ordered]@{
 system = Get-CimInstance Win32_ComputerSystem | Select-Object -ExpandProperty Model
 cpu = @(Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name)
 graphics = @(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion)
 disks = @(Get-CimInstance Win32_DiskDrive | Select-Object Model,Size)
 memory = @(Get-CimInstance Win32_PhysicalMemory | Select-Object DeviceLocator,Capacity)
 hardware = @(Get-CimInstance Win32_PnPEntity -Filter 'Present = TRUE' | Select-Object Name,PNPClass)
} | ConvertTo-Json -Depth 4 -Compress
"""


def _windows(info):
    shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    data = json.loads(_command([str(shell), "-NoProfile", "-NonInteractive", "-Command", _WINDOWS], 14))
    info["machine"] = data.get("system") or ""
    info["cpu"] = ", ".join(str(name) for name in data.get("cpu") or [] if name) or info["cpu"]
    devices = info["devices"]
    for card in data.get("graphics") or []:
        if card.get("Name"):
            devices.append(("Graphics", card["Name"], card.get("DriverVersion") or ""))
    for disk in data.get("disks") or []:
        devices.append(("Storage", disk.get("Model") or "Disk", human_bytes(disk.get("Size"), 1)))
    for bank in data.get("memory") or []:
        devices.append(("Memory modules", bank.get("DeviceLocator") or "Memory module", human_bytes(bank.get("Capacity"), 1)))
    for node in data.get("hardware") or []:
        kind = node.get("PNPClass") or "Devices"
        if node.get("Name") and kind not in ("Display", "DiskDrive", "Processor"):
            devices.append((kind, node["Name"], ""))


def _mac(info):
    sections = ["SPHardwareDataType", "SPDisplaysDataType", "SPStorageDataType", "SPAudioDataType", "SPUSBDataType",
                "SPPCIDataType"]
    data = json.loads(_command(["/usr/sbin/system_profiler", "-json", "-detailLevel", "mini", *sections], 18))
    host = next(iter(data.get("SPHardwareDataType") or [{}]))
    info["machine"] = host.get("machine_name") or host.get("machine_model") or ""
    info["cpu"] = host.get("chip_type") or host.get("cpu_type") or info["cpu"]
    devices = info["devices"]
    for card in data.get("SPDisplaysDataType") or []:
        name = card.get("sppci_model") or card.get("_name")
        if name:
            detail = card.get("spdisplays_vram") or card.get("spdisplays_vram_shared") or ""
            devices.append(("Graphics", name, str(detail)))
        for display in card.get("spdisplays_ndrvs") or []:
            devices.append(("Displays", display.get("_name") or "Display", display.get("_spdisplays_resolution") or ""))
    for disk in data.get("SPStorageDataType") or []:
        hardware = disk.get("physical_drive") or {}
        devices.append(("Storage", hardware.get("device_name") or disk.get("_name") or "Volume",
                        human_bytes(disk.get("size_in_bytes"), 1)))
    for section, group in (("SPAudioDataType", "Audio"), ("SPUSBDataType", "USB"), ("SPPCIDataType", "PCI devices")):
        pending = list(data.get(section) or [])
        while pending:
            item = pending.pop(0)
            if item.get("_name"):
                devices.append((group, item["_name"], item.get("manufacturer") or ""))
            pending.extend(item.get("_items") or [])


def system_specs():
    """Summarize the current hardware without identifiers, paths, interfaces or peripherals."""
    info = collect_inventory()
    lines = []

    def add(label, *values):
        text = ", ".join(" ".join(str(v).split()) for v in values if v)
        if text:
            lines.append(f"{label} — {text}")

    add("Computer", info.get("machine"))
    add("OS", info.get("system"), info.get("architecture"))
    threads = info.get("logical_cpus")
    add("CPU", info.get("cpu"), f"{threads} logical CPUs" if threads else "")
    total = (info.get("memory") or {}).get("total")
    if total:
        add("RAM", human_bytes(total, 1))
    cards = info.get("cuda", [])
    for card in cards:
        memory = card.get("total_bytes")
        add("GPU", card.get("name"), f"{human_bytes(memory, 1)} VRAM" if memory else "")
    storage = []
    for group, name, detail in info.get("devices", []):
        if group == "Graphics" and not (cards and "nvidia" in name.casefold()):
            add("GPU", name)
        elif group == "Storage":
            # Some platforms include a volume name or path before the capacity.
            capacity = re.search(r"\b[\d,]+(?:\.\d+)? [KMGTPE]i?B\b", detail or "", re.I)
            if capacity:
                storage.append(capacity.group())
    if storage:
        add("Storage", *(f"{storage.count(size)} × {size}" if storage.count(size) > 1 else size
                         for size in dict.fromkeys(storage)))
    if info.get("error") or not lines:
        lines.append("Some hardware details were unavailable.")
    return "\n".join(lines)


def collect_inventory():
    """Run on a background thread, when the page first opens or the user refreshes."""
    info = {"system": platform.system(), "architecture": platform.machine(), "machine": "",
            "cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
            "memory": system_memory(), "devices": [], "cuda": [], "error": "", "cuda_error": ""}
    reader = {"linux": _linux, "win32": _windows, "darwin": _mac}.get(sys.platform)
    try:
        if reader:
            reader(info)
        if sys.platform != "win32":
            for _, name in socket.if_nameindex():
                if name not in ("lo", "lo0"):
                    info["devices"].append(("Network interfaces", name, ""))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        info["error"] = f"Some hardware details are unavailable ({type(error).__name__})."
    if sys.platform != "darwin":
        gpu_data = query_gpus()
        info["cuda"] = gpu_data["gpus"]
        info["cuda_error"] = gpu_data.get("error") or ""
    return info
