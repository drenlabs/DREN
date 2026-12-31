# SPDX-License-Identifier: GPL-3.0-only
"""Named text-inference CLIs supported by DREN connection profiles."""
import os
from pathlib import Path
import shutil


CLI_PROVIDERS = {
    "cli_opencode": ("OpenCode CLI", "", ""),
    "cli_ollama": ("Ollama CLI", "", ""),
    "cli_claude": ("Claude Code CLI", "", ""),
    "cli_llm": ("LLM CLI", "", ""),
}
PROGRAMS = {"cli_opencode": "opencode", "cli_ollama": "ollama", "cli_claude": "claude", "cli_llm": "llm"}
CLI_HINTS = {
    "cli_opencode": "Use OpenCode v2 and a provider/model from opencode models. The CLI uses its own connection.",
    "cli_ollama": "Use a model from ollama list on this computer.",
    "cli_claude": "Sign in with claude auth login, then enter a model ID or alias.",
    "cli_llm": "Use a model from llm models. The CLI manages its provider credentials.",
}


def cli_program(provider):
    """Resolve a fixed program name from an absolute PATH entry, never from the study/project directory."""
    program = PROGRAMS[provider]
    search = os.pathsep.join(p for p in os.get_exec_path() if os.path.isabs(p))
    result = shutil.which(program, path=search) if search else None
    if result and Path(result).is_absolute() and Path(result).suffix.lower() not in (".bat", ".cmd"):
        return result
    return None
