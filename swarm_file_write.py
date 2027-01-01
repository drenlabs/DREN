# SPDX-License-Identifier: GPL-3.0-only
"""Create one assigned project file using a local Swarm's existing command grant."""
import hashlib
import json
import os
import re

from ai_tools import ToolRegistry
from workspace_tools import (MAX_WRITE_BYTES, confined_path, execute_workspace_tool, read_text_file,
                             relative_parts, selected_host_workspace, selected_workspace, workspace_identity)


class FileRequestError(ValueError):
    """A malformed file request rejected before any process or write."""


# Bind only an explicit creation target at the beginning of this role's
# assignment. Never pick a name out of the team brief, references or a URL.
_TARGET = re.compile(
    r"^\s*(?:\d+[.)]\s*)?(?:please\s+)?(?:use\s+run_command\s+to\s+)?"
    r"(?:build|create|write|implement|generate)\s+(?:only\s+)?"
    r"(?:(?:the|a|new|file)\s+){0,3}(['\"\x60]?)"
    r"([a-z0-9_-][a-z0-9_.-]{0,75}\.(?:html?|css|[cm]?js|txt|json))\1"
    r"(?=$|[.](?=\s|$)|[:;\s])", re.I | re.ASCII)


def assigned_file(assignment):
    match = _TARGET.match(assignment)
    if not match or re.match(r"\s+(?:and|or)\s+\S+\.\w+", assignment[match.end():], re.I):
        return None
    try:
        relative_parts(match[2])
    except ValueError:
        return None
    return match[2]


def project_identity(context):
    if not isinstance(context, dict) or context.get("command_grant") is not True:
        raise FileRequestError("Run commands is not enabled.")
    selected_host_workspace(context)
    root, _ = selected_workspace(context)  # no implicit home or system root
    return workspace_identity(root)


def write_instruction(target):
    example = {"action": "tool", "name": "run_command", "arguments": {"write_file": target, "content": "…"}}
    return (" Your file is " + target + ". To create it directly use "
            + json.dumps(example, ensure_ascii=False, separators=(",", ":"))
            + r'. Replace … with complete UTF-8 text. Encode line breaks as \n once. No shell quoting, '
              'fences or argv in this form. Keep it short. Existing files cannot be replaced. '
              'If verified is true, report the file and byte count, not app behavior.')


def check_request(target, arguments):
    """Reject known mistaken redirections. Never repair, execute or parse general shell code here."""
    if "write_file" in arguments:
        if not target:
            raise FileRequestError("No file creation was offered this turn. Nothing ran.")
        if (set(arguments) != {"write_file", "content"} or arguments["write_file"] != target
                or not isinstance(arguments["content"], str)):
            raise FileRequestError("Nothing ran. Use only write_file and content." + write_instruction(target))
        return
    argv = arguments.get("argv")
    if not target or not isinstance(argv, list) or len(argv) < 3 or not all(isinstance(s, str) for s in argv):
        return
    if os.path.basename(argv[0]) not in ("sh", "bash", "zsh") or argv[1] != "-c":
        return
    script = argv[2].strip()
    if not re.match(r"printf\s+", script):
        return
    # The positional printf template is commonly double-escaped by small
    # models. Backslash-quoted shell delimiters create literal quotes on disk.
    if re.search(r'>\s*\\"[^"\n]+\\"\s*$', script):
        raise FileRequestError("Nothing ran. Escaped quotes would become filename characters." + write_instruction(target))
    match = re.search(r""">\s*(["']?)([\w.-]+|\$[0-9])\1\s*$""", script)
    if match:
        dest = match[2]
        if dest.startswith("$") and match[1] != "'":
            pos = 3 + int(dest[1:])
            dest = argv[pos] if pos < len(argv) else None
        if dest != target:
            raise FileRequestError("Nothing ran. The redirection does not match your assignment." + write_instruction(target))


def _create(context, target, content):
    from harness_process import execute_approved_action

    pin = context.get("_swarm_project")
    if not pin or project_identity(context) != pin:
        raise FileRequestError("The selected project changed. Nothing was written.")
    root, _ = selected_workspace(context)
    payload = content.encode("utf-8")
    if not payload or len(payload) > MAX_WRITE_BYTES or b"\0" in payload:
        raise FileRequestError("Supply nonempty UTF-8 text up to 32 KiB without NUL characters.")
    if confined_path(root, target, missing_leaf=True).exists():
        raise FileRequestError("File already exists. Nothing was overwritten. Inspect it before proposing changes.")
    # Use the same atomic, no-clobber operation as the workspace editor.
    # Only the explicitly granted command mode reaches this path.
    request = execute_workspace_tool("workspace_write_file", {
        "path": target, "content": content, "expected_sha256": "new"}, context)["request"]
    digest = hashlib.sha256(payload).hexdigest()
    if request["workspace_identity"] != pin or request["content_sha256"] != digest:
        raise FileRequestError("The project or encoded text changed. Nothing was written.")
    outcome = execute_approved_action(request, context.get("_cancel_event"), agent=True)
    if outcome["status"] != "completed":
        return {"status": outcome["status"], "verified": False, "message": "Creation did not complete."}
    try:
        _, actual, stamp = read_text_file(root, target, MAX_WRITE_BYTES)
        verified = actual == digest and stamp["size"] == len(payload) and workspace_identity(root) == pin
    except (OSError, ValueError):
        verified = False
    if not verified:
        return {"status": "failed", "path": target, "created": True, "verified": False,
                "message": "Created, but read-back could not confirm the expected bytes. Inspect before retrying."}
    result = {"status": "completed", "path": target, "bytes": len(payload), "sha256": digest,
              "created": True, "verified": True}
    if "\n" not in content and content.count(r"\n") >= 2:
        result["warning"] = r"Contains literal \n sequences and no line breaks. Check whether that was intended."
    return result


class SwarmRegistry(ToolRegistry):
    """Only a Swarm runner can supply the private assignment and pinned directory."""
    def execute(self, name, arguments, context=None):
        if name == "run_command" and isinstance(arguments, dict) and "write_file" in arguments:
            target = (context or {}).get("_swarm_target")
            check_request(target, arguments)
            return _create(context, target, arguments["content"])
        return super().execute(name, arguments, context)
