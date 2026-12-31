# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Read inline findings from a local SARIF report. Artifact URIs are display text."""
from collections import Counter
from dataclasses import dataclass
import json
import os
import re
import stat

from swarm_context import clip_utf8

MAX_REPORT_BYTES = 4 * 1024 * 1024
MAX_FINDINGS = 5000
LEVELS = ("error", "warning", "note", "none")
_ARGUMENT = re.compile(r"\{\{|\}\}|\{([0-9]{1,3})\}")


class ReportError(ValueError):
    pass


@dataclass(frozen=True)
class Finding:
    level: str
    rule: str
    location: str
    message: str
    tool: str

    def details(self):
        heading = [self.level.capitalize(), self.rule, self.tool]
        summary = " · ".join(filter(None, heading))
        if self.location:
            summary += "\n" + self.location
        return f"{self.message}\n\n{summary}"


def validate_shared_findings(findings):
    """Only an immutable selection of already parsed rows can cross into a goal."""
    if (type(findings) is not tuple or len(findings) > MAX_FINDINGS
            or any(type(row) is not Finding or row.level not in LEVELS
                   or any(type(s) is not str for s in (row.level, row.rule, row.location, row.message, row.tool))
                   for row in findings)):
        raise ReportError("Share a selection of parsed SARIF findings.")


def _excerpt(text, budget):
    # Bound JSON, even for control characters or long quoted scanner output.
    plain = "".join(c if c.isprintable() else " " for c in text[:budget + 1])
    return clip_utf8(plain, budget)


def inspect_findings(findings, request):
    """Answer a report action in memory. IDs always index the original shared rows."""
    action = request["action"]
    if action == "read_finding":
        index = request.get("id")
        if set(request) != {"action", "id"} or type(index) is not int or not 1 <= index <= len(findings):
            raise ReportError("Choose a finding id from the shared report.")
        row = findings[index - 1]
        return {"id": index, "message": _excerpt(row.message, 2048), "severity": row.level,
                "rule": _excerpt(row.rule, 160), "location": _excerpt(row.location, 320),
                "tool": _excerpt(row.tool, 128)}

    allowed = {"action", "severity", "rule", "location"}
    if action == "list_findings":
        allowed.add("offset")
    if action not in ("list_findings", "report_summary") or set(request) - allowed:
        raise ReportError("Use only the listed report action and its filters.")
    if "severity" in request and request["severity"] not in LEVELS:
        raise ReportError("Use error, warning, note or none for severity.")
    offset = request.get("offset", 0)
    if type(offset) is not int or not 0 <= offset <= len(findings):
        raise ReportError("Use the next_offset from the previous page.")
    rule, location = request.get("rule", ""), request.get("location", "")
    if any(not isinstance(s, str) or len(s) > 256 or (s and not s.isprintable()) for s in (rule, location)):
        raise ReportError("Use plain text up to 256 characters for rule and location filters.")
    rule, location = rule.casefold(), location.casefold()
    counts = dict.fromkeys(LEVELS, 0)
    rules = Counter()
    rows = []
    total = 0
    for index, row in enumerate(findings, 1):
        if (("severity" in request and request["severity"] != row.level)
                or (rule and rule not in row.rule.casefold())
                or (location and location not in row.location.casefold())):
            continue
        counts[row.level] += 1
        if action == "report_summary":
            rules[row.rule] += 1
        elif total >= offset and len(rows) < 8:
            rows.append({"id": index, "severity": row.level, "rule": _excerpt(row.rule, 80),
                         "location": _excerpt(row.location, 144)})
        total += 1
    result = {"total": total, "by_severity": counts}
    if action == "report_summary":
        result["distinct_rules"] = len(rules)
        result["top_rules"] = [{"rule": _excerpt(name, 128), "count": count}
                               for name, count in rules.most_common(8)]
    else:
        result["findings"] = rows
        if offset + len(rows) < total:
            result["next_offset"] = offset + len(rows)
    return result


def _object(value):
    return value if isinstance(value, dict) else {}


def _array(value):
    return value if isinstance(value, list) else []


def _at(values, index):
    if type(index) is int and 0 <= index < len(values):
        return _object(values[index])
    return {}


def _text(value, limit=1000):
    if not isinstance(value, str):
        return ""
    # Replace unpaired UTF-16 surrogates accepted by JSON before passing text to Qt.
    value = value[:limit + 1].encode("utf-8", "replace").decode().strip()
    return value if len(value) <= limit else value[:limit] + "…"


def _message(result, rule, component):
    message = _object(result.get("message"))
    key = _text(message.get("id"))
    template = _text(message.get("text") or message.get("markdown"), 4000)
    if not template and key:
        for messages in (rule.get("messageStrings"), component.get("globalMessageStrings")):
            entry = _object(_object(messages).get(key))
            template = _text(entry.get("text") or entry.get("markdown"), 4000)
            if template:
                break
    if not template:
        if key:
            return f"Message ID {key}"
        raise ReportError("A result is missing its message.")
    arguments = _array(message.get("arguments"))
    if arguments:
        def fill(match):
            if match[1] is None:
                return match[0][0]
            index = int(match[1])
            return _text(arguments[index], 256) if index < len(arguments) else match[0]
        template = _text(_ARGUMENT.sub(fill, template), 4000)
    return template


def _location(result, artifacts):
    for location in _array(result.get("locations")):
        physical = _object(_object(location).get("physicalLocation"))
        artifact = _object(physical.get("artifactLocation"))
        uri = _text(artifact.get("uri"))
        if not uri:
            cached = _at(artifacts, artifact.get("index"))
            uri = _text(_object(cached.get("location")).get("uri"))
        if uri:
            region = _object(physical.get("region"))
            for key in ("startLine", "startColumn"):
                number = region.get(key)
                if type(number) is not int or number <= 0:
                    break
                uri += f":{number}"
            return uri
    return ""


def _rules(component):
    rules = _array(component.get("rules"))
    by_id = {r["id"]: r for r in rules if isinstance(r, dict) and isinstance(r.get("id"), str)}
    return rules, by_id


def _read_run(run, findings):
    tool = _object(run.get("tool"))
    driver = _object(tool.get("driver"))
    if not _text(driver.get("name")):
        raise ReportError("A run is missing its analysis tool name.")
    results = run.get("results", [])
    if not isinstance(results, list):
        raise ReportError("A run's results must be a list.")
    if _object(run.get("externalPropertyFileReferences")).get("results"):
        raise ReportError("This report references external results. Export a self-contained SARIF report.")
    if len(findings) + len(results) > MAX_FINDINGS:
        raise ReportError(f"This workspace supports up to {MAX_FINDINGS:,} findings per report.")

    extensions = _array(tool.get("extensions"))
    if len(extensions) > 1024:
        raise ReportError("This report has too many tool components to review.")
    components = [driver] + [_object(item) for item in extensions]
    rulesets = [_rules(component) for component in components]
    artifacts = _array(run.get("artifacts"))
    for result in results:
        if not isinstance(result, dict):
            raise ReportError("A run contains an invalid result.")
        ref = _object(result.get("rule"))
        ext = _object(ref.get("toolComponent")).get("index")
        slot = ext + 1 if type(ext) is int and 0 <= ext < len(extensions) else 0
        component = components[slot]
        rules, by_id = rulesets[slot]
        rule_id = _text(result.get("ruleId") or ref.get("id"))
        rule = by_id.get(rule_id) or _at(rules, result.get("ruleIndex", ref.get("index")))
        default_level = _object(rule.get("defaultConfiguration")).get("level", "warning")
        if result.get("kind", "fail") != "fail":
            default_level = "none"
        level = result.get("level", default_level)
        if level not in LEVELS:
            raise ReportError("A result contains an unsupported severity.")
        findings.append(Finding(level, rule_id or _text(rule.get("id")), _location(result, artifacts),
                                _message(result, rule, component), _text(component.get("name"))))


def read_report(path):
    """Load a single regular file; never resolve references embedded in the report."""
    if os.fspath(path).replace(chr(92), "/").startswith("//"):
        raise ReportError("Choose a report on a local drive.")
    try:
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ReportError("Choose a regular SARIF file.")
            if info.st_size > MAX_REPORT_BYTES:
                raise ReportError("Choose a SARIF report of 4 MiB or less.")
            data = stream.read(MAX_REPORT_BYTES + 1)
        if len(data) > MAX_REPORT_BYTES:
            raise ReportError("Choose a SARIF report of 4 MiB or less.")
        report = json.loads(data)
    except (UnicodeError, RecursionError, ValueError) as exc:
        if isinstance(exc, ReportError):
            raise
        raise ReportError("The file could not be read as JSON.") from exc
    except OSError as exc:
        raise ReportError(f"Could not open the report. {exc.strerror or 'Check file access.'}") from exc
    if _object(report).get("version") != "2.1.0":
        raise ReportError("Choose a SARIF 2.1.0 report.")
    if not isinstance(report.get("runs"), list):
        raise ReportError("The report has no readable analysis runs.")
    findings = []
    for run in report["runs"]:
        _read_run(_object(run), findings)
    return findings
