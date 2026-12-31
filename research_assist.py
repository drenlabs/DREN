# SPDX-License-Identifier: GPL-3.0-only
"""Local research planning, reviewable recipe proposals and reproducibility reports."""
from __future__ import annotations

from html import escape
import hashlib
import json
import re

from lab_tools import execute_lab_tool, recipe_properties
from model_settings import TARGETS, normalize_training
from workspace_data import RECIPE_PRESETS


def _request(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 4096:
        raise ValueError("Enter a request of 1 to 4,096 characters.")
    return text.strip()


# Starter cases have known answers. Users expand them into a held-out suite.
_TASKS = (
    (r"\b(math\w*|algebra|arithmetic|geometry|fractions?)\b", "Mathematics", "exact final answer",
     [("Return only the integer. What is 17 × 13?", "221"), ("Return the reduced fraction for 18/24.", "3/4"),
      ("Return only x. Solve 3x + 7 = 28.", "7")]),
    (r"\b(cod(?:e|ing)|python|programming|javascript|debugging)\b", "Code reasoning", "exact predicted output",
     [("What does Python print? print(sum(range(4))) Return only the output.", "6"),
      ("What does Python print? print('ab' * 3) Return only the output.", "ababab"),
      ("What does Python print? print(len(set([2, 3, 2]))) Return only the output.", "2")]),
    (r"\b(json|extract\w*|structured|pars(?:e|ing))\b", "Structured extraction", "exact canonical output",
     [('Order A7 contains three items. Return only the order ID.', 'A7'),
      ('Record: name Ana, age 12. Return only compact JSON with key age.', '{"age":12}'),
      ('City: Lima; country: Peru. Return just the country.', 'Peru')]),
    (r"\b(classif\w*|sentiment|categor\w*)\b", "Classification", "exact label",
     [("Classify as positive or negative. 'I loved it.' Return only the label.", "positive"),
      ("Classify as positive or negative. 'The service was dreadful.' Return only the label.", "negative"),
      ("Classify as positive or negative. 'It exceeded my expectations.' Return only the label.", "positive")]),
    (r"\b(instruct\w*|format\w*)\b", "Instruction following", "exact format and content",
     [("Reply with exactly one lowercase word: the color of grass.", "green"),
      ("Reverse the characters in DREN. Reply with the result only.", "NERD"),
      ("Write the digits 1 to 3 separated by commas without spaces.", "1,2,3")]),
)


def research_plan(text):
    goal = _request(text)
    task = next((entry for entry in _TASKS if re.search(entry[0], goal, re.I)), None)
    if task is None:
        qualitative = (
            (r"\b(summari\w*|summaries|summarization|shorten)\b", "Summarization", "factual coverage", "List three must-preserve facts for each source. Pass a summary only if it contains all three and adds no unsupported claim."),
            (r"\b(translat\w*|bilingual|multilingual)\b", "Translation", "meaning preservation", "Collect source and reference translations for the requested language pair. Have a fluent reviewer score omissions, additions and changed meaning."),
            (r"\b(retriev\w*|citation\w*|ground\w*|documents?|hallucination\w*)\b", "Grounded answers", "supported-answer rate", "Pair each question with a fixed evidence passage. Require a correct answer supported by the passage, or abstention when evidence is missing."),
            (r"\b(writ\w*|style|tone|creative)\b", "Writing", "rubric pass rate", "Specify three observable style constraints for each prompt. Require both reviewers to mark all three present before awarding a pass."),
        )
        match = next((item for item in qualitative if re.search(item[0], goal, re.I)), None)
    else:
        match = None
    speed = bool(re.search(r"\b(latency|faster|throughput|speed|performance per second)\b", goal, re.I))
    domain, measure, samples = task[1:] if task else ((match[1], match[2], []) if match else ("Task-specific evaluation", "rubric pass rate", []))
    count_match = re.search(r"\b(\d{1,4})\s+(?:held[ -]out\s+)?(?:cases|examples|prompts|questions|problems)\b", goal, re.I)
    sample_count = int(count_match[1]) if count_match else 20
    if sample_count == 0:
        raise ValueError("Choose at least one evaluation case.")
    if samples:
        cases = [{"id": f"starter-{i}", "prompt": prompt, "expected": answer}
                 for i, (prompt, answer) in enumerate(samples, 1)]
        suite = f"Use the starter cases to design {sample_count} held-out examples spanning easy, typical and difficult cases. Record one expected output per case."
        score = f"Use the paired exact-match counts for {measure}."
    else:
        cases = []
        suite = f"Collect {sample_count} representative prompts for “{goal}”. Define a binary pass criterion and a reference answer for each, before seeing model outputs."
        if match:
            suite += " " + match[3]
        score = "Score each base and adapter answer against the same prewritten rubric, blinded to the model label."
    if sample_count > 50:
        suite += " Divide the benchmark into DREN comparison suites of at most 50 cases."
    target = re.search(r"\b(\d{1,3}(?:\.\d+)?)\s*%\s*(?:exact[ -]match|accuracy|pass rate|correct)", goal, re.I)
    if target and float(target[1]) > 100:
        raise ValueError("A percentage of correct responses must be between 0 and 100.")
    criterion = ("Reduce median per-case generation time by at least 10% while losing no paired passes. "
                 "Repeat each case three times and compare warm runs." if speed else
                 f"Require at least {min(2,sample_count)} more passes across the same {sample_count} cases. Retest with another seed before accepting the change.")
    if target:
        criterion += f" Also meet the requested threshold of {target[1]}% on the frozen evaluation set."
    return {"goal": goal, "domain": domain, "metric": "generation time and pass rate" if speed else measure,
            "steps": [
                {"title": "Build a held-out benchmark", "experiment": suite,
                 "decision": "Keep every evaluation case outside the training dataset.", "workspace": "dataset"},
                {"title": "Measure the baseline", "experiment": "Freeze the base checkpoint, generation profile, seed and suite. Record a base answer and its elapsed time for each case.",
                 "decision": "Save the case IDs and mark each pass or failure before tuning.", "workspace": "comparison"},
                {"title": "Train one candidate", "experiment": f"Group baseline errors by failure type. Collect separate training examples for the most frequent failure in “{goal}”. Train a short QLoRA pilot with the same base.",
                 "decision": "Keep the data split and all other controls fixed when varying one recipe field.", "workspace": "recipe"},
                {"title": "Compare and decide", "experiment": score + " Inspect regressions by case.",
                 "decision": criterion, "workspace": "comparison"},
                {"title": "Record the result", "experiment": "Export the run manifest and paired comparison with the exact recipe and checkpoints.",
                 "decision": "Record sample size, observed differences and whether the proposed acceptance criterion was met.", "workspace": "report"}],
            "cases": cases}


_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?(?:k\b)?"
_SEP = r"\s*(?:(?:of|at|to|is|equals?)\s+|[:=]\s*)?"
_FIELDS = {
    "rank": r"(?:lora[ -]?)?rank", "alpha": r"(?:lora[ -]?)?alpha", "learning_rate": r"learning[ -]rate|lr",
    "epochs": r"epochs?", "batch_size": r"(?:micro[ -]?)?batch(?:[ -]size)?",
    "gradient_accumulation": r"gradient[ -]accumulation(?:[ -]steps)?|accumulate",
    "sequence_length": r"context(?:[ -](?:length|window))?|sequence(?:[ -]length)?|seq[ -]len",
    "save_total_limit": r"checkpoint retention|checkpoint limit",
    "seed": "seed", "max_steps": r"max(?:imum)?[ -]steps|optimizer[ -]steps",
    "save_steps": r"(?:checkpoint|save)(?:s)?(?: every| interval)", "eval_steps": r"(?:evaluate|eval)(?: every| interval)",
    "eval_fraction": r"hold[ -]?out(?: fraction)?|held[ -]out(?: fraction)?|validation (?:fraction|split)",
    "dropout": r"(?:lora[ -]?)?dropout", "warmup_ratio": r"warm[ -]?up(?: ratio)?", "weight_decay": r"weight[ -]decay",
}
_NUMWORDS = dict(zip("one two three four five six seven eight nine ten sixteen thirty-two sixty-four".split(),
                      (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 32, 64)))


def propose_recipe(text, context, *, allow_empty=False):
    request = _request(text)
    base = context.get("training_plan") or {}
    if context.get("training_plan_error"):
        raise ValueError(context["training_plan_error"])
    if base.get("resume_checkpoint") or base.get("warm_start_adapter"):
        raise ValueError("Clear the continuation in Fine-tune before proposing a fresh recipe.")
    normalized = re.sub(r"(?<=\d),(?=\d{3}\b)", "", request.lower().replace("_", " "))
    normalized = re.sub(r"\b(?:" + "|".join(_NUMWORDS) + r")\b", lambda m: str(_NUMWORDS[m[0]]), normalized)
    normalized = re.sub(r"(?<=\d)\s*(?:percent|per cent)\b", "%", normalized)
    if re.search(r"\b(?:less than|more than|at (?:least|most)|under|below|over|above|between|not|avoid)\s+(?:(?:a|rank|batch|lr|epochs?)\s+){0,2}[+-]?(?:\d|\.\d)", normalized):
        raise ValueError("Give one exact recipe value for each range, limit or excluded value.")
    changes, reasons, explicit = {}, {}, {}
    numeric_matches = []
    for phrase, preset in ((r"\b(quick|short|smoke|pilot)\b", "Short iteration"),
                           (r"\b(?:attention[ -]only|only (?:the )?attention)\b", "Attention-only"),
                           (r"\blong(?:er)?[ -](?:sequences?|context)\b", "Longer sequences")):
        if re.search(r"\b(?:not|no|avoid|without)\s+(?:a |an )?(?:" + phrase + ")", normalized):
            raise ValueError("Describe the specific recipe settings you want to use.")
        if re.search(phrase, normalized):
            changes.update(RECIPE_PRESETS[preset])
            reasons.update(dict.fromkeys(RECIPE_PRESETS[preset], preset))
    if re.search(r"\b(low (?:memory|vram)|memory[ -]efficient|limited (?:vram|memory))\b", normalized):
        efficient = {"batch_size": 1, "gradient_checkpointing": True, "sequence_length": 512}
        changes.update(efficient)
        reasons.update(dict.fromkeys(efficient, "Low-memory starting point"))
    def setting(key, value, evidence):
        if key in explicit and explicit[key] != value:
            raise ValueError(f"Conflicting values for {key}. Enter one value.")
        explicit[key] = value
        changes[key], reasons[key] = value, evidence.strip()

    for key, label in _FIELDS.items():
        patterns = [rf"\b(?:{label})\b{_SEP}(?P<num>{_NUM})(?P<pct>\s*%)?(?![\w.])"]
        suffix = {"epochs": "epochs?", "sequence_length": r"tokens?(?: of)? (?:context|sequence)",
                  "eval_fraction": r"(?:held[ -]out|holdout|validation split)",
                  "rank": r"(?:lora )?rank"}.get(key)
        if suffix:
            patterns.append(rf"(?<![\w.])(?P<num>{_NUM})(?P<pct>\s*%)?\s+(?:{suffix})\b")
        for pattern in patterns:
            for match in re.finditer(pattern, normalized):
                numeric_matches.append(match.span("num"))
                raw = match["num"]
                number = float(raw.removesuffix("k")) * (1024 if raw.endswith("k") else 1)
                if match["pct"]:
                    if key not in ("eval_fraction", "warmup_ratio", "dropout", "weight_decay"):
                        raise ValueError(f"A percentage is unsupported for {key}.")
                    number /= 100
                if number.is_integer():
                    number = int(number)
                setting(key, number, match[0])
    for m in re.finditer(r"(?<![\w.])(\d+)\s+(?:optimizer\s+)?steps?\b", normalized):
        before = normalized[max(0, m.start()-30):m.start()]
        if not re.search(r"(?:every|interval|accumulation|accumulate|pause at|warmup|warm up|logging|log)\s*(?:of|=|:)?\s*$", before):
            numeric_matches.append(m.span(1))
            setting("max_steps", int(m[1]), m[0])
    booleans = {
        "packing": r"(?:sequence )?packing", "gradient_checkpointing": r"(?:gradient|activation) checkpointing",
        "early_stopping": "early stopping", "assistant_only": r"assistant[ -]only(?: loss)?"
    }
    pattern = "|".join(f"(?P<{key}>{phrase})" for key, phrase in booleans.items())
    previous_value, previous_end = None, 0
    for match in re.finditer(r"\b(?:(?P<neg>do not|don['’]t|never|not)\s+)?"
                             r"(?:(?P<action>avoid|no|without|disable|skip|turn off|enable|turn on|use)\s+)?"
                             r"(?:" + pattern + r")\b(?:\s*(?:[:=]\s*|\s+)(?P<suffix>off|on|false|true|disabled|enabled))?", normalized):
        key = next(key for key in booleans if match[key])
        action = match["action"]
        enabled = action not in ("avoid", "no", "without", "disable", "skip", "turn off")
        if match["neg"]:
            enabled = not enabled
        if match["suffix"]:
            suffix = match["suffix"] in ("on", "true", "enabled")
            if (action or match["neg"]) and enabled != suffix:
                raise ValueError(f"Conflicting instructions for {key}.")
            enabled = suffix
        elif not action and not match["neg"] and previous_value is not None:
            separator = normalized[previous_end:match.start()].strip()
            if separator in ("and", "or", "nor", ",", ", and", ", or"):
                enabled = previous_value
        setting(key, enabled, match[0])
        previous_value, previous_end = enabled, match.end()
    for scheduler in ("cosine", "linear"):
        if re.search(r"\b" + scheduler + r"(?: schedu(?:le|ler|ling))?\b", normalized):
            if re.search(r"\b(?:no|not|without|avoid|skip|(?:do not|don['’]t|never) use)\s+(?:a |the )?"+scheduler+r"\b", normalized):
                raise ValueError("Name the learning-rate schedule you want to use.")
            setting("lr_scheduler_type", scheduler, scheduler.title() + " schedule")
    if "epochs" in explicit and "max_steps" not in explicit:
        setting("max_steps", 0, "Use the requested epoch count")
    targets = [target for target in TARGETS if re.search(r"\b" + target + r"\b", request, re.I)]
    if targets:
        if re.search(r"\b(?:except|exclude|without|avoid|skip|excluding|do not|don['’]t|never|not|no)\b[^.,;\n]{0,50}?(?:"+"|".join(TARGETS)+")", request, re.I):
            raise ValueError("List only the target modules to include.")
        setting("targets", targets, "Named target modules")
    if not changes and not allow_empty:
        raise ValueError("Specify a setting such as rank, learning rate or epochs, or describe a short pilot, attention-only training or a low-memory run.")
    unresolved = [m[0] for m in re.finditer(r"(?<![\w.])"+_NUM+r"(?:%|\s*(?:gib|gb))?(?![\w.])", normalized)
                  if not any(start <= m.start() < end for start, end in numeric_matches)]
    ignored = []
    for expression in (r"\b(?:fp8|bf16|fp16|float16|bfloat16|8.bit weights|full fine.tuning)\b",
                       r"\b(?:download|upload|deploy|delete|start training|run (?:a )?(?:shell|command))\b"):
        ignored.extend(match[0] for match in re.finditer(expression, request, re.I))
    plan = normalize_training({**base, **changes}, context.get("layer_count", 36), require_dataset=False)
    return {"request": request, "overrides": changes, "reasons": reasons, "plan": plan,
            "explicit": explicit, "unmapped_numbers": unresolved, "unmapped": ignored}


def _model_fields():
    return {key: schema for key, schema in recipe_properties().items() if key not in ("gpu_ids", "gpu_strategy")}


def recipe_messages(text):
    fields = {key: spec.get("enum", spec["type"]) for key, spec in _model_fields().items()}
    instruction = (
        'Interpret a request for a QLoRA recipe as one JSON object with "overrides" and "unmapped". '
        'Overrides is an object of settings requested by the user. Omit all unrequested settings and defaults. '
        'Unmapped is a list of short phrases from the request that cannot be represented. '
        'For targets, use only q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj or down_proj. '
        'Never suggest commands or paths. Allowed fields and types: ' + json.dumps(fields, separators=(",", ":")))
    return [{"role": "system", "content": instruction}, {"role": "user", "content": _request(text)}]


def model_recipe(text, reply, context):
    from ai_tools import _validate_argument
    draft = propose_recipe(text, context, allow_empty=True)
    if not isinstance(reply, str) or not 0 < len(reply) <= 32768:
        raise ValueError("The local model returned an empty or oversized proposal.")
    try:
        parsed = json.loads(reply)
    except (ValueError, RecursionError) as exc:
        raise ValueError("The local model returned invalid JSON.") from exc
    schema = {"type": "object", "required": ["overrides"], "properties": {
        "overrides": {"type": "object", "properties": _model_fields()},
        "unmapped": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 500}}}}
    _validate_argument(parsed, schema)
    values = parsed["overrides"]
    for key, value in values.items():
        if key in draft["explicit"] and draft["explicit"][key] != value:
            raise ValueError(f"The model's proposal conflicts with the requested {key}. Review the request.")
        if key not in draft["overrides"] or value != draft["overrides"][key]:
            draft["reasons"][key] = "Local model interpretation"
    draft["overrides"].update(values)
    draft["unmapped"] = list(dict.fromkeys(draft["unmapped"] + parsed.get("unmapped", [])))
    if not draft["overrides"]:
        detail = " ".join(draft["unmapped"])
        raise ValueError("The model found no supported recipe changes. " + detail)
    draft["plan"] = normalize_training({**draft["plan"], **values}, context.get("layer_count", 36), require_dataset=False)
    return draft


def preflight_recipe(proposal, context):
    """Run the same bounded read-only checks as the lab's Training preflight tool."""
    return execute_lab_tool("training_preflight", {"overrides": proposal["overrides"]}, context)


def _text(value):
    if value is None:
        return "Unrecorded"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    return escape(str(value))


def _table(items):
    return '<table width="100%" cellpadding="5" cellspacing="0">' + "".join(f"<tr><th>{escape(key)}</th><td>{_text(value)}</td></tr>" for key, value in items) + "</table>"


def _digest(data):
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def experiment_report(run=None, comparison=None):
    """Return a standalone HTML document containing only evidence from supplied records."""
    if not run and not comparison:
        raise ValueError("Choose a training run or a paired comparison.")
    if run and not isinstance(run, dict):
        raise ValueError("Expected a training run record.")
    rows = []
    if comparison:
        if not isinstance(comparison, dict) or comparison.get("format") != "dren-paired-comparison":
            raise ValueError("Expected a DREN paired comparison export.")
        rows = comparison.get("results")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("The comparison has invalid result records.")
        for row in rows:
            if any(row.get(side) is not None and not isinstance(row[side], dict) for side in ("base", "adapter")):
                raise ValueError("The comparison contains an invalid pass.")
    parts = ["""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>DREN experiment report</title>
<style>body{max-width:56rem;margin:3rem auto;padding:0 1.5rem;color:#222131;font:16px/1.5 system-ui,sans-serif}
h1{font-size:2.1rem}h2{margin:2rem 0 .6rem;border-bottom:1px solid #c8c2d2;color:#443163}
h3{font-size:1rem}table{border-collapse:collapse;width:100%}th,td{padding:5px 10px;text-align:left;vertical-align:top;border-bottom:1px solid #e3e0e8;overflow-wrap:anywhere}
th{width:35%}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f3f7;padding:1rem}small{color:#544b60}
@media print{body{margin:0;max-width:none}h2,h3{break-after:avoid}tr{break-inside:avoid}}</style></head><body>
<h1>Experiment report</h1>"""]
    if run:
        recipe = run.get("recipe") or {}
        if not isinstance(recipe, dict):
            raise ValueError("The run contains invalid recipe metadata.")
        plan = run.get("plan") or recipe.get("plan") or {}
        if not isinstance(plan, dict):
            raise ValueError("The run contains an invalid recipe.")
        parts += ["<h2>Training run</h2>", _table([("Run ID", run.get("run_id")), ("Status", run.get("status")),
                  ("Base model", run.get("model_path") or recipe.get("model_path")), ("Run directory", run.get("path") or run.get("output_path")),
                  ("Dataset", plan.get("dataset")), ("Dataset type", run.get("dataset_kind")), ("Adapter", run.get("adapter_path"))])]
        parts += ["<h2>Observed metrics</h2>", _table([(name, run.get(key)) for name,key in (
            ("Optimizer steps","steps"), ("Planned steps","planned_steps"), ("Train loss","training_loss"),
            ("Baseline evaluation loss","baseline_eval_loss"), ("Final evaluation loss","final_eval_loss"),
            ("Trainable parameters","trainable_parameters"), ("Total parameters","total_parameters"))])]
        if run.get("metrics"):
            parts += ["<pre>", _text(run["metrics"]), "</pre>"]
        parts += ["<h2>Reproduction inputs</h2>"]
        for name, value in (("QLoRA recipe", plan), ("Dataset split", run.get("split") or recipe.get("split")),
                            ("Fingerprints", run.get("fingerprints")), ("Evaluation fingerprint", run.get("evaluation_fingerprint")),
                            ("Runtime", run.get("runtime")), ("GPU topology", run.get("gpu_topology"))):
            parts += [f"<h3>{name}</h3>", "<pre>", _text(value or None), "</pre>"]
        points = run.get("checkpoints") or []
        parts += ["<h2>Checkpoints</h2>"]
        for point in points:
            if isinstance(point, dict):
                parts.append(_table([("Checkpoint",point.get("path")), ("Step",point.get("step")), ("Planned endpoint",point.get("planned_steps"))]))
        parts.append(_table([("Latest checkpoint", run.get("latest_checkpoint") or run.get("checkpoint_path")),
                             ("Best checkpoint", run.get("best_checkpoint")), ("Parent checkpoint", run.get("parent_checkpoint"))]))
    if comparison:
        from comparison_view import comparison_summary
        summary = comparison_summary(rows)
        parts += ["<h2>Paired evaluation</h2>"]
        profile = comparison.get("profile") or {}
        if not isinstance(profile, dict):
            raise ValueError("The comparison contains an invalid generation profile.")
        adapter = profile.get("adapter_path")
        if run:
            base_model = run.get("model_path") or recipe.get("model_path")
            same_paths = (base_model and base_model == comparison.get("model_path") and
                          adapter and adapter == run.get("adapter_path"))
            relationship = ("The run and comparison record the same base and adapter paths. File contents at those paths can change."
                            if same_paths else "The supplied paths do not establish that this comparison evaluated this training run. Read the two records independently.")
            parts.append(f"<p>{relationship}</p>")
        suite_hash = None
        if rows and all(isinstance(row.get("prompt"), str) and isinstance(row.get("id"), str) for row in rows):
            ordered = [{key: row.get(key) for key in ("id", "prompt", "expected")} for row in rows]
            suite_hash = _digest(ordered)
        parts.append(_table([("Comparison base model", comparison.get("model_path")), ("Compared adapter", adapter),
                             ("Ordered evaluation suite SHA-256", suite_hash),
                             ("Completed pairs", f"{summary['completed_pairs']} / {summary['cases']}")]))
        for label, metric in (("Exact match","exact_trimmed"),("Contains expected text","contains")):
            paired = summary["literal_checks"][metric]["paired"]
            parts.append(_table([("Check",label),("Base passes / scored pairs", f"{paired['base_passed']} / {paired['checked_pairs']}"),
                                 ("Adapter passes / scored pairs",f"{paired['adapter_passed']} / {paired['checked_pairs']}"),
                                 ("Paired difference, percentage points",paired["delta_percentage_points"])]))
        parts += ["<h3>Comparison profile</h3><pre>", _text(profile), "</pre>",
                  "<h3>Generation metrics</h3><pre>", _text(summary["metrics"]), "</pre>"]
        parts.append('<h3>Case outcomes</h3><table width="100%" cellpadding="5" cellspacing="0"><tr><th>Case</th><th>Base</th><th>Adapter</th></tr>')
        for row in rows:
            parts.append("<tr><td>"+_text(row.get("id"))+"</td><td>"+_text((row.get("base") or {}).get("status") or "pending")+"</td><td>"+
                         _text((row.get("adapter") or {}).get("status") or "pending")+"</td></tr>")
        parts.append("</table>")
    parts.append("<h2>Sources</h2>")
    if run:
        parts.append("<p>DREN training run record. Missing fields are marked unrecorded.</p>")
    if comparison:
        parts.append("<p>DREN paired comparison. Pass counts are recomputed from the supplied case results. Literal checks use cases with expected answers. The suite fingerprint hashes the ordered list of id, prompt and expected values as UTF-8 JSON with sorted keys and no extra whitespace.</p>")
    for name, record in (("Training record", run), ("Comparison record", comparison)):
        if record:
            parts.append(_table([(name + " SHA-256 (canonical JSON)", _digest(record))]))
    parts.append("</body></html>")
    return "".join(parts)
