# SPDX-License-Identifier: GPL-3.0-only
"""Choice labels are plain data. They are never interpreted as links or commands."""

OPTION_SCHEMA = {"type": "array", "maxItems": 5,
                 "items": {"type": "string", "minLength": 1, "maxLength": 120}}


def question_text(question, choices):
    """Keep ordered labels with a question so a typed ordinal has a referent."""
    return question + "".join(f"\n{index}. {label}" for index, label in enumerate(choices, 1))


def clarification_text(entry):
    return question_text(entry["question"], entry.get("options", ()))


def validate_options(value):
    if not isinstance(value, list) or len(value) > 5:
        raise ValueError("Offer at most five choices.")
    labels = []
    for item in value:
        if (not isinstance(item, str) or not 0 < len(item.strip()) <= 120
                or not item.isprintable()):
            raise ValueError("Use a short, single-line answer for each choice.")
        labels.append(item.strip())
    if len({item.casefold() for item in labels}) != len(labels):
        raise ValueError("Offer distinct choices.")
    return labels
