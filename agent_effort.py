# SPDX-License-Identifier: GPL-3.0-only
"""Authorize one public query from the current message in either composer."""
import re
import unicodedata

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QLabel, QLineEdit, QHBoxLayout, QPushButton
from access_catalog import AUTO_RESEARCH
from popup_widgets import GlassDialog
from search_tools import requested_web_query


def eligible(text):
    from swarm_engine import _is_social_message, requests_local_command
    if not isinstance(text, str) or not text.strip():
        return False
    text = text.strip()
    if _is_social_message(text) or requests_local_command(text):
        return False
    # Verification can be internal. Avoid sending self-contained transformations or arithmetic to search.
    if not requested_web_query(text) and not re.search(r"\b(?:web|research|sources?|citations?|latest|online|today)\b", text, re.I):
        if (re.fullmatch(r"(?i)(?:(?:what is|calculate|compute|solve)\s+)?[\s()0-9,+*/=.^−%-]+[?!]?",text)
                or re.match(r"(?i)^(?:please\s+)?(?:rewrite|rephrase|translate|proofread|paraphrase|format|convert to json)\b",text)
                or re.search(r"(?i)\b(?:we (?:chose|agreed|decided)|previous message|our conversation|did I (?:say|ask))\b",text)):
            return False
    # Don't prefill a private location, a URL (possibly a signed link), code
    # block, pasted credentials, or an instruction to use an existing tab.
    return not re.search(
        r"(?i)(?:https?://|file:|localhost\b|(?:^|\s)(?:/|~/|[a-z]:\\)|"
        r"\S+@\S+|(?:password|api[_ -]?key|secret|bearer|token)\s*[:=]|"
        r"\b(?:my|this|the current) (?:machine|laptop|computer|files?|desktop|terminal|tabs?|document|screen|browser)\b|"
        r"^\s*(?:open|read|edit|delete|show|run|execute) (?:my |the |this )?(?:tab|file|command|folder|directory)\b|"
        r"^(?:yes|no|ok(?:ay)?|continue|again|retry|try again|go on|go for it|thanks?|thank you)[.! ]*$|"
        r"\b(?:do not|don't|never) (?:browse|search|use (?:the )?(?:web|internet))\b|\x60{3})", text)


def research_permission(level, grants, *, separate_papers):
    """None means no Full access. An empty grant set explicitly denies search."""
    if grants is None:
        return "review"
    if "search_web" not in grants or (level == "max" and separate_papers and "search_papers" not in grants):
        return "blocked"
    return "automatic" if AUTO_RESEARCH in grants else "review"


def _proposed_query(text):
    query = (requested_web_query(text) or text).strip()
    if (len(query) > 400 or len(query.splitlines()) != 1
            or any(unicodedata.category(c).startswith("C") for c in query)):
        return ""
    return query


def query_for_turn(parent, text, level, destination, permission, **review_options):
    if level not in ("high", "max") or not eligible(text):
        return None
    if permission == "review":
        return review_query(parent, text, level, destination, **review_options)
    if permission != "automatic":
        raise ValueError("Enable the required search tools in Full access or choose Standard agent effort.")
    query = _proposed_query(text)
    if not query:
        raise ValueError("For automatic research, enter one line up to 400 characters or use Standard agent effort.")
    return query


def review_query(parent, text, level, destination, *, local_turn=None, context_ceiling=None):
    """Only an approved opt-in may increase this local turn's disposable reply budget."""
    if level not in ("high", "max") or not eligible(text):
        return None
    dialog = GlassDialog(parent)
    dialog.setObjectName("ResearchReview")
    dialog.setWindowTitle("Review public search")
    dialog.setMinimumWidth(360)
    dialog.resize(468, 250)
    body = dialog.backdrop_layout()
    body.setContentsMargins(22, 18, 22, 18)
    body.setSpacing(12)
    def line(value, style):
        label = QLabel()
        label.setObjectName(style)
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        label.setText(value)
        body.addWidget(label)
    maximum = level == "max"
    line("Check the web and research papers" if maximum else "Check the web", "SectionTitle")
    targets = "Mwmbl and Crossref" if maximum else "Mwmbl"
    line(f"Only the query below goes to {targets}. DREN will open up to {4 if maximum else 2} public pages "
         f"and share excerpts with {destination or 'the selected model'}.", "Muted")
    entry = QLineEdit()
    entry.setAccessibleName("Public search query")
    entry.setMaxLength(400)
    entry.setPlaceholderText("Enter a short public query")
    entry.setText(_proposed_query(text))
    body.addWidget(entry)
    line("Leave out personal details. This search cannot run commands or open local files.", "SmallMuted")
    extra = None
    if local_turn:
        current = local_turn["max_new_tokens"]
        context = local_turn["context"]
        window = max(context, min(context_ceiling or context, 8192))
        suggested = min(4096, window // 2)
        if current < suggested and suggested >= 1024:
            extra = QCheckBox(f"Allow up to {suggested:,} tokens for this reply")
            extra.setObjectName("ResearchReplyAllowance")
            body.addWidget(extra)
            note = f"Thinking and the answer share your {current:,} tokens."
            if window > context:
                note += f" A {window:,}-token context uses more memory and may take longer."
            else:
                note += " A longer reply may take more time."
            line(note, "SmallMuted")
            dialog.resize(dialog.width(), 354)
    buttons = QHBoxLayout()
    buttons.addStretch()
    back, send = QPushButton("Cancel"), QPushButton("Start research")
    send.setObjectName("Primary")
    for button in (back, send):
        buttons.addWidget(button)
    send.setDefault(True)
    send.setEnabled(bool(entry.text().strip()))
    entry.textChanged.connect(lambda value: send.setEnabled(bool(value.strip())))
    send.clicked.connect(dialog.accept)
    back.clicked.connect(dialog.reject)
    body.addLayout(buttons)
    entry.setFocus()
    entry.selectAll()
    try:
        if dialog.exec() != QDialog.Accepted or not entry.text().strip():
            return None
        if extra is not None and extra.isChecked():
            local_turn.update(max_new_tokens=suggested, context=window)
        return entry.text().strip()
    finally:
        dialog.deleteLater()
