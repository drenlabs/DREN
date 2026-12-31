# SPDX-License-Identifier: GPL-3.0-only
"""Shared presentation levels used by DREN's desktop workspaces."""
DETAIL_KEY = "interface/detailLevel"
DETAIL_LEVELS = (("very-basic", "Very basic"), ("guided", "Guided"),
                 ("advanced", "Advanced"), ("super-deep", "Super deep"))
_LEVEL_IDS = tuple(token for token, _ in DETAIL_LEVELS)


def detail_index(level):
    return _LEVEL_IDS.index(level) if level in _LEVEL_IDS else 0


def stored_detail(settings):
    return _LEVEL_IDS[detail_index(settings.value(DETAIL_KEY, "very-basic", type=str))]


def show_detail_tabs(tabs, thresholds, level):
    """Keep the open document or ongoing activity visible when simplifying its tab bar."""
    index = detail_index(level)
    current = tabs.currentIndex()
    if current >= 0 and not tabs.isTabVisible(current):
        tabs.setTabVisible(current, True)
    for tab, minimum in enumerate(thresholds):
        visible = index >= minimum or tab == current
        if tabs.isTabVisible(tab) != visible:
            tabs.setTabVisible(tab, visible)
