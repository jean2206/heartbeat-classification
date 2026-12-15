"""Partager localement le dernier onglet affiché par Streamlit."""

import hashlib
import os
import tempfile
import time
from contextlib import suppress
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_KEY = hashlib.sha256(os.fsencode(os.path.normcase(ROOT))).hexdigest()[:16]
ACTIVE_TAB = Path(tempfile.gettempdir()) / f"heartbeat-defense-{WORKSPACE_KEY}.txt"


def read_active_tab() -> str | None:
    try:
        return ACTIVE_TAB.read_text(encoding="utf-8").strip() or None
    except (OSError, UnicodeError):
        return None


def publish_active_tab(title: str):
    if read_active_tab() == title:
        return
    pending = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=ACTIVE_TAB.parent, prefix=ACTIVE_TAB.stem, delete=False,
        ) as state:
            pending = Path(state.name)
            state.write(title)
        for attempt in range(3):
            try:
                pending.replace(ACTIVE_TAB)
                return
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.01)
    except OSError:
        if pending is not None:
            with suppress(OSError):
                pending.unlink(missing_ok=True)
