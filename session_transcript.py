# SPDX-License-Identifier: GPL-3.0-only
"""Explicit, per-chat text autosave. No model, tool, or shared-memory access."""
import json
import os
from uuid import uuid4
from PySide6.QtCore import QObject, QTimer
from runtime_paths import state_dir
from workspace_data import write_utf8_atomic

class LocalTranscript(QObject):
    def __init__(self, chat):
        super().__init__(chat)
        self.chat, self.paths = chat, {}
        self.key, self.enabled, self.error = None, False, ""
        self.timer = QTimer(self, singleShot=True, interval=650)
        self.timer.timeout.connect(self.flush)

    @property
    def path(self):
        return self.paths.get(self.key)

    def switch(self, handle=None):
        self.timer.stop()
        self.key, self.enabled, self.error = None, False, ""
        if isinstance(handle,tuple) and len(handle)==2 and handle[0] in self.paths:
            self.key,self.enabled=handle

    def start(self):
        if not self.chat.private_route_ok() or self.chat.external_session:
            raise ValueError("Choose an on-device model before keeping a local transcript.")
        if not self.path or not self.path.is_file():
            folder=state_dir()/"session-text"
            if folder.is_symlink():
                raise ValueError("The private transcript folder must not be a symbolic link.")
            folder.mkdir(parents=True,mode=0o700,exist_ok=True)
            if os.name=="posix" and (folder.stat().st_uid!=os.getuid() or folder.stat().st_mode & 0o077):
                raise ValueError("The transcript folder must be private to your account (mode 0700).")
            self.key=uuid4().hex
            path=folder/(self.key+".json")
            os.close(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600))
            self.paths[self.key]=path
        self.enabled=True
        self.flush()
        if self.error:
            raise ValueError(self.error)

    def stop(self):
        self.flush()
        self.enabled=False
        self.timer.stop()

    def remove(self):
        self.timer.stop()
        self.enabled=False
        if self.path:
            self.path.unlink(missing_ok=True)
            self.paths.pop(self.key,None)
        self.switch()

    def schedule(self):
        if self.enabled:self.timer.start()

    def flush(self):
        self.timer.stop()
        if not self.enabled:return
        page=self.chat
        try:
            if not self.path or self.path.is_symlink() or self.path.parent.is_symlink() or not self.path.is_file():
                raise ValueError("The local transcript moved or was removed. Automatic saving stopped.")
            turns=[{k:t[k] for k in ("user","assistant","label","history","error","tokens_per_second") if k in t} for t in page.turns]
            if page.pending:
                turns.append(dict(user=page.pending.get("prompt",""),assistant=page.partial or "",
                                  label="In progress",history=False))
            snapshot=dict(format="dren-chat-session",version=1,model_path=page.model_identity(),
                          messages=[{"role":m["role"],"content":m["content"]} for m in page.messages],
                          turns=turns,draft=page.prompt.toPlainText(),auto_recall=page.auto_recall)
            write_utf8_atomic(self.path,json.dumps(snapshot,ensure_ascii=False,indent=1))
            self.error=""
        except (OSError,ValueError) as exc:
            self.enabled=False
            self.error=str(exc)
            page.status.setText("Local transcript could not be saved. "+str(exc))

