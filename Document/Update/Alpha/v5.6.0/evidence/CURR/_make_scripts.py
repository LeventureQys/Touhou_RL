#!/usr/bin/env python3
"""One-off: derive this round's helper scripts from v5.5.0's by targeted text
replacement (v550 -> v560, THRESH -> CURR, thresh -> curr, before-sha)."""
from __future__ import annotations

import pathlib

SRC = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v550_th")
DST = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr")
BEFORE_OLD = "ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b"
BEFORE_NEW = "cf8d38a42ecff34b9c734dc7d3ef359b57e6998a876fde299e8c164c212342fa"


def sub(text: str, pairs) -> str:
    for old, new in pairs:
        text = text.replace(old, new)
    return text


COMMON = [
    (".tmp_v550_th", ".tmp_v560_curr"),
    ("v5.5.0 THRESH-001", "v5.6.0 CURR-001"),
    ("v5.5.0 THRESH", "v5.6.0 CURR"),
    ("v550-thresh", "v560-curr"),
    ("v550-ab", "v560-ab"),
]

# ---- audit_audio_self.py -------------------------------------------------
text = sub((SRC / "audit_audio_self.py").read_text(encoding="utf-8"), COMMON)
text = text.replace(
    '''    REPO / "Document" / "Update" / "Alpha" / "v5.3.0" / "evidence" / "T20" /
    "audio_cfg_audit_self.json",
]''',
    '''    REPO / "Document" / "Update" / "Alpha" / "v5.3.0" / "evidence" / "T20" /
    "audio_cfg_audit_self.json",
    REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / "evidence" / "THRESH" /
    "audio_cfg_audit_self.json",
]''')
(DST / "audit_audio_self.py").write_text(text, encoding="utf-8")

# ---- preflight.py --------------------------------------------------------
text = sub((SRC / "preflight.py").read_text(encoding="utf-8"), COMMON + [
    ("PREREGISTRATION_THRESH_001.md", "PREREGISTRATION_CURR_001.md"),
    ('"v5.5.0" / \\\n    "PREREGISTRATION_THRESH_001.md"',
     '"v5.6.0" / \\\n    "PREREGISTRATION_CURR_001.md"'),
    ("THRESH_", "CURR_"),
    ('"thresh_constants"', '"curr_constants"'),
    ("--learner thresh", "--learner curr"),
    (BEFORE_OLD, BEFORE_NEW),
])
text = text.replace(
    'REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / \\\n    "PREREGISTRATION_CURR_001.md"',
    'REPO / "Document" / "Update" / "Alpha" / "v5.6.0" / \\\n    "PREREGISTRATION_CURR_001.md"')
(DST / "preflight.py").write_text(text, encoding="utf-8")

# ---- compare_ab.py -------------------------------------------------------
text = sub((SRC / "compare_ab.py").read_text(encoding="utf-8"), COMMON + [
    ('LEARNERS = ("frozen", "repair", "terminal")',
     'LEARNERS = ("frozen", "repair", "terminal", "thresh")'),
    (BEFORE_OLD, BEFORE_NEW),
    ("--learner thresh", "--learner curr"),
    ("`frozen`, `repair` and `terminal` are record-for-record",
     "`frozen`, `repair`, `terminal` and `thresh` are record-for-record"),
    ("the frozen, repair or\n                       terminal path",
     "the frozen, repair,\n                       terminal or thresh path"),
    ("six JSONLs", "eight JSONLs"),
])
(DST / "compare_ab.py").write_text(text, encoding="utf-8")
print("wrote audit_audio_self.py, preflight.py, compare_ab.py")
