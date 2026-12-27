"""Extract the reviewer/editor comments (red text) directly from the manuscript .docx.

The comments are not typed into the code: they are read from the document, so
the report always quotes the reviewer verbatim. Works on .docx files whose
package lacks docProps (python-docx refuses those) by parsing word/document.xml.
"""
from __future__ import annotations

import re
import zipfile

from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _is_red(run, min_r=150, max_gb=100) -> bool:
    c = run.find(f"{W}rPr/{W}color")
    if c is None:
        return False
    v = c.get(W + "val", "")
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", v):
        return False
    r, g, b = int(v[:2], 16), int(v[2:4], 16), int(v[4:], 16)
    return r >= min_r and g <= max_gb and b <= max_gb


def extract(docx_path) -> list[dict]:
    root = etree.fromstring(zipfile.ZipFile(docx_path).read("word/document.xml"))
    body = root.find(W + "body")
    out, section, prev_text = [], "", ""
    for p in body.iter(W + "p"):
        runs = list(p.iter(W + "r"))
        text = "".join(t.text or "" for r in runs for t in r.iter(W + "t")).strip()
        red = "".join(t.text or "" for r in runs if _is_red(r) for t in r.iter(W + "t")).strip()
        if not text:
            continue
        looks_heading = (len(text) < 70 and not red and not text.endswith(".") and text[0] not in "[(0123456789"
                         and not re.match(r"^(Figure|Table|Supplementary)\b", text))
        if looks_heading:
            section = text.rstrip(":").title() if text.isupper() else text.rstrip(":")
        if red:
            out.append({"n": len(out) + 1, "section": section, "text": red.strip("[] ")})
        prev_text = text
    return out
