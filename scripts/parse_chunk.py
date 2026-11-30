"""Parse DailyMed label PDFs into section-aware chunks.

Reads data/raw/*.pdf + data/raw/manifest.json and writes
data/processed/chunks.jsonl. Each chunk stays inside one label (sub)section and
carries drug, section path and page range, so answers can cite e.g.
"metformin | 5 WARNINGS AND PRECAUTIONS > 5.1 Lactic Acidosis (p. 4)".

Handles both label formats:
  * PLR format (most current Rx labels): numbered "1 INDICATIONS AND USAGE",
    "5.1 Lactic Acidosis", boxed warning, Highlights + TOC up front (skipped).
  * Old non-PLR format: unnumbered headings like "WARNINGS", "PRECAUTIONS".

Usage:
    python scripts/parse_chunk.py
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import fitz  # pip install pymupdf

# ----------------------------- config -----------------------------------------
MAX_WORDS = 250          # ~350-450 tokens: fits bge-style 512-token encoders
OVERLAP_WORDS = 40       # carried from the previous chunk within a section
MIN_CHUNK_WORDS = 5      # drop crumbs (stray table cells, page artifacts)
BOILERPLATE_FRAC = 0.5   # a line on >50% of pages is a header/footer
DROP_SECTION_PREFIXES = ("PACKAGE LABEL", "PRINCIPAL DISPLAY PANEL")
# -----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "chunks.jsonl"

PLR = {
    1: "INDICATIONS AND USAGE", 2: "DOSAGE AND ADMINISTRATION",
    3: "DOSAGE FORMS AND STRENGTHS", 4: "CONTRAINDICATIONS",
    5: "WARNINGS AND PRECAUTIONS", 6: "ADVERSE REACTIONS",
    7: "DRUG INTERACTIONS", 8: "USE IN SPECIFIC POPULATIONS",
    9: "DRUG ABUSE AND DEPENDENCE", 10: "OVERDOSAGE", 11: "DESCRIPTION",
    12: "CLINICAL PHARMACOLOGY", 13: "NONCLINICAL TOXICOLOGY",
    14: "CLINICAL STUDIES", 15: "REFERENCES",
    16: "HOW SUPPLIED/STORAGE AND HANDLING", 17: "PATIENT COUNSELING INFORMATION",
}
OLD_FORMAT = {
    "BOXED WARNING", "INDICATIONS AND USAGE", "INDICATIONS & USAGE",
    "DOSAGE AND ADMINISTRATION", "DOSAGE & ADMINISTRATION", "CONTRAINDICATIONS",
    "WARNINGS", "PRECAUTIONS", "ADVERSE REACTIONS", "DRUG INTERACTIONS",
    "OVERDOSAGE", "DESCRIPTION", "CLINICAL PHARMACOLOGY", "HOW SUPPLIED",
    "DRUG ABUSE AND DEPENDENCE", "CLINICAL STUDIES", "REFERENCES",
}
TAIL = ("MEDICATION GUIDE", "PATIENT INFORMATION", "INSTRUCTIONS FOR USE",
        "PACKAGE LABEL", "PRINCIPAL DISPLAY PANEL")

TOP_RE = re.compile(r"^(\d{1,2})\s+([A-Z][A-Z0-9 ,&/\-()]+)$")
SUB_RE = re.compile(r"^(\d{1,2})\.(\d{1,2})\s+([A-Z].{2,100})$")
BOX_RE = re.compile(r"^WARNINGS?:\s*[A-Z]")
NUM_ONLY_RE = re.compile(r"^\d{1,2}(\.\d{1,2})?$")
JUNK_LINE_RE = re.compile(r"^(page\s*)?\d+(\s*of\s*\d+)?$|^Reference ID:", re.I)
UNIT_RE = re.compile(r"^(mg|mcg|g|ml|units?|%)\b", re.I)


class State:
    def __init__(self):
        self.top_num = 0          # last PLR section number seen (monotonic)
        self.top = "PREAMBLE"
        self.sub = None


def classify(line: str, st: State) -> tuple[str, str] | None:
    """Return ("top", name) / ("sub", name) if `line` is a section heading."""
    s = line.strip()
    up = s.upper().rstrip(" :")

    if any(up.startswith(t) for t in TAIL) and s == s.upper():
        return "top", up
    if st.top_num == 0 and BOX_RE.match(s) and s == s.upper():
        return "top", "BOXED WARNING"

    m = TOP_RE.match(s)
    if m:
        n = int(m.group(1))
        if n in PLR and m.group(2).startswith(PLR[n].split()[0]) and n > st.top_num:
            return "top", f"{n} {PLR[n]}"

    m = SUB_RE.match(s)
    if m and int(m.group(1)) == st.top_num and st.top_num > 0:
        title = m.group(3).strip()
        if not UNIT_RE.match(title) and len(title.split()) <= 14:
            return "sub", f"{m.group(1)}.{m.group(2)} {title}"

    if s == s.upper() and up in OLD_FORMAT and st.top_num == 0:
        return "top", up
    return None


def page_lines(doc: fitz.Document) -> list[list[list[str]]]:
    """pages -> blocks -> cleaned lines, with headers/footers removed."""
    pages = []
    for page in doc:
        blocks = []
        for b in page.get_text("blocks", sort=True):
            if b[6] != 0:  # image block
                continue
            lines = [l.strip() for l in b[4].splitlines() if l.strip()]
            if lines:
                blocks.append(lines)
        pages.append(blocks)

    # Lines repeated on most pages = running headers/footers.
    counts = Counter()
    for blocks in pages:
        counts.update({l for bl in blocks for l in bl})
    thresh = max(3, BOILERPLATE_FRAC * len(pages))
    boiler = {l for l, c in counts.items() if c > thresh}

    cleaned = []
    for blocks in pages:
        cb = []
        for bl in blocks:
            bl = [l for l in bl if l not in boiler and not JUNK_LINE_RE.match(l)]
            if bl:
                cb.append(bl)
        cleaned.append(cb)
    return cleaned


def join_lines(lines: list[str]) -> str:
    text = "\n".join(lines)
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)   # de-hyphenate line breaks
    text = re.sub(r"\s*\n\s*", " ", text)
    # Drop label-internal cross-refs like "[see Warnings and Precautions (5.1)]":
    # the LLM copies them instead of citing our numbered sources.
    text = re.sub(r"\s*\[\s*see [^\]]*\]", "", text, flags=re.I)
    return text.strip()


def parse_sections(pdf_path: Path) -> list[dict]:
    """Return [{top, sub, paras: [(text, page_no)]}] in document order."""
    with fitz.open(pdf_path) as doc:
        pages = page_lines(doc)

    # Skip Highlights + TOC: start at the bare "FULL PRESCRIBING INFORMATION".
    has_fpi = any(l == "FULL PRESCRIBING INFORMATION"
                  for blocks in pages for bl in blocks for l in bl)
    started = not has_fpi

    st = State()
    sections = [{"top": st.top, "sub": None, "paras": []}]
    for pno, blocks in enumerate(pages, start=1):
        for bl in blocks:
            if not started:
                if "FULL PRESCRIBING INFORMATION" in bl:
                    started = True
                    bl = bl[bl.index("FULL PRESCRIBING INFORMATION") + 1:]
                    if not bl:
                        continue
                else:
                    continue

            # A heading is the first line of a block (or "5" + "WARNINGS ..." split).
            head, rest = None, bl
            cand = [(bl[0], 1)]
            if NUM_ONLY_RE.match(bl[0]) and len(bl) > 1:
                cand.insert(0, (f"{bl[0]} {bl[1]}", 2))
            for text, used in cand:
                head = classify(text, st)
                if head:
                    rest = bl[used:]
                    break

            if head:
                kind, name = head
                if kind == "top":
                    st.top, st.sub = name, None
                    m = re.match(r"^(\d{1,2}) ", name)
                    if m:
                        st.top_num = int(m.group(1))
                else:
                    st.sub = name
                sections.append({"top": st.top, "sub": st.sub, "paras": []})

            if rest:
                sections[-1]["paras"].append((join_lines(rest), pno))

    return [s for s in sections
            if s["paras"] and not s["top"].startswith(DROP_SECTION_PREFIXES)]


def chunk_paras(paras: list[tuple[str, int]]) -> list[tuple[str, int, int]]:
    """Greedy-pack paragraphs into <= MAX_WORDS windows with word overlap."""
    units = []
    for text, p in paras:  # hard-split paragraphs longer than MAX_WORDS
        w = text.split()
        for i in range(0, len(w), MAX_WORDS):
            units.append((w[i:i + MAX_WORDS], p))

    chunks, cur, pages, fresh = [], [], [], False
    for words, p in units:
        if fresh and len(cur) + len(words) > MAX_WORDS:
            chunks.append((" ".join(cur), min(pages), max(pages)))
            cur, pages, fresh = cur[-OVERLAP_WORDS:], [pages[-1]], False
        cur += words
        pages.append(p)
        fresh = True
    if fresh:
        chunks.append((" ".join(cur), min(pages), max(pages)))
    return chunks


def main() -> None:
    manifest = json.loads((RAW / "manifest.json").read_text())
    OUT.parent.mkdir(parents=True, exist_ok=True)

    n_total = 0
    with OUT.open("w") as f:
        for slug, meta in sorted(manifest.items()):
            pdf = RAW / meta["file"]
            if not pdf.exists():
                print(f"[missing] {pdf.name}")
                continue
            sections = parse_sections(pdf)
            n_chunks = 0
            for sec in sections:
                path = sec["top"] + (f" > {sec['sub']}" if sec["sub"] else "")
                for text, p0, p1 in chunk_paras(sec["paras"]):
                    if len(text.split()) < MIN_CHUNK_WORDS:
                        continue
                    rec = {
                        "chunk_id": f"{slug}-{n_chunks:04d}",
                        "drug": meta["drug"],
                        "title": meta["title"],
                        "setid": meta["setid"],
                        "source_url": meta["source_url"],
                        "section": sec["top"],
                        "subsection": sec["sub"],
                        "page_start": p0,
                        "page_end": p1,
                        "text": text,
                        # what gets embedded / BM25-indexed: context header + body
                        "embed_text": f"{meta['drug']} | {path}\n{text}",
                    }
                    f.write(json.dumps(rec) + "\n")
                    n_chunks += 1
            n_total += n_chunks
            n_top = len({s["top"] for s in sections})
            flag = "  <-- CHECK" if n_top < 5 else ""
            print(f"{slug:28s} sections={n_top:2d} chunks={n_chunks:4d}{flag}")

    print(f"\n{n_total} chunks -> {OUT}")


if __name__ == "__main__":
    main()