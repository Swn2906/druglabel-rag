"""Download DailyMed prescription drug-label PDFs.

For each drug name in data/drugs.txt, query the DailyMed v2 API for the most
recent *Human Prescription Drug Label* SPL, then download its PDF rendering.
Writes data/raw/<slug>.pdf and data/raw/manifest.json (provenance for citations).

Usage:
    python scripts/download_labels.py [--limit 40]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import requests
from tqdm import tqdm

API = "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json"
PDF_URL = "https://dailymed.nlm.nih.gov/dailymed/downloadpdffile.cfm?setId={setid}"
LABEL_URL = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={setid}"
RX_DOCTYPE = "34391-3"  # LOINC code: Human Prescription Drug Label

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
session = requests.Session()
session.headers["User-Agent"] = "druglabel-rag/0.1 (research project)"


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def find_spl(drug: str) -> dict | None:
    """Return the most recently published Rx SPL for a drug name, or None."""
    params = {"drug_name": drug, "doctype": RX_DOCTYPE, "pagesize": 20}
    r = session.get(API, params=params, timeout=30)
    r.raise_for_status()
    hits = r.json().get("data", [])
    if not hits:
        return None
    # Prefer labels whose title starts with the drug name (skips combo products
    # like "LOSARTAN POTASSIUM AND HYDROCHLOROTHIAZIDE" when searching losartan).
    first_word = drug.split()[0].upper()
    single = [h for h in hits if " AND " not in h["title"].upper()
              and h["title"].upper().lstrip().startswith(first_word)]
    pool = single or hits
    return max(pool, key=lambda h: time.strptime(h["published_date"], "%b %d, %Y"))


def download_pdf(setid: str, dest: Path) -> int:
    r = session.get(PDF_URL.format(setid=setid), timeout=120)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError("response is not a PDF")
    dest.write_bytes(r.content)
    return len(r.content)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="max drugs to fetch")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    drugs = [l.strip() for l in (ROOT / "data" / "drugs.txt").read_text().splitlines()
             if l.strip() and not l.startswith("#")][: args.limit]

    manifest_path = RAW / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for drug in tqdm(drugs, desc="labels"):
        slug = slugify(drug)
        pdf = RAW / f"{slug}.pdf"
        if pdf.exists() and slug in manifest:
            continue
        try:
            spl = find_spl(drug)
            if spl is None:
                tqdm.write(f"[skip] {drug}: no Rx label found")
                continue
            size = download_pdf(spl["setid"], pdf)
            manifest[slug] = {
                "drug": drug,
                "title": spl["title"],
                "setid": spl["setid"],
                "spl_version": spl.get("spl_version"),
                "published_date": spl["published_date"],
                "source_url": LABEL_URL.format(setid=spl["setid"]),
                "file": pdf.name,
                "bytes": size,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2))
        except Exception as e:  # keep going; report at the end
            tqdm.write(f"[fail] {drug}: {e}")
        time.sleep(0.5)  # be polite to the NLM servers

    print(f"\n{len(manifest)} labels in {RAW}")


if __name__ == "__main__":
    main()
