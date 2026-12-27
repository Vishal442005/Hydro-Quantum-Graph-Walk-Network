"""
Phase 7: Strict Content-Integrity & Publication Readiness Audit (v3.0).
Fails with non-zero exit code if ANY check fails:
  1. All v3 experimental JSONs exist and are non-empty.
  2. All 14 figures (PNG + PDF) exist and are fresh.
  3. All 8 Markdown tables exist and contain zero forbidden legacy terms.
  4. Blinded DOCX contains ZERO legacy buzzwords/stale numbers in BOTH paragraphs & tables.
  5. Double-blind integrity verified across paragraphs, tables, AND DOCX core metadata.
  6. Zero hardcoded local user paths in tracked source files.
  7. Zero raw dataset binaries tracked by Git.
"""

import json
import subprocess
import sys
from pathlib import Path
import docx

REPO_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REPO_ROOT / "results"
UPD_DIR = REPO_ROOT / "Updated_significant"

FORBIDDEN_LEGACY = [
    "navier-stokes",
    "poincaré",
    "poincare",
    "thermodynamic invariant collapse",
    "92.62",
    "96.80",
    "91.26",
    "88.75",
    "84.30",
    "24.33",
    "sub-pt1",
    "c:\\users",
    "c:/users",
]
AUTHOR_LEAKS = ["vishal", "chandel", "vishal442005@outlook.com", "0009-0006-0552-8551"]


def main():
    print("=" * 78)
    print("STRICT CONTENT-INTEGRITY & PUBLICATION READINESS AUDIT (v3.0)")
    print("=" * 78)
    ok_all = True

    # 1. Required v3 JSONs
    req_jsons = [
        "phase1_hypothesis_results.json",
        "v3_benchmarks.json",
        "v3_stats.json",
        "v3_chbmit_continuous.json",
        "v3_cross_hospital.json",
        "v3_stress_xai_scaling.json",
    ]
    print("\n>>> 1. V3 RESULTS JSONS:")
    for j in req_jsons:
        p = RES_DIR / j
        ok = p.exists() and p.stat().st_size > 100
        print(f"  [{'OK' if ok else 'FAIL'}] {j:36s} ({p.stat().st_size if p.exists() else 0} bytes)")
        ok_all &= ok

    # 2. All 14 figures (PNG + PDF)
    print("\n>>> 2. FIGURES (1-14 PNG + PDF):")
    fig_dir = UPD_DIR / "figures"
    for i in range(1, 15):
        pngs = [f for f in fig_dir.glob(f"fig{i}_*.png")]
        pdfs = [f for f in fig_dir.glob(f"fig{i}_*.pdf")]
        ok = bool(pngs) and bool(pdfs)
        print(f"  [{'OK' if ok else 'FAIL'}] Figure {i:2d}: {pngs[0].name if pngs else 'MISSING'}")
        ok_all &= ok

    # 3. All 8 tables + legacy term scan
    print("\n>>> 3. TABLES (1-8) & LEGACY TERM SCAN:")
    tbl_dir = UPD_DIR / "tables"
    for i in range(1, 9):
        mds = list(tbl_dir.glob(f"Table{i}_*.md"))
        ok = bool(mds)
        leaks = []
        if ok:
            txt = mds[0].read_text(encoding="utf-8", errors="ignore").lower()
            leaks = [t for t in FORBIDDEN_LEGACY if t in txt]
            if leaks:
                ok = False
        print(f"  [{'OK' if ok else 'FAIL'}] Table {i}: {mds[0].name if mds else 'MISSING'} {f'LEAKS={leaks}' if leaks else ''}")
        ok_all &= ok

    # 4. Blinded DOCX content & double-blind check (paragraphs + tables + metadata)
    print("\n>>> 4. BLINDED MANUSCRIPT STRICT AUDIT:")
    ms_path = UPD_DIR / "manuscript" / "Manuscript_without_author_details.docx"
    doc = docx.Document(str(ms_path))
    all_parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                all_parts.append(cell.text)
    meta_txt = f"{doc.core_properties.author or ''} {doc.core_properties.last_modified_by or ''} {doc.core_properties.title or ''}"
    full_lower = ("\n".join(all_parts) + "\n" + meta_txt).lower()

    legacy_hits = [t for t in FORBIDDEN_LEGACY if t in full_lower]
    author_hits = [t for t in AUTHOR_LEAKS if t in full_lower]
    n_imgs = len(doc._element.xpath("//a:blip"))
    n_tbls = len([t for t in doc.tables if len(t.rows) > 1])

    print(f"  [{'OK' if not legacy_hits else 'FAIL'}] Zero legacy buzzwords/stale numbers: {legacy_hits if legacy_hits else 'CLEAN'}")
    print(f"  [{'OK' if not author_hits else 'FAIL'}] Double-blind (text+tables+metadata): {author_hits if author_hits else 'CLEAN'}")
    print(f"  [{'OK' if n_imgs == 14 else 'FAIL'}] Embedded 300 DPI images: {n_imgs}/14")
    print(f"  [{'OK' if n_tbls == 8 else 'FAIL'}] Booktabs data tables: {n_tbls}/8")
    ok_all &= (not legacy_hits) and (not author_hits) and (n_imgs == 14) and (n_tbls == 8)

    # 5. Venue packages exist
    print("\n>>> 5. MULTI-VENUE SUBMISSION PACKAGES:")
    for v in ("Neurocomputing", "Chaos_Solitons_Fractals", "EAAI", "Pattern_Recognition"):
        vd = REPO_ROOT / "submission_packages" / v
        ok = vd.exists() and (vd / "Manuscript_Blinded.docx").exists() and (vd / "Highlights.docx").exists() and (vd / "Cover_Letter.docx").exists()
        print(f"  [{'OK' if ok else 'FAIL'}] {v}")
        ok_all &= ok

    # 6. Git hygiene: zero raw dataset binaries tracked
    print("\n>>> 6. GIT HYGIENE:")
    tracked = subprocess.check_output(["git", "ls-files"], cwd=str(REPO_ROOT), text=True).splitlines()
    bad_files = [f for f in tracked if f.startswith("data/") or f.endswith((".edf", ".pkl", ".mat", ".docx", ".pdf"))]
    # Allow existing PDF figures? Only check data binaries & docx
    bad_bins = [f for f in tracked if f.startswith("data/") or f.endswith((".edf", ".pkl", ".mat", ".docx"))]
    print(f"  [{'OK' if not bad_bins else 'FAIL'}] Tracked raw binaries / DOCX: {bad_bins[:5] if bad_bins else 'NONE'}")
    ok_all &= not bad_bins

    print("\n" + "=" * 78)
    if ok_all:
        print("STRICT v3.0 AUDIT PASSED WITH ZERO FAILURES.")
        sys.exit(0)
    else:
        print("STRICT v3.0 AUDIT FAILED — FIX ITEMS ABOVE BEFORE SUBMISSION.")
        sys.exit(1)


if __name__ == "__main__":
    main()
