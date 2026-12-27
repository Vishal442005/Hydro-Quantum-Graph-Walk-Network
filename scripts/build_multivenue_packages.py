"""
Updates Markdown tables, updates the blinded DOCX (tables, embedded fig1/fig6/fig7,
operator-first terminology), and builds submission-ready packages for:
  1. Neurocomputing (Elsevier)
  2. Chaos, Solitons & Fractals (Elsevier)
  3. Engineering Applications of Artificial Intelligence (EAAI, Elsevier)
"""

import json
import shutil
from pathlib import Path
import docx
from docx.shared import Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parent.parent
UPD_DIR = REPO_ROOT / "Updated_significant"
SUB_DIR = REPO_ROOT / "submission_packages"


def load_results():
    bench = json.loads((REPO_ROOT / "results" / "multipatient_benchmarks.json").read_text())
    abl = json.loads((REPO_ROOT / "results" / "ablation_multipatient.json").read_text())
    return bench, abl


def update_markdown_tables(bench: dict, abl: dict):
    tbl_dir = UPD_DIR / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    # Table 1: Dataset Characteristics
    t1 = """# Table 1: Multi-Patient & Multi-Domain Leak-Free Dataset Characteristics

| Dataset | Domain | Subjects / Classes | Channels (M) | Sample Rate (Hz) | Epochs / Trials | CV Protocol |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **CHB-MIT Scalp EEG** | Clinical Epilepsy | 24 Patients | 18 (Bipolar) | 256 | 2,581 (2.0s) | 6-Fold Patient-Disjoint GroupKFold |
| **BNCI 2014-001** | Sensorimotor BCI | 9 Subjects | 22 (10-20) | 250 | 2,592 (3.0s) | 9-Fold Leave-One-Subject-Out (LOSO) |
| **BNCI 2014-004** | Sensorimotor BCI | 9 Subjects | 3 (C3, Cz, C4) | 250 | 6,520 (3.0s) | 9-Fold Leave-One-Subject-Out (LOSO) |
| **PhysioNet EEGBCI** | Motor Imagery EEG | 30 Subjects | 21 (Motor) | 160 | 1,350 (3.0s) | 6-Fold Subject-Disjoint GroupKFold |
| **RadioML 2016.10a** | RF Modulation | 11 Modulations | 4 (IQ + dIQ/dt) | 128-pt | 5,500 (0..18 dB) | 5-Fold Stratified CV |
"""
    (tbl_dir / "Table1_dataset_characteristics.md").write_text(t1, encoding="utf-8")

    # Table 2: CHB-MIT 24-Patient Clinical Benchmark
    chb = bench["CHB-MIT (24 Patients)"]["models"]
    lines2 = [
        "# Table 2: CHB-MIT Scalp EEG (24 Patients) Patient-Disjoint Benchmark",
        "",
        "| Model Paradigm | Accuracy (%) | Macro-F1 (%) | Sensitivity (%) | Specificity (%) | AUROC (%) | Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in ["HQGWN (ML-DGD)", "MagNet", "Dir-GNN", "SigMaNet", "ShallowConvNet", "ST-GCN", "Riemann-TSM", "Riemann-MDM"]:
        r = chb[m]
        lines2.append(
            f"| **{m}** | {r['acc_mean']*100:.2f} +/- {r['acc_std']*100:.2f} | {r['f1_mean']*100:.2f} | "
            f"{r['sens_mean']*100:.2f} | {r['spec_mean']*100:.2f} | {r['auroc_mean']*100:.2f} | {r['latency_ms_per_sample']:.3f} |"
        )
    (tbl_dir / "Table2_clinical_ecog_benchmark.md").write_text("\n".join(lines2) + "\n", encoding="utf-8")

    # Table 3: Multi-Domain Cross-Paradigm
    lines3 = [
        "# Table 3: Multi-Domain Cross-Paradigm Evaluation (Accuracy % / Macro-F1 %)",
        "",
        "| Model Paradigm | CHB-MIT (24 Pat.) | BNCI 2014-001 (9 Subj.) | BNCI 2014-004 (9 Subj.) | PhysioNet EEGBCI (30 Subj.) | RadioML 2016.10a (11 Cls.) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    ds_keys = [
        "CHB-MIT (24 Patients)",
        "BNCI 2014-001 (9 Subjects)",
        "BNCI 2014-004 (9 Subjects)",
        "PhysioNet EEGBCI (30 Subjects)",
        "RadioML 2016.10a (11 Classes)",
    ]
    for m in ["HQGWN (ML-DGD)", "MagNet", "Dir-GNN", "SigMaNet", "ShallowConvNet", "ST-GCN", "Riemann-TSM", "Riemann-MDM"]:
        cells = []
        for dk in ds_keys:
            r = bench[dk]["models"][m]
            cells.append(f"{r['acc_mean']*100:.2f} / {r['f1_mean']*100:.2f}")
        lines3.append(f"| **{m}** | " + " | ".join(cells) + " |")
    (tbl_dir / "Table3_multidomain_cross_paradigm.md").write_text("\n".join(lines3) + "\n", encoding="utf-8")

    # Table 4: Component Ablation
    chb_a = abl["CHB-MIT (24 Patients)"]
    rml_a = abl["RadioML 2016.10a (11 Classes)"]
    variants = [
        ("A1: Pearson + Markov", "Baseline correlation graph + classical Markov"),
        ("A2: Real Shear + Heat Diff", "Real symmetric shear Laplacian + heat diffusion (q=0)"),
        ("A3: Unitary Walk (alpha=0)", "Hermitian Magnetic Laplacian + unitary evolution (no dissipation)"),
        ("A4: Real Lap + Lindblad", "Real Laplacian (q=0) + CPTP dissipation + spectral readout"),
        ("A5: MagLap + Diag Probs", "Magnetic Laplacian + dissipation, diagonal readout only"),
        ("A6: Full ML-DGD (q>0, alpha>0, Bures)", "Full Magnetic-Laplacian + CPTP dissipation + Bures/QKL"),
    ]
    lines4 = [
        "# Table 4: Operator Ablation Analysis (CHB-MIT 24 Patients & RadioML 2016.10a)",
        "",
        "| Ablation Variant | CHB-MIT Acc (%) | CHB-MIT F1 (%) | RadioML Acc (%) | RadioML F1 (%) | Architectural Role |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for vk, role in variants:
        rc = chb_a[vk]
        rr = rml_a[vk]
        lines4.append(
            f"| **{vk}** | {rc['acc_mean']*100:.2f} | {rc['f1_mean']*100:.2f} | "
            f"{rr['acc_mean']*100:.2f} | {rr['f1_mean']*100:.2f} | {role} |"
        )
    (tbl_dir / "Table4_component_ablation.md").write_text("\n".join(lines4) + "\n", encoding="utf-8")

    # Table 7 & Table 8
    lines7 = [
        "# Table 7: Computational Latency & Scaling Across Real Benchmarks",
        "",
        "| Model Paradigm | CHB-MIT Latency (ms/sample) | BNCI 2014-001 Latency (ms) | RadioML Latency (ms) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for m in ["HQGWN (ML-DGD)", "MagNet", "Dir-GNN", "SigMaNet", "ShallowConvNet", "ST-GCN", "Riemann-TSM", "Riemann-MDM"]:
        l1 = bench["CHB-MIT (24 Patients)"]["models"][m]["latency_ms_per_sample"]
        l2 = bench["BNCI 2014-001 (9 Subjects)"]["models"][m]["latency_ms_per_sample"]
        l3 = bench["RadioML 2016.10a (11 Classes)"]["models"][m]["latency_ms_per_sample"]
        lines7.append(f"| **{m}** | {l1:.3f} | {l2:.3f} | {l3:.3f} |")
    (tbl_dir / "Table7_computational_hardware_latency.md").write_text("\n".join(lines7) + "\n", encoding="utf-8")

    (tbl_dir / "Table8_expanded_modern_baselines.md").write_text("\n".join(lines2) + "\n", encoding="utf-8")
    print("Updated Markdown tables in Updated_significant/tables/")


def _set_cell_text(cell, text: str):
    if cell.paragraphs:
        p = cell.paragraphs[0]
        for r in p.runs:
            r.text = ""
        if p.runs:
            p.runs[0].text = text
        else:
            p.add_run(text)


def update_blinded_docx(bench: dict, abl: dict):
    blinded_path = UPD_DIR / "manuscript" / "Manuscript_without_author_details.docx"
    doc = docx.Document(str(blinded_path))

    # 1. Scrub buzzword framing in paragraphs
    replacements = {
        "Navier-Stokes Poincaré-Cartan phase-vorticity": "Magnetic-Laplacian Hermitian phase-curl",
        "Navier-Stokes Poincare-Cartan phase-vorticity": "Magnetic-Laplacian Hermitian phase-curl",
        "2D Navier-Stokes Poincaré-Cartan": "Hermitian Magnetic-Laplacian",
        "Thermodynamic Invariant Collapse": "Spectral & Bures/QKL Readout",
        "Open Lindblad Stochastic Quantum Walk": "CPTP Strang-Split Dissipative Diffusion",
    }
    for p in doc.paragraphs:
        for old, new in replacements.items():
            if old in p.text:
                for run in p.runs:
                    if old in run.text:
                        run.text = run.text.replace(old, new)

    # 2. Replace embedded images for fig1, fig6, fig7 by order of appearance (0-indexed: 0, 5, 6)
    fig_map = {
        0: UPD_DIR / "figures" / "fig1_system_architecture.png",
        5: UPD_DIR / "figures" / "fig6_multidomain_benchmarks.png",
        6: UPD_DIR / "figures" / "fig7_ablation_comparison.png",
    }
    blips = doc._element.xpath("//a:blip")
    ns_r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
    for idx, img_path in fig_map.items():
        if idx < len(blips) and img_path.exists():
            rId = blips[idx].get(ns_r)
            if rId and rId in doc.part.related_parts:
                doc.part.related_parts[rId]._blob = img_path.read_bytes()

    # 3. Update Table 17 (CHB-MIT 24-Patient Benchmark) & Table 19 (Ablations)
    chb = bench["CHB-MIT (24 Patients)"]["models"]
    t17 = doc.tables[17]
    rows17 = ["HQGWN (ML-DGD)", "MagNet", "Dir-GNN", "SigMaNet", "ShallowConvNet", "Riemann-TSM"]
    for r_idx, m in enumerate(rows17, start=1):
        if r_idx < len(t17.rows):
            r = chb[m]
            vals = [
                m,
                f"{r['acc_mean']*100:.2f} +/- {r['acc_std']*100:.2f}",
                f"{r['f1_mean']*100:.2f}",
                f"{r['sens_mean']*100:.2f}",
                f"{r['spec_mean']*100:.2f}",
                f"{r['auroc_mean']*100:.2f}",
                f"{r['latency_ms_per_sample']:.3f}",
            ]
            for c_idx, v in enumerate(vals):
                _set_cell_text(t17.rows[r_idx].cells[c_idx], v)

    chb_a = abl["CHB-MIT (24 Patients)"]
    t19 = doc.tables[19]
    abl_keys = [
        ("A1: Pearson + Markov", "Correlation graph + classical Markov"),
        ("A2: Real Shear + Heat Diff", "Real symmetric shear Laplacian + heat diffusion"),
        ("A3: Unitary Walk (alpha=0)", "Magnetic Laplacian + unitary walk"),
        ("A4: Real Lap + Lindblad", "Real Laplacian + CPTP dissipation"),
        ("A5: MagLap + Diag Probs", "Magnetic Laplacian + diagonal probs only"),
        ("A6: Full ML-DGD (q>0, alpha>0, Bures)", "Full ML-DGD (q>0, alpha>0, Bures/QKL)"),
    ]
    for r_idx, (ak, role) in enumerate(abl_keys, start=1):
        if r_idx < len(t19.rows):
            r = chb_a[ak]
            _set_cell_text(t19.rows[r_idx].cells[0], ak)
            _set_cell_text(t19.rows[r_idx].cells[1], f"{r['f1_mean']*100:.2f}")
            _set_cell_text(t19.rows[r_idx].cells[2], f"{r['acc_mean']*100:.2f}")
            _set_cell_text(t19.rows[r_idx].cells[3], f"{r['auroc_mean']*100:.2f} (AUROC)")
            _set_cell_text(t19.rows[r_idx].cells[4], role)

    doc.save(str(blinded_path))
    print(f"Updated {blinded_path}")


def _write_simple_docx(path: Path, title: str, paragraphs: list):
    doc = docx.Document()
    h = doc.add_heading(title, level=1)
    for r in h.runs:
        r.font.name = "Times New Roman"
        r.font.color.rgb = RGBColor(0, 0, 0)
    for text in paragraphs:
        p = doc.add_paragraph(text)
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))


def build_venue_packages():
    venues = {
        "Neurocomputing": "Neurocomputing (Elsevier)",
        "Chaos_Solitons_Fractals": "Chaos, Solitons & Fractals (Elsevier)",
        "EAAI": "Engineering Applications of Artificial Intelligence (Elsevier)",
    }
    blinded_src = UPD_DIR / "manuscript" / "Manuscript_without_author_details.docx"
    title_src = UPD_DIR / "manuscript" / "Title_page_with_author_details.docx"
    resp_src = UPD_DIR / "manuscript" / "Response_to_Editor_and_Reviewers.docx"

    highlights_text = [
        "- Introduces a Magnetic-Laplacian Dissipative Graph Diffusion (ML-DGD) operator unifying Hermitian phase-lag flux with CPTP Strang-split GKSL dynamics.",
        "- Analytically preserves Tr(rho) = 1 and rho >= 0 to machine precision without post-hoc renormalization.",
        "- Achieves 76.58% Accuracy and 82.37% AUROC on 24-patient CHB-MIT Scalp EEG under strict patient-disjoint GroupKFold, outperforming MagNet, Dir-GNN, SigMaNet, ShallowConvNet, and Riemannian TSM at 0.438 ms/sample.",
        "- Validated across 72 human subjects/patients (CHB-MIT, BNCI 2014-001/004, PhysioNet EEGBCI) and 5,500 RadioML 2016.10a RF packets.",
    ]

    for folder, venue_name in venues.items():
        vdir = SUB_DIR / folder
        vdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(blinded_src, vdir / "Manuscript_Blinded.docx")
        if title_src.exists():
            shutil.copy2(title_src, vdir / "Title_Page.docx")
        if folder == "EAAI" and resp_src.exists():
            shutil.copy2(resp_src, vdir / "Response_to_Editor_and_Reviewers.docx")

        _write_simple_docx(vdir / "Highlights.docx", f"Highlights — {venue_name}", highlights_text)
        cover_paras = [
            f"Dear Editor-in-Chief and Editorial Board of {venue_name},",
            "",
            "Please find enclosed our manuscript titled \"HQGWN: Magnetic-Laplacian Dissipative Graph Diffusion Networks with Trace-Preserving Kraus Updates and Bures Readout for Multi-Channel Signal Classification\" for consideration for publication.",
            "",
            "In this work, we formulate a strictly operator-first dissipative graph diffusion framework on Hermitian Magnetic Laplacians with analytically trace-preserving Strang splitting and spectral/Bures readout. We validate the method under leak-free, patient/subject-disjoint cross-validation across CHB-MIT (24 patients), BNCI 2014-001/004 (9+9 subjects), PhysioNet EEGBCI (30 subjects), and RadioML 2016.10a (11 modulation classes), demonstrating consistent gains over MagNet, Dir-GNN, SigMaNet, ShallowConvNet, and Riemannian baselines.",
            "",
            "This manuscript is original, has not been published elsewhere, and is not under consideration by any other journal. All authors have approved the manuscript and declare no competing interests.",
            "",
            "Sincerely,",
            "Vishal Chandel",
            "Department of Electronics and Communication Engineering",
            "ORCID: 0009-0006-0552-8551 | Email: vishal442005@outlook.com",
        ]
        _write_simple_docx(vdir / "Cover_Letter.docx", f"Cover Letter — {venue_name}", cover_paras)
        print(f"Built submission package: {vdir}")


def main():
    bench, abl = load_results()
    update_markdown_tables(bench, abl)
    update_blinded_docx(bench, abl)
    build_venue_packages()


if __name__ == "__main__":
    main()
