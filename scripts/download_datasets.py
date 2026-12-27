"""
Portable Dataset Downloader (<= 10 GB Budget)
Downloads:
  1. CHB-MIT Scalp EEG (all 24 patients: seizure EDFs + 1-2 interictal EDFs/patient, ~3.5-4.2 GB)
  2. Siena Scalp EEG (all 14 patients: seizure EDFs + summary files, ~2.0-2.5 GB)
  3. PhysioNet EEGBCI Motor Imagery (30 subjects, runs 4, 8, 12, ~0.4-0.8 GB)
  4. RadioML 2016.10a (RML2016.10a_dict.pkl, ~0.60 GB)

Usage:
  python scripts/download_datasets.py [--data-dir PATH] [--budget-gb 10.0]
"""

import os
import sys
import argparse
import re
from pathlib import Path
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def download_file(url: str, dest: Path, timeout: int = 30) -> int:
    """Downloads url to dest with skip if already complete and socket read-timeout. Returns size in bytes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(2):
        try:
            with requests.get(url, stream=True, timeout=(15, timeout)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dest)
            return dest.stat().st_size
        except Exception as e:
            if attempt == 1:
                raise e
    return 0


def fetch_chbmit_manifest(base_url: str, max_seiz_per_patient: int = 2, max_interictal_per_patient: int = 1):
    """Selects seizure EDFs + matched interictal EDFs + summary files for all 24 patients."""
    r_seiz = requests.get(f"{base_url}/RECORDS-WITH-SEIZURES", timeout=30)
    r_seiz.raise_for_status()
    seiz_files = [line.strip() for line in r_seiz.text.splitlines() if line.strip()]

    r_all = requests.get(f"{base_url}/RECORDS", timeout=30)
    r_all.raise_for_status()
    all_files = [line.strip() for line in r_all.text.splitlines() if line.strip()]

    seiz_set = set(seiz_files)
    patients = sorted({f.split("/")[0] for f in all_files if "/" in f})

    selected = []
    for pat in patients:
        selected.append(f"{pat}/{pat}-summary.txt")
        pat_seiz = [f for f in seiz_files if f.startswith(f"{pat}/")]
        pat_non_seiz = [f for f in all_files if f.startswith(f"{pat}/") and f not in seiz_set]
        selected.extend(pat_seiz[:max_seiz_per_patient])
        selected.extend(pat_non_seiz[:max_interictal_per_patient])

    return selected


def fetch_siena_manifest(base_url: str):
    """Selects Siena EDFs and seizure list files across all 14 patients."""
    r_all = requests.get(f"{base_url}/RECORDS", timeout=30)
    r_all.raise_for_status()
    all_files = [line.strip() for line in r_all.text.splitlines() if line.strip()]

    patients = sorted({f.split("/")[0] for f in all_files if "/" in f})
    selected = []
    for pat in patients:
        selected.append(f"{pat}/Seizures-list-{pat}.txt")
        pat_edfs = [f for f in all_files if f.startswith(f"{pat}/")]
        selected.extend(pat_edfs[:2])
    return selected


def download_parallel(tasks, max_bytes: int, workers: int = 2) -> int:
    total = 0
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {}
        for url, dest in tasks:
            if dest.exists() and dest.stat().st_size > 0:
                total += dest.stat().st_size
                done_cnt += 1
            else:
                futures[ex.submit(download_file, url, dest)] = dest

        for fut in as_completed(futures):
            dest = futures[fut]
            done_cnt += 1
            try:
                sz = fut.result()
                total += sz
                if done_cnt % 5 == 0 or done_cnt == len(tasks):
                    print(f"      [{done_cnt}/{len(tasks)}] {dest.name}: {sz/1e6:.1f} MB (sub-total: {total/1e9:.3f} GB)", flush=True)
                if total > max_bytes:
                    print(f"[WARN] Reached budget ({total / 1e9:.2f} GB > {max_bytes / 1e9:.2f} GB). Stopping further downloads.", flush=True)
                    break
            except Exception as e:
                print(f"[WARN] Failed {dest.name}: {e}", flush=True)
    return total


def main():
    parser = argparse.ArgumentParser(description="Download <= 10 GB multi-patient benchmark datasets")
    parser.add_argument("--data-dir", type=str, default=os.environ.get("HQGWN_DATA_DIR", str(REPO_ROOT / "data")))
    parser.add_argument("--budget-gb", type=float, default=10.0)
    parser.add_argument("--skip-chbmit", action="store_true")
    parser.add_argument("--skip-siena", action="store_true")
    parser.add_argument("--skip-eegbci", action="store_true")
    parser.add_argument("--skip-radioml", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(args.budget_gb * (1024 ** 3))
    cumulative = 0

    print(f"Target data directory: {data_dir} | Budget: {args.budget_gb:.2f} GB")

    # 1. RadioML 2016.10a (~0.60 GB)
    if not args.skip_radioml and cumulative < max_bytes:
        rml_dest = data_dir / "radioml" / "RML2016.10a_dict.pkl"
        rml_url = "https://huggingface.co/datasets/FlowVortex/RML/resolve/main/RML2016.10a_dict.pkl"
        print(f"[1/4] Downloading RadioML 2016.10a -> {rml_dest}")
        sz = download_file(rml_url, rml_dest, timeout=180)
        cumulative += sz
        print(f"      Done: {sz / 1e9:.3f} GB (Cumulative: {cumulative / 1e9:.3f} GB)")

    # 2. PhysioNet EEGBCI (30 subjects, motor imagery runs 4, 8, 12 -> ~0.35 GB)
    if not args.skip_eegbci and cumulative < max_bytes:
        eegbci_base = "https://physionet.org/files/eegmmidb/1.0.0"
        eegbci_tasks = []
        for subj in range(1, 31):
            s_str = f"S{subj:03d}"
            for run in (4, 8, 12):
                fname = f"{s_str}R{run:02d}.edf"
                eegbci_tasks.append((f"{eegbci_base}/{s_str}/{fname}", data_dir / "eegbci" / s_str / fname))
        print(f"[2/4] Downloading PhysioNet EEGBCI (30 subjects, {len(eegbci_tasks)} EDFs)...")
        sz = download_parallel(eegbci_tasks, max_bytes - cumulative, workers=6)
        cumulative += sz
        print(f"      Done: {sz / 1e9:.3f} GB (Cumulative: {cumulative / 1e9:.3f} GB)")

    # 3. Siena Scalp EEG (14 patients)
    if not args.skip_siena and cumulative < max_bytes:
        siena_base = "https://physionet.org/files/siena-scalp-eeg/1.0.0"
        siena_files = fetch_siena_manifest(siena_base)
        siena_tasks = [(f"{siena_base}/{f}", data_dir / "siena" / f) for f in siena_files]
        print(f"[3/4] Downloading Siena Scalp EEG ({len(siena_tasks)} files across 14 patients)...")
        sz = download_parallel(siena_tasks, max_bytes - cumulative, workers=4)
        cumulative += sz
        print(f"      Done: {sz / 1e9:.3f} GB (Cumulative: {cumulative / 1e9:.3f} GB)")

    # 4. CHB-MIT Scalp EEG (24 patients: seizure EDFs + 1 interictal EDF/patient)
    if not args.skip_chbmit and cumulative < max_bytes:
        chb_base = "https://physionet.org/files/chbmit/1.0.0"
        chb_files = fetch_chbmit_manifest(chb_base, max_interictal_per_patient=1)
        chb_tasks = [(f"{chb_base}/{f}", data_dir / "chbmit" / f) for f in chb_files]
        print(f"[4/4] Downloading CHB-MIT Scalp EEG ({len(chb_tasks)} files across 24 patients)...")
        sz = download_parallel(chb_tasks, max_bytes - cumulative, workers=4)
        cumulative += sz
        print(f"      Done: {sz / 1e9:.3f} GB (Cumulative: {cumulative / 1e9:.3f} GB)")

    print(f"\nAll dataset downloads complete. Total disk used: {cumulative / 1e9:.3f} GB / {args.budget_gb:.2f} GB")


if __name__ == "__main__":
    main()
