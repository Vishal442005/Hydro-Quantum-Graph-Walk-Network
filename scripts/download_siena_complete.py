"""
Cleans 0-byte Siena files and downloads 1 valid seizure EDF per missing patient
for all 14 Siena Scalp EEG patients, strictly enforcing total data/ <= 9.2 GB.
"""

import pathlib
import requests
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
SIENA_DIR = DATA_DIR / "siena"
BASE_URL = "https://physionet.org/files/siena-scalp-eeg/1.0.0"
MAX_TOTAL_BYTES = int(9.2 * (1024 ** 3))
MAX_SINGLE_EDF_BYTES = 450 * 1024 * 1024  # Skip giant >450 MB EDFs to fit all 14 patients


def total_data_bytes() -> int:
    return sum(f.stat().st_size for f in DATA_DIR.rglob("*") if f.is_file())


def download_stream(url: str, dest: pathlib.Path, max_bytes: int) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=(15, 45)) as r:
            r.raise_for_status()
            cl = int(r.headers.get("Content-Length", "0") or 0)
            if cl > max_bytes:
                print(f"  [SKIP-SIZE] {dest.name} is {cl/1e6:.1f} MB > {max_bytes/1e6:.0f} MB cap", flush=True)
                return False
            got = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=262144):
                    if chunk:
                        got += len(chunk)
                        if got > max_bytes:
                            print(f"  [ABORT-SIZE] {dest.name} exceeded {max_bytes/1e6:.0f} MB", flush=True)
                            tmp.unlink(missing_ok=True)
                            return False
                        f.write(chunk)
        if got < 1024:
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(dest)
        print(f"  [OK] {dest.name}: {got/1e6:.1f} MB", flush=True)
        return True
    except Exception as e:
        print(f"  [ERR] {dest.name}: {e}", flush=True)
        tmp.unlink(missing_ok=True)
        return False


def main():
    # 1. Remove any 0-byte corrupted EDFs or leftover .part files
    if SIENA_DIR.exists():
        for f in list(SIENA_DIR.rglob("*")):
            if f.is_file() and (f.suffix == ".part" or f.stat().st_size == 0):
                print(f"  [CLEAN] Removing empty/part file: {f.relative_to(SIENA_DIR)}", flush=True)
                f.unlink(missing_ok=True)

    r = requests.get(f"{BASE_URL}/RECORDS", timeout=20)
    r.raise_for_status()
    all_edfs = [l.strip() for l in r.text.splitlines() if l.strip()]
    patients = sorted({f.split("/")[0] for f in all_edfs})
    print(f"Siena patients: {len(patients)} | Current data/ size: {total_data_bytes()/1e9:.3f} GB / 9.200 GB", flush=True)

    for pat in patients:
        pdir = SIENA_DIR / pat
        pdir.mkdir(parents=True, exist_ok=True)
        txt_name = f"Seizures-list-{pat}.txt"
        txt_dest = pdir / txt_name
        if not txt_dest.exists() or txt_dest.stat().st_size == 0:
            download_stream(f"{BASE_URL}/{pat}/{txt_name}", txt_dest, max_bytes=1_000_000)

        existing = [f for f in pdir.glob("*.edf") if f.stat().st_size > 1_000_000]
        if existing:
            print(f"  [HAVE] {pat}: {existing[0].name} ({existing[0].stat().st_size/1e6:.1f} MB)", flush=True)
            continue

        cur = total_data_bytes()
        if cur >= MAX_TOTAL_BYTES:
            print(f"[STOP] Total budget reached ({cur/1e9:.3f} GB).", flush=True)
            break
        remaining = min(MAX_SINGLE_EDF_BYTES, MAX_TOTAL_BYTES - cur)
        pat_edfs = [f for f in all_edfs if f.startswith(f"{pat}/")]
        for rel in pat_edfs:
            dest = SIENA_DIR / rel
            if download_stream(f"{BASE_URL}/{rel}", dest, max_bytes=remaining):
                break

    print(f"Done. Total data/ size: {total_data_bytes()/1e9:.3f} GB / 10.000 GB cap", flush=True)


if __name__ == "__main__":
    main()
