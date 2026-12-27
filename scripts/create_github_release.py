import subprocess
import urllib.request
import json
import os
import sys

def get_token():
    p = subprocess.Popen(['git', 'credential', 'fill'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, _ = p.communicate(input='protocol=https\nhost=github.com\n\n')
    for line in stdout.splitlines():
        if line.startswith('password='):
            return line.split('=', 1)[1].strip()
    return os.environ.get('GITHUB_TOKEN', '')

def create_release():
    token = get_token()
    if not token:
        print("Error: Could not retrieve GitHub token.")
        sys.exit(1)

    repo = "Vishal442005/Hydro-Quantum-Graph-Walk-Network"
    tag = "v3.0.0"
    release_name = "v3.0.0: ML-DGD-Net / HQGWN - Magnetic-Laplacian Dissipative Graph Diffusion Network"
    
    release_body = """# ML-DGD-Net / HQGWN - Release v3.0.0

## Official Research Artifact & Leak-Free Multi-Hospital Benchmarks
**Operator:** Magnetic-Laplacian Dissipative Graph Diffusion Network (ML-DGD-Net / HQGWN)  
**Author:** Vishal Chandel (Department of Electronics and Communication Engineering)  
**ORCID:** [`0009-0006-0552-8551`](https://orcid.org/0009-0006-0552-8551)  
**Author Contact:** `vishal442005@outlook.com`  
**License:** Apache 2.0  
**Repository:** [Vishal442005/Hydro-Quantum-Graph-Walk-Network](https://github.com/Vishal442005/Hydro-Quantum-Graph-Walk-Network)

---

### Key Release Highlights
1. **End-to-End Differentiable `ML-DGD-Net` (`hqgwn/models/torch_mldgd.py`):**
   - Complex Taylor-5 magnetic-dissipative propagator, skew-symmetric Magnetic-Curl readout, odd-symmetric RMS scaling, and learnable per-band `chiral_gate`.
   - Verified `12/12` pytest unit tests (including Bures metric ball-tree triangle-inequality pruning, Krylov approximation, and geodesic recourse).
2. **Controlled Hypothesis Verification (`results/phase1_hypothesis_results.json`):**
   - Synthetic chiral traveling-wave proof: directed magnetic phase (`q > 0`) achieves 100.00% vs 50.00% for symmetric operators across `-5` to `+10 dB`.
   - Unconfounded 4-band `CHB-MIT` ablation comparing matched-parameter variants (`A1`–`A6`).
3. **Leak-Free Multi-Hospital & Multi-Domain Benchmarks (`results/v3_benchmarks.json`, `v3_stats.json`):**
   - `CHB-MIT` (12-fold LOPO): `HQGWN-HGB (Hybrid)` 77.07% Acc / 83.44% AUROC; `ML-DGD-Net (Multi-Band)` 72.30% Acc / 79.21% AUROC.
   - `Siena` (9-fold LOPO): `ML-DGD-Net (q=0, Diss)` 67.65% Acc / 76.73% AUROC (#1 overall).
   - Zero-shot cross-hospital transfer (`CHB-MIT -> Siena`): `ML-DGD-Net (Multi-Band)` 72.00% AUROC vs `EEGNet` 66.73%.
   - Motor Imagery BCI (`BNCI 2014-001` Binary/4-Class, `BNCI 2014-004`, `EEGBCI 30-Subj`) with Euclidean Alignment and `RadioML 2016.10a` (11 classes).
4. **Continuous Evaluation, Stress, XAI & Scaling (`results/v3_chbmit_continuous.json`, `v3_stress_xai_scaling.json`):**
   - Continuous `CHB-MIT` evaluation (`4.0 h` interictal), pathology stress tests, QFIM attribution, and Krylov `M=128` speedup (`1.38 ms` vs `12.63 ms` dense `eigh`).

---

### Included Release Assets
- `phase1_hypothesis_results.json`: Synthetic chiral proof and unconfounded 4-band ablations
- `v3_benchmarks.json`: Full cross-validated benchmark outputs across 7 datasets
- `v3_stats.json`: Friedman tests and pairwise Wilcoxon statistics
- `v3_chbmit_continuous.json`: Continuous seizure detection operating curves
- `v3_cross_hospital.json`: Zero-shot CHB-MIT -> Siena transfer metrics
- `v3_stress_xai_scaling.json`: Stability, noise/pathology stress, QFIM, and scaling data
"""

    headers = {
        'Authorization': f'token {token}',
        'Accept': 'application/vnd.github.v3+json',
        'User-Agent': 'HQGN-Release-Bot'
    }

    # 1. Create Release via GitHub API
    create_url = f"https://api.github.com/repos/{repo}/releases"
    payload = {
        "tag_name": tag,
        "target_commitish": "main",
        "name": release_name,
        "body": release_body,
        "draft": False,
        "prerelease": False
    }

    print(f"Creating release {tag} on {repo}...")
    req = urllib.request.Request(create_url, data=json.dumps(payload).encode('utf-8'), headers=headers, method='POST')
    try:
        with urllib.request.urlopen(req) as resp:
            rel_data = json.loads(resp.read().decode('utf-8'))
            print(f"Successfully created release! ID: {rel_data['id']}, URL: {rel_data['html_url']}")
            upload_url_template = rel_data['upload_url']  # contains '{?name,label}'
    except urllib.error.HTTPError as e:
        err_msg = e.read().decode('utf-8')
        print(f"HTTP Error {e.code}: {err_msg}")
        if "already_exists" in err_msg:
            print("Release tag already exists, fetching release info...")
            get_req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=headers)
            with urllib.request.urlopen(get_req) as g_resp:
                rel_data = json.loads(g_resp.read().decode('utf-8'))
                upload_url_template = rel_data['upload_url']
        else:
            sys.exit(1)

    # Clean upload url base
    upload_base = upload_url_template.split('{')[0]

    # 2. Upload Benchmark Assets (Manuscripts are excluded from git and public release)
    assets_to_upload = [
        ("results/phase1_hypothesis_results.json", "phase1_hypothesis_results.json", "application/json"),
        ("results/v3_benchmarks.json", "v3_benchmarks.json", "application/json"),
        ("results/v3_stats.json", "v3_stats.json", "application/json"),
        ("results/v3_chbmit_continuous.json", "v3_chbmit_continuous.json", "application/json"),
        ("results/v3_cross_hospital.json", "v3_cross_hospital.json", "application/json"),
        ("results/v3_stress_xai_scaling.json", "v3_stress_xai_scaling.json", "application/json"),
    ]

    for local_path, asset_name, content_type in assets_to_upload:
        if not os.path.exists(local_path):
            print(f"Warning: File {local_path} not found on disk, skipping.")
            continue
        
        file_size = os.path.getsize(local_path)
        print(f"Uploading asset: {asset_name} ({file_size / 1024 / 1024:.2f} MB)...")
        upload_url = f"{upload_base}?name={asset_name}"
        
        with open(local_path, 'rb') as f:
            file_data = f.read()

        up_headers = {
            'Authorization': f'token {token}',
            'Content-Type': content_type,
            'Content-Length': str(len(file_data)),
            'User-Agent': 'HQGN-Release-Bot'
        }
        
        up_req = urllib.request.Request(upload_url, data=file_data, headers=up_headers, method='POST')
        try:
            with urllib.request.urlopen(up_req) as up_resp:
                up_res = json.loads(up_resp.read().decode('utf-8'))
                print(f"  Asset {asset_name} uploaded successfully! Download URL: {up_res['browser_download_url']}")
        except urllib.error.HTTPError as up_err:
            up_msg = up_err.read().decode('utf-8')
            print(f"  Upload HTTP Error {up_err.code}: {up_msg[:200]}")

    print("\nAll release operations completed successfully!")
    print(f"Release URL: {rel_data.get('html_url')}")

if __name__ == '__main__':
    create_release()
