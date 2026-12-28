"""
ZIP the files needed for the mechanistic-interpretability (MI) analysis, and nothing else.

No model execution, no GPU inference, no grading, no downloads: it only reads existing run folders.

Runs are found by their contents, at any depth under the dataset root: a run folder is one that holds
all_attempts.jsonl, metadata.json, all_attempts.csv or mi_replay/. GPU and model come from the two folders above it,
as the pipeline writes them: <dataset root>/gpu_telemetry_pilot/<GPU>/<MODEL>/<RUN_ID>/...
If nothing is found, the folder tree is printed so you can see why.

What goes in, per run (choose with LEVEL and the INCLUDE_* switches):
    essential    metadata.json, all_attempts.jsonl, mi_replay/*_tokens.csv, mi_replay/*_vectors.npz,
                 circuits/component_scores.csv
    recommended  + mi_replay/*_heads.csv.gz, *_layers.csv.gz, *_ablation.csv, *_layer_skip_ablation.csv,
                 circuits/circuit_summary.csv, faithfulness_curves.csv, circuit_rankings.csv, circuit_status.csv,
                 probes/probe_results.csv
    optional     probe activations, SAE outputs, hardware timing/energy, pass@1 tables, compare-mode outputs

Each ZIP also holds MANIFEST.csv (every file with size and SHA-256) and MISSING.csv (expected files a run lacks),
so a missing GPU or file is visible before any analysis.

Run:
    python zip_mi_results.py
"""

import csv
import fnmatch
import hashlib
import io
import zipfile
from datetime import datetime
from pathlib import Path

# ============================================================
# SETTINGS
# ============================================================

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE / "zipped_results"

DATASET_CONFIG = {
    "codeeval": BASE / "codeeval_2025",
    # "leetcode": BASE / "leetcode_dataset_2025",
    # "apps": BASE / "apps_2021",
}

# None = all runs; or one run id such as "20261219T120000_ab12cd34"
ZIP_ONLY_RUN_ID = None

# None = all models; or e.g. ["Qwen/Qwen2.5-Coder-1.5B-Instruct", "deepseek-ai/deepseek-coder-1.3b-instruct"]
MODEL_IDS = None

# "essential" = the smallest set behind the paper's main claim; "recommended" = essential + heads, logit lens,
# ablations, circuit curves and probes.
LEVEL = "recommended"

INCLUDE_PROBE_ACTIVATIONS = False   # mi_replay/*_probe_acts.npz (large; only to retrain probes or SAEs)
INCLUDE_SAE = False                 # sae/ outputs (SAE is off by default in the pipeline)
INCLUDE_HARDWARE = True             # energy and timing: the side that does differ across GPUs
INCLUDE_ACCURACY = True             # pass@1, to confirm behaviour was identical
INCLUDE_COMPARE_OUTPUTS = True      # <root>/cross_platform_compare/ (CODEEVAL_MODE=compare results)

VERIFY_ZIP = True
COMPRESSION_LEVEL = 6

# ============================================================
# FILE PATTERNS (matched against the path inside the run folder)
# ============================================================

ESSENTIAL = [
    "metadata.json",
    "all_attempts.jsonl",
    "mi_replay/*_tokens.csv",
    #"mi_replay/*_vectors.npz",
    "circuits/component_scores.csv",
]
RECOMMENDED = [
    "mi_replay/*_heads.csv.gz",
    "mi_replay/*_layers.csv.gz",
    "mi_replay/*_ablation.csv",            # also matches *_layer_skip_ablation.csv
    "circuits/circuit_summary.csv",
    "circuits/faithfulness_curves.csv",
    "circuits/circuit_rankings.csv",
    "circuits/circuit_status.csv",
    "probes/probe_results.csv",
]
OPTIONAL = {
    "INCLUDE_PROBE_ACTIVATIONS": ["mi_replay/*_probe_acts.npz"],
    "INCLUDE_SAE": ["sae/sae_layer*_seed*.npz", "sae/sae_summary.csv", "sae/pwmcc_within_platform.csv",
                    "sae/dame_features.csv", "sae/dame_scores.csv", "sae/dame_packets.jsonl"],
    "INCLUDE_HARDWARE": ["session_results.csv", "mi_replay/*_token_timing.csv", "mi_replay/*_layer_timing.csv"],
    "INCLUDE_ACCURACY": ["official_test_results.csv", "accuracy_summary.csv", "model_summary.csv"],
}

# A run should have at least one file for each of these; otherwise it is listed in MISSING.csv.
EXPECTED = ESSENTIAL + (RECOMMENDED if LEVEL == "recommended" else [])

ALREADY_COMPRESSED = (".gz", ".npz", ".zip", ".parquet")


def wanted_patterns():
    if LEVEL not in ("essential", "recommended"):
        raise ValueError('LEVEL must be "essential" or "recommended"')
    patterns = list(ESSENTIAL) + (RECOMMENDED if LEVEL == "recommended" else [])
    for switch, pats in OPTIONAL.items():
        if globals()[switch]:
            patterns += pats
    return patterns


def matches(relative, patterns):
    """relative: posix path inside the run folder. A pattern without a folder matches the file at the run's top
    level or in any subfolder (older runs kept some tables one level down)."""
    name = relative.rsplit("/", 1)[-1]
    for pat in patterns:
        if "/" in pat:
            folder, file_pat = pat.rsplit("/", 1)
            if fnmatch.fnmatch(name, file_pat) and f"/{folder}/" in f"/{relative}":
                return pat
        elif fnmatch.fnmatch(name, pat):
            return pat
    return None


# ============================================================
# DISCOVER RUNS
# ============================================================

def is_run_id(name):
    return len(name) >= 15 and name[:8].isdigit() and name[8:9] == "T"


RUN_MARKERS = ("all_attempts.jsonl", "metadata.json", "all_attempts.csv")


def discover_runs(root):
    """A run folder is any folder (at any depth) that directly holds all_attempts.jsonl, metadata.json,
    all_attempts.csv or a mi_replay/ subfolder, so the folder names and nesting do not matter.
    GPU and model are read from the two folders above it (<GPU>/<model>/<run>)."""
    selected = None if MODEL_IDS is None else {m.split("/")[-1].lower() for m in MODEL_IDS}
    candidates = set()
    for path in root.rglob("*"):
        if "cross_platform_compare" in path.parts or "zipped_results" in path.parts:
            continue
        if path.is_file() and path.name in RUN_MARKERS:
            candidates.add(path.parent)
        elif path.is_dir() and path.name == "mi_replay":
            candidates.add(path.parent)
    # a folder inside another run (e.g. circuits/) is not a run of its own
    candidates = {c for c in candidates if not any(o != c and o in c.parents for o in candidates)}
    runs = []
    for run_dir in sorted(candidates):
        rel = run_dir.relative_to(root).parts
        run_id = run_dir.name
        model = run_dir.parent.name if len(rel) >= 2 else "unknown_model"
        gpu = run_dir.parent.parent.name if len(rel) >= 3 and run_dir.parent.parent != root else "unknown_gpu"
        if gpu == "gpu_telemetry_pilot":
            gpu = "unknown_gpu"
        if ZIP_ONLY_RUN_ID is not None and run_id != ZIP_ONLY_RUN_ID:
            continue
        if selected is not None and model.lower() not in selected:
            continue
        runs.append(dict(gpu=gpu, model=model, run_id=run_id, run_dir=run_dir))
    return runs


def show_tree(root, depth=4, limit=60):
    """Print the folders under root, to see why no run was found."""
    print(f"\nFolders under {root} (up to {depth} levels):")
    shown = 0
    for path in sorted(root.rglob("*")):
        if not path.is_dir():
            continue
        level = len(path.relative_to(root).parts)
        if level > depth:
            continue
        files = sorted(p.name for p in path.iterdir() if p.is_file())[:4]
        print("  " * level + f"{path.name}/" + (f"   files: {', '.join(files)}" if files else ""))
        shown += 1
        if shown >= limit:
            print("  ...")
            break


# ============================================================
# COLLECT
# ============================================================

def collect(root, runs):
    patterns = wanted_patterns()
    files, missing = {}, []
    for run in runs:
        found = set()
        for path in sorted(run["run_dir"].rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(run["run_dir"]).as_posix()
            pat = matches(rel, patterns)
            if pat:
                files[path.relative_to(root).as_posix()] = path
                found.add(pat)
        for pat in EXPECTED:
            if pat not in found:
                missing.append(dict(gpu=run["gpu"], model=run["model"], run_id=run["run_id"], missing=pat))
    if INCLUDE_COMPARE_OUTPUTS:
        compare = root / "cross_platform_compare"
        if compare.is_dir():
            for path in sorted(compare.rglob("*.csv")):
                files[path.relative_to(root).as_posix()] = path
    return files, missing


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def csv_bytes(rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


# ============================================================
# ZIP
# ============================================================

def zip_dataset(dataset, root):
    root = Path(root)
    print("\n" + "=" * 80 + f"\nDATASET: {dataset}\nSOURCE:  {root}\n" + "=" * 80)
    if not root.is_dir():
        print("SKIPPED: dataset directory does not exist.")
        return None
    runs = discover_runs(root)
    if not runs:
        print("SKIPPED: no run folder found (none holds all_attempts.jsonl, metadata.json, all_attempts.csv or mi_replay/)"
              + (f" for run {ZIP_ONLY_RUN_ID}" if ZIP_ONLY_RUN_ID else "")
              + (f" for models {MODEL_IDS}" if MODEL_IDS else "") + ".")
        show_tree(root)
        return None
    print(f"Runs: {len(runs)}")
    for r in runs:
        print(f"  {r['gpu']} | {r['model']} | {r['run_id']}")

    files, missing = collect(root, runs)
    if not files:
        print("SKIPPED: none of the MI files were found.")
        return None

    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    label = ZIP_ONLY_RUN_ID or "ALL_RUNS"
    archive = OUTPUT_DIR / f"{dataset}_MI_{LEVEL}_{label}_{stamp}.zip"
    n = 1
    while archive.exists():
        archive = OUTPUT_DIR / f"{dataset}_MI_{LEVEL}_{label}_{stamp}_{n}.zip"
        n += 1
    partial = archive.with_name(archive.name + ".partial")

    manifest, failed, total = [], [], 0
    try:
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=COMPRESSION_LEVEL, allowZip64=True) as zf:
            for i, (arc, src) in enumerate(sorted(files.items()), 1):
                try:
                    size = src.stat().st_size
                    kind = zipfile.ZIP_STORED if src.name.lower().endswith(ALREADY_COMPRESSED) else zipfile.ZIP_DEFLATED
                    zf.write(src, arcname=arc, compress_type=kind)
                    manifest.append(dict(path=arc, bytes=size, sha256=sha256(src)))
                    total += size
                    print(f"[{i}/{len(files)}] {arc}")
                except OSError as exc:
                    failed.append(f"{src}: {exc}")
            zf.writestr("MANIFEST.csv", csv_bytes(manifest, ["path", "bytes", "sha256"]))
            zf.writestr("MISSING.csv", csv_bytes(missing, ["gpu", "model", "run_id", "missing"]))
        if not manifest:
            raise RuntimeError("no files were archived")
        if VERIFY_ZIP:
            with zipfile.ZipFile(partial) as zf:
                bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"corrupted entry: {bad}")
            print("ZIP integrity: PASSED")
        partial.replace(archive)
    except Exception as exc:
        print(f"\nZIP CREATION FAILED: {exc}")
        if partial.exists():
            partial.unlink()
        return None

    print("\n" + "-" * 80)
    print(f"Runs: {len(runs)} | files: {len(manifest)} | failed: {len(failed)} | "
          f"{total / 2**20:.1f} MB -> {archive.stat().st_size / 2**20:.1f} MB")
    by_folder = {}
    for m in manifest:
        key = m["path"].rsplit("/", 1)[-1].split("_")[-1] if "/mi_replay/" in m["path"] else m["path"].rsplit("/", 1)[-1]
        by_folder[key] = by_folder.get(key, 0) + 1
    for k, v in sorted(by_folder.items()):
        print(f"  {k:35s} {v:6d}")
    if missing:
        print(f"\nWARNING: {len(missing)} expected file types are missing (see MISSING.csv in the ZIP):")
        for m in missing[:20]:
            print(f"  {m['gpu']} | {m['model']} | {m['run_id']} | {m['missing']}")
    if failed:
        report = archive.with_suffix(".failed_files.txt")
        report.write_text("\n".join(failed), encoding="utf-8")
        print(f"WARNING: some files could not be read; see {report}")
    print(f"\nSaved to: {archive}")
    return archive


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80 + "\nZIP MI RESULTS ONLY (no model execution, inference, grading or downloads)\n" + "=" * 80)
    print(f"Level: {LEVEL} | run: {ZIP_ONLY_RUN_ID or 'ALL'} | models: {MODEL_IDS or 'ALL'}")
    archives = [a for d, r in DATASET_CONFIG.items() if (a := zip_dataset(d, r)) is not None]
    print("\n" + "=" * 80)
    for a in archives:
        print(f"{a.name} | {a.stat().st_size / 2**20:.2f} MB")
    print(f"ZIP files created: {len(archives)}" if archives else "No ZIP files were created.")


if __name__ == "__main__":
    main()