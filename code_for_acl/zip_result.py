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
    python zip_mi_windows.py zip
    python zip_mi_windows.py verify archive.zip
    python zip_mi_windows.py unzip archive.zip NEW_OUTPUT_FOLDER
"""

import argparse
import os
import re
import shutil
import stat
import unicodedata
import tempfile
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
COMPRESSION_LEVEL = 3
MAX_PART_BYTES = 1_000_000_000  # uncompressed payload target
MAX_PART_FILES = 10_000
INCLUDE_VECTORS = False  # Preserve original selection; True for activation CKA/cosine analyses.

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
    if INCLUDE_VECTORS:
        patterns.append("mi_replay/*_vectors.npz")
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
            if "previous_results_backup" in Path(rel).parts:
                continue
            pat = matches(rel, patterns)
            if pat:
                files[path.relative_to(root).as_posix()] = path
                found.add(pat)
        for pat in EXPECTED + (["mi_replay/*_vectors.npz"] if INCLUDE_VECTORS else []):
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

def winpath(path):
    """Extended-length absolute paths on Windows; works for local and UNC paths."""
    p = os.path.abspath(os.fspath(path))
    if os.name != "nt" or p.startswith("\\\\?\\"):
        return p
    if p.startswith("\\\\"):
        return "\\\\?\\UNC\\" + p[2:]
    return "\\\\?\\" + p


def validate_names(names):
    """Reject unsafe/Windows-incompatible names rather than silently rename research files."""
    seen = {}
    files = set()
    dirs = set()
    for name in names:
        parts = name.rstrip('/').split('/')
        if not name or '\\' in name or any(not p or p in ('.', '..') for p in parts):
            raise ValueError(f"Unsafe archive path: {name!r}")
        for p in parts:
            stem = p.split('.')[0].rstrip(' ').upper()
            if (re.search(r'[<>:"|?*\x00-\x1f]', p) or p.endswith((' ', '.')) or
                stem in {'CON','PRN','AUX','NUL','CONIN$','CONOUT$'} or
                re.fullmatch(r'(COM|LPT)[1-9¹²³]', stem) or len(p.encode('utf-16-le'))//2 > 255):
                raise ValueError(f"Windows-incompatible path component: {p!r} in {name!r}")
        for i in range(1, len(parts)+1):
            original = '/'.join(parts[:i])
            key = unicodedata.normalize('NFC', original).casefold()
            if key in seen and seen[key] != original:
                raise ValueError(f"Windows filename collision: {seen[key]!r}, {original!r}")
            seen[key] = original
            if i < len(parts):
                if key in files:
                    raise ValueError(f"File/directory collision: {name!r}")
                dirs.add(key)
        key = unicodedata.normalize('NFC', '/'.join(parts)).casefold()
        if not name.endswith('/'):
            if key in files or key in dirs:
                raise ValueError(f"Duplicate or file/directory collision: {name!r}")
            files.add(key)
        elif key in files:
            raise ValueError(f"File/directory collision: {name!r}")
        else:
            dirs.add(key)


def manifest_for(zf):
    infos = zf.infolist()
    validate_names([i.filename for i in infos])
    if len({i.filename for i in infos}) != len(infos):
        raise ValueError('Duplicate ZIP entries')
    for i in infos:
        if stat.S_ISLNK(i.external_attr >> 16):
            raise ValueError(f'Symbolic link in archive: {i.filename}')
    if 'MANIFEST.csv' not in zf.namelist():
        print('No MANIFEST.csv: CRC verification only.')
        return {}
    with zf.open('MANIFEST.csv') as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig', newline='')))
    manifest = {r['path']: (int(r['bytes']), r['sha256'].lower()) for r in rows}
    expected = {i.filename for i in infos if not i.is_dir()} - {'MANIFEST.csv', 'MISSING.csv'}
    if len(manifest) != len(rows) or set(manifest) != expected:
        raise ValueError('MANIFEST.csv does not match archive entries.')
    for name, (size, digest) in manifest.items():
        if size != zf.getinfo(name).file_size or not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError(f'Invalid manifest row: {name}')
    return manifest


def verify_archive(path):
    with zipfile.ZipFile(winpath(path)) as zf:
        manifest = manifest_for(zf)
        for info in zf.infolist():
            if info.is_dir():
                continue
            h = hashlib.sha256()
            with zf.open(info) as f:
                for block in iter(lambda: f.read(1 << 20), b''):
                    h.update(block)
            if info.filename in manifest and h.hexdigest() != manifest[info.filename][1]:
                raise ValueError(f'SHA-256 mismatch: {info.filename}')
    print('ZIP integrity: PASSED (CRC' + (' + SHA-256)' if manifest else ')'))


def unzip_archive(archive, destination):
    """Extract into a NEW directory; never overwrite existing data. Remove partial output on error."""
    dest = Path(os.path.abspath(destination))
    if os.path.lexists(winpath(dest)):
        raise FileExistsError(f'Choose a new extraction folder: {dest}')
    os.makedirs(winpath(dest.parent), exist_ok=True)
    with zipfile.ZipFile(winpath(archive)) as zf:
        manifest = manifest_for(zf)
        infos = zf.infolist()
        required = sum(i.file_size for i in infos)
        if shutil.disk_usage(winpath(dest.parent)).free < required:
            raise OSError(f'Insufficient free space: need at least {required / 2**30:.2f} GiB')
        print(f'Extracting {len(infos)} entries, {required / 2**30:.2f} GiB -> {dest}')
        # Private new directory avoids traversing pre-existing junctions/symlinks within destination.
        stage = Path(tempfile.mkdtemp(prefix='.mi_extract_', dir=winpath(dest.parent)))
        try:
            for n, info in enumerate(infos, 1):
                target = stage.joinpath(*info.filename.rstrip('/').split('/'))
                if info.is_dir():
                    os.makedirs(winpath(target), exist_ok=True)
                    continue
                os.makedirs(winpath(target.parent), exist_ok=True)
                h = hashlib.sha256()
                with zf.open(info) as source, open(winpath(target), 'xb') as out:
                    for block in iter(lambda: source.read(1 << 20), b''):
                        out.write(block)
                        h.update(block)
                if info.filename in manifest and h.hexdigest() != manifest[info.filename][1]:
                    raise ValueError(f'SHA-256 mismatch: {info.filename}')
                if n % 100 == 0 or n == len(infos):
                    print(f'Extracted {n}/{len(infos)}', flush=True)
            if os.path.lexists(winpath(dest)):
                raise FileExistsError(f'Destination appeared during extraction: {dest}')
            os.rename(winpath(stage), winpath(dest))
        except BaseException:
            shutil.rmtree(winpath(stage), ignore_errors=True)
            raise
    print('Extraction completed; CRC and available SHA-256 checks passed:', dest)


def write_part(archive, items, missing):
    partial = archive.with_suffix('.zip.partial')
    manifest = []
    try:
        with zipfile.ZipFile(winpath(partial), 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=COMPRESSION_LEVEL, allowZip64=False) as zf:
            for i, (arc, src, expected_size) in enumerate(items, 1):
                if src.is_symlink():
                    raise ValueError(f'Symbolic link: {src}')
                before = os.stat(winpath(src))
                if before.st_size != expected_size:
                    raise RuntimeError(f'Source changed: {src}')
                h = hashlib.sha256(); size = 0
                info = zipfile.ZipInfo(arc)
                info.compress_type = zipfile.ZIP_STORED if src.name.lower().endswith(ALREADY_COMPRESSED) else zipfile.ZIP_DEFLATED
                info.file_size = expected_size
                with open(winpath(src), 'rb') as source, zf.open(info, 'w') as target:
                    for block in iter(lambda: source.read(1 << 20), b''):
                        target.write(block); h.update(block); size += len(block)
                after = os.stat(winpath(src))
                if size != expected_size or before.st_mtime_ns != after.st_mtime_ns or after.st_size != size:
                    raise RuntimeError(f'Source changed: {src}')
                manifest.append(dict(path=arc, bytes=size, sha256=h.hexdigest()))
                if i % 100 == 0 or i == len(items):
                    print(f'{archive.name}: {i}/{len(items)}', flush=True)
            zf.writestr('MANIFEST.csv', csv_bytes(manifest, ['path','bytes','sha256']))
            zf.writestr('MISSING.csv', csv_bytes(missing, ['gpu','model','run_id','missing']))
        with open(winpath(partial), 'rb+') as f:
            os.fsync(f.fileno())
        verify_archive(partial)
        os.replace(winpath(partial), winpath(archive))
    except BaseException:
        if os.path.exists(winpath(partial)):
            os.unlink(winpath(partial))
        raise
    return dict(archive=archive.name, bytes=archive.stat().st_size, sha256=sha256(archive), files=len(items))


def zip_dataset(dataset, root):
    root = Path(root)
    if not root.is_dir():
        print(f'SKIPPED: {root} does not exist'); return None
    runs = discover_runs(root)
    if not runs:
        show_tree(root); return None
    files, missing = collect(root, runs)
    if not files:
        print(f'SKIPPED: no selected files in {root}'); return None
    validate_names(list(files) + ['MANIFEST.csv','MISSING.csv'])
    groups = {}
    for arc, src in sorted(files.items()):
        # Use the actual discovered run ancestry, not a guessed path layout.
        run = next((r for r in runs if r['run_dir'] in src.parents), None)
        group = (run['gpu'], run['model']) if run else ('compare','outputs')
        size = os.stat(winpath(src)).st_size
        if size > MAX_PART_BYTES:
            raise ValueError(f'Individual file exceeds part target: {src} ({size} bytes). Increase MAX_PART_BYTES cautiously or split the source separately.')
        groups.setdefault(group, []).append((arc, src, size))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix=f'{dataset}_{datetime.now():%Y%m%dT%H%M%S}_', dir=OUTPUT_DIR))
    rows = []
    for gi, (group, items) in enumerate(sorted(groups.items()), 1):
        parts = []; current = []; total = 0
        for item in items:
            if current and (total + item[2] > MAX_PART_BYTES or len(current) >= MAX_PART_FILES):
                parts.append(current); current = []; total = 0
            current.append(item); total += item[2]
        if current: parts.append(current)
        for pi, part in enumerate(parts, 1):
            name = f'{dataset}_g{gi:03d}_part{pi:04d}.zip'
            row = write_part(batch/name, part, [m for m in missing if (m['gpu'],m['model']) == group])
            row.update(gpu=group[0], model=group[1]); rows.append(row)
    # Publish completion index LAST. A batch without it is incomplete.
    (batch/'SHA256SUMS.txt').write_text(''.join(f"{r['sha256']}  {r['archive']}\n" for r in rows), encoding='utf-8')
    tmp = batch/'archive_manifest.csv.partial'
    tmp.write_bytes(csv_bytes(rows, ['archive','bytes','sha256','files','gpu','model']))
    os.replace(winpath(tmp), winpath(batch/'archive_manifest.csv'))
    print(f'COMPLETE: {len(rows)} independent ZIP files -> {batch}')
    return batch


def batch_entries(batch):
    batch = Path(batch)
    with open(winpath(batch/'archive_manifest.csv'), encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    names = [r['archive'] for r in rows]
    validate_names(names)
    if not names or any('/' in n or not n.endswith('.zip') for n in names):
        raise ValueError('Invalid batch index')
    if set(names) != {p.name for p in batch.glob('*.zip')}:
        raise ValueError('Missing or unexpected ZIP parts')
    for r in rows:
        p = batch/r['archive']
        if p.stat().st_size != int(r['bytes']) or sha256(p) != r['sha256']:
            raise ValueError(f'Transfer checksum or size mismatch: {p}')
        yield p


def verify_batch(batch):
    for p in batch_entries(batch):
        verify_archive(p)
    print('All batch parts verified.')


def unzip_batch(batch, destination):
    parts = list(batch_entries(batch))
    dest = Path(os.path.abspath(destination))
    if os.path.lexists(winpath(dest)):
        raise FileExistsError(f'Choose a new destination: {dest}')
    names = []; required = 0
    for p in parts:
        with zipfile.ZipFile(winpath(p)) as zf:
            manifest_for(zf)
            for info in zf.infolist():
                if info.filename not in ('MANIFEST.csv','MISSING.csv') and not info.is_dir():
                    names.append(info.filename)
                required += info.file_size
    validate_names(names + ['_archive_manifests/index.csv'])
    os.makedirs(winpath(dest.parent), exist_ok=True)
    if shutil.disk_usage(winpath(dest.parent)).free < required:
        raise OSError('Insufficient disk space for batch')
    stage = Path(tempfile.mkdtemp(prefix='.mi_batch_', dir=winpath(dest.parent)))
    try:
        for p in parts:
            with zipfile.ZipFile(winpath(p)) as zf:
                manifest = manifest_for(zf)
                for info in zf.infolist():
                    if info.is_dir(): continue
                    name = info.filename
                    target = (stage/'_archive_manifests'/p.stem/name if name in ('MANIFEST.csv','MISSING.csv') else stage.joinpath(*name.split('/')))
                    os.makedirs(winpath(target.parent), exist_ok=True)
                    h = hashlib.sha256()
                    with zf.open(info) as source, open(winpath(target), 'xb') as out:
                        for block in iter(lambda: source.read(1 << 20), b''):
                            out.write(block); h.update(block)
                    if name in manifest and h.hexdigest() != manifest[name][1]:
                        raise ValueError(f'Checksum mismatch: {name}')
            print(f'Extracted {p.name}', flush=True)
        shutil.copyfile(winpath(Path(batch)/'archive_manifest.csv'), winpath(stage/'_archive_manifests'/'index.csv'))
        if os.path.lexists(winpath(dest)): raise FileExistsError(dest)
        os.rename(winpath(stage), winpath(dest))
    except BaseException:
        shutil.rmtree(winpath(stage), ignore_errors=True); raise
    print(f'Batch extracted and verified: {dest}')


def main():
    for dataset, root in DATASET_CONFIG.items():
        zip_dataset(dataset, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ZIP, verify and extract MI research results (Windows/Linux/WSL).")
    parser.add_argument("mode", nargs="?", choices=["zip", "unzip", "verify", "verify-batch", "unzip-batch"], default="zip")
    parser.add_argument("archive", nargs="?", help="ZIP file for unzip or verify")
    parser.add_argument("destination", nargs="?", help="New directory for unzip")
    args = parser.parse_args()
    if args.mode == "zip":
        if args.archive or args.destination:
            parser.error("Configure DATASET_CONFIG in the script for zip mode.")
        main()
    elif args.mode in ("verify", "verify-batch"):
        if not args.archive or args.destination:
            parser.error("verify requires one ZIP filename")
        (verify_batch if args.mode == "verify-batch" else verify_archive)(args.archive)
    else:
        if not args.archive or not args.destination:
            parser.error("unzip requires a ZIP filename and a new output folder")
        (unzip_batch if args.mode == "unzip-batch" else unzip_archive)(args.archive, args.destination)