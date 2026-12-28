# APPS v2.0, FULL TEST SPLIT: all 5,000 problems (1,000 introductory = Beginner, 3,000 interview =
# Intermediate, 1,000 competition = Advanced). Run under Linux/WSL2 with CUDA and official APPS grading.
# Grading: standard-input programs run judge-style (APPS_STDIN_RUNNER=process, default): one real Python process
# per test case with the input file on stdin, judged by APPS's own comparison rules. The original in-process
# APPS harness fails some correct programs (exit()/quit(), sys.stdin.buffer, global variables, from sys import
# stdin/stdout, os.read(0)); it is also run, as column inprocess_pass, so both Pass@1 values are reported.
# Every task gets: generation + GPU telemetry, official grading, uncertainty, token-level MI replay (logit lens,
# settling layer), per-layer and per-head summaries. Heavier analyses run on a balanced stratified subset
# (SUBSET_RANK: levels interleaved 1,2,3,1,2,3..., seeded; saved to task_subset_order.csv): full per-token MI
# files (MI_DETAIL_TASK_LIMIT), ablations, circuits, probes and component energy. Set any limit to 0 for all tasks.
# Built for multi-day runs: checkpoints are append-only (no rewriting a growing file after every task), a torn
# last checkpoint line after a crash is repaired on resume, and every setting is a DEFAULT that an exported
# shell variable overrides (e.g. export APPS_MODE=regrade). Reference validation is shared across models.
# Edit this array to add or remove models. Each runs in a fresh process.
MODEL_IDS = [
    # Small models (~1.5B parameters)
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "deepseek-ai/deepseek-coder-1.3b-instruct",
    "infly/OpenCoder-1.5B-Instruct",
    "01-ai/Yi-Coder-1.5B-Chat",
]
# ================= EXPERIMENT CONFIGURATION =================
import os
# setdefault: a value exported in the shell before running takes priority over these defaults.
_d = os.environ.setdefault
_d("APPS_TASKS", "0")         # 0 = full APPS test split (5,000 problems)
_d("APPS_MODE", "collect")    # collect | regrade | replay | preflight | compare
_d("APPS_CSV_SNAPSHOT_EVERY", "50")   # all_attempts.csv copy refreshed every N tasks (the .jsonl is written per task)

# Mechanistic interpretability. Token-level replay (logit lens, settling layer, entropy) and per-layer /
# per-head mean summaries are saved for EVERY task; the large per-token files only for the subset below.
_d("MI_DETAIL_TASK_LIMIT", "1000")    # per-token layer/head tables, vectors, probe activations (0 = all, ~20 GB/model)
_d("MI_ABLATION", "1")
_d("MI_LAYER_ABLATION", "1")
_d("MI_ABLATION_TASK_LIMIT", "1000")  # head + layer-skip ablations (~30 extra forward passes per task)
# Expensive analyses: stratified subset only
_d("MI_CIRCUIT", "1")
_d("CIRCUIT_TASK_LIMIT", "30")        # ~500 patched forward passes per task on 2-4k-token APPS sequences
_d("MI_PROBES", "1")
_d("PROBE_TASK_LIMIT", "100")         # must be <= MI_DETAIL_TASK_LIMIT (probes read the detail files)

# Component energy analysis (stratified subset, sampled layers, time budget per task)
_d("COMPONENT_ENERGY", "1")
_d("COMPONENT_ENERGY_TASK_LIMIT", "20")             # 0 = every task (weeks of GPU time)
_d("COMPONENT_ENERGY_LAYERS", "sample")             # first, middle, last layer; 'all' = every layer
_d("COMPONENT_ENERGY_REPEATS", "3")                 # 3 repeats give a spread (CV) per component
_d("COMPONENT_ENERGY_PROJECTIONS", "0")
_d("COMPONENT_ENERGY_BYPASS", "1")
_d("COMPONENT_ENERGY_MAX_TOKENS", "4096")           # APPS prompt+answer is often >1024 tokens; 1024 skipped most replays
_d("COMPONENT_ENERGY_TASK_BUDGET_SECONDS", "900")   # stop profiling a task after 15 min; 0 = no limit

# Low-VRAM mode for 6 GB GPUs (export APPS_LOW_VRAM=1). The model stays in fp16 and every number is computed
# exactly as on a large GPU; only WHERE intermediate tensors are kept changes:
#   * circuit activation caches are held in CPU RAM and copied back bit-for-bit when patched (slower, identical);
#   * the fp32 attention fallback is off (fp32 weights alone need 5.4-7.1 GiB); affected tasks have no attention data;
#   * the CUDA allocator uses expandable segments to reduce fragmentation (does not change results).
if os.environ.get("APPS_LOW_VRAM", "0") == "1":
    _d("CIRCUIT_CACHE_DEVICE", "cpu")
    _d("MI_ATTENTION_FP32_FALLBACK", "0")
    _d("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# ============================================================


import os, sys, subprocess, uuid, time
from pathlib import Path

if __name__ == '__main__' and os.environ.get('APPS_MODEL_WORKER') != '1' \
        and os.environ.get('APPS_MODE', '').lower() == 'compare':
    # CROSS-PLATFORM COMPARISON (v8: use only comparable schema versions). (no model, no GPU): APPS_MODE=compare.
    # Reads every run under <root>/gpu_telemetry_pilot/<GPU>/<model>/<run_id>/ and compares runs of the same model:
    #   * PW-MCC between SAE dictionaries trained with the same seed on different runs/platforms,
    #   * circuit agreement: Spearman of component effects and Jaccard overlap of the top-k components per task,
    #   * circuit, probe and SAE summaries side by side, and the range of each metric across runs of one model.
    # COMPARE_RUN_IDS (comma-separated) restricts the runs used.
    import time as _time
    from itertools import combinations
    # Install these dependencies in the comparison environment if needed.
    import numpy as np
    import pandas as pd
    from scipy.optimize import linear_sum_assignment
    from scipy.stats import spearmanr

    root = Path(os.environ.get('APPS_ROOT', str(Path.cwd()/'apps_2021'))).expanduser().resolve()
    pilot = root / 'gpu_telemetry_pilot'
    if not pilot.is_dir():
        raise FileNotFoundError(f'No gpu_telemetry_pilot folder under {root}; set APPS_ROOT')
    wanted = {r.strip() for r in os.environ.get('COMPARE_RUN_IDS', '').split(',') if r.strip()}
    runs = [p for p in sorted(pilot.glob('*/*/*')) if p.is_dir() and (not wanted or p.name in wanted)]
    out_dir = root / 'cross_platform_compare' / _time.strftime('%Y%m%dT%H%M%S')
    out_dir.mkdir(parents=True, exist_ok=True)

    def _label(p):
        meta_file = p/'metadata.json'
        meta = __import__('json').loads(meta_file.read_text(encoding='utf-8')) if meta_file.is_file() else {}
        return dict(gpu=p.parent.parent.name, model=p.parent.name, run_id=p.name,
                    schema_version=meta.get('mi_analysis_schema', meta.get('schema_version', 'unknown')),
                    dataset_sha256=meta.get('dataset_sha256'), manifest_sha256=meta.get('task_manifest_sha256'),
                    platform_run=f'{p.parent.parent.name}/{p.name}')

    def _pw_mcc(a, b):
        a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12); b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
        c = np.abs(a.astype(np.float32) @ b.astype(np.float32).T)
        r, k = linear_sum_assignment(c, maximize=True)
        return float(c[r, k].mean())

    def _concat(name):
        frames = []
        for p in runs:
            f = p / name
            if f.is_file():
                try:
                    d = pd.read_csv(f, dtype={'task_id': str})
                except pd.errors.EmptyDataError:
                    continue
                for k, v in _label(p).items():
                    if k not in d.columns:
                        d.insert(0, k, v)
                    else:
                        d[k] = v
                frames.append(d)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def _spread(frame, keys, metrics, target):
        """Range (max - min) of each metric across runs of one model and schema version: how far the
        same measurement moves between platforms (or repeated runs on one platform)."""
        keys = [k for k in keys if k in frame]; metrics = [m for m in metrics if m in frame]
        if frame.empty or not metrics:
            return
        frame = frame.dropna(subset=['dataset_sha256', 'manifest_sha256'])
        g = frame.groupby(['model', 'schema_version', 'dataset_sha256', 'manifest_sha256'] + keys, dropna=False)
        lo, hi = g[metrics].min(), g[metrics].max()
        out = (hi - lo).add_suffix('_range')
        out.insert(0, 'gpus', g['gpu'].nunique()); out.insert(0, 'runs', g['platform_run'].nunique())
        out = out[out['runs'] > 1]
        if len(out):
            out.reset_index().to_csv(out_dir / target, index=False)

    spread_specs = {
        'circuits/circuit_summary.csv': (['task_id', 'ranking', 'subset'],
            ['CPR', 'CMD', 'CPR_random', 'integrated_completeness', 'integrated_retention', 'integrated_rescue',
             'faithfulness_at_5pct', 'retention_at_5pct', 'rescue_at_5pct'], 'circuit_metric_spread_across_runs.csv'),
        'probes/probe_results.csv': (['label', 'layer'],
            ['probe_acc', 'control_acc', 'selectivity', 'surface_acc', 'gain_over_surface',
             'matched_task_probe_acc', 'matched_gain_over_surface'], 'probe_metric_spread_across_runs.csv'),
        'sae/sae_summary.csv': (['layer', 'seed'], ['fvu', 'l0', 'dead_fraction'], 'sae_metric_spread_across_runs.csv')}
    for name, target in [('circuits/circuit_summary.csv', 'circuit_summary_all_runs.csv'),
                         ('probes/probe_results.csv', 'probe_results_all_runs.csv'),
                         ('sae/sae_summary.csv', 'sae_summary_all_runs.csv'),
                         ('sae/pwmcc_within_platform.csv', 'pwmcc_within_platform_all_runs.csv'),
                         ('sae/dame_scores.csv', 'dame_scores_all_runs.csv')]:
        d = _concat(name)
        if len(d):
            d.to_csv(out_dir / target, index=False)
            if name in spread_specs:
                _spread(d, *spread_specs[name])

    # Component-energy profiles are separate from generation. Export the selected profile only.
    for filename in ('component_energy_all.csv', 'component_energy_bypass_all.csv'):
        frames = []
        for p in runs:
            meta_file = p/'metadata.json'
            if not meta_file.is_file():
                continue
            meta = __import__('json').loads(meta_file.read_text(encoding='utf-8'))
            profile_id = meta.get('component_energy', {}).get('profile_id')
            if not profile_id:
                continue
            f = p/'component_energy'/profile_id/filename
            if not f.is_file():
                continue
            try:
                d = pd.read_csv(f, dtype={'task_id': str})
            except pd.errors.EmptyDataError:
                continue
            for k, v in _label(p).items():
                d[k] = v
            d['profile_id'] = profile_id
            frames.append(d)
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(out_dir/filename, index=False)

    by_model = {}
    for p in runs:
        by_model.setdefault(p.parent.name, []).append(p)
    mcc_rows, circ_rows = [], []
    for model_name, model_runs in by_model.items():
        for a, b in combinations(model_runs, 2):
            la, lb = _label(a), _label(b)
            if any(not la[k] or la[k] != lb[k] for k in ('schema_version','dataset_sha256','manifest_sha256')):
                continue
            pair = dict(model=model_name, gpu_a=la['gpu'], run_a=la['run_id'], gpu_b=lb['gpu'], run_b=lb['run_id'],
                        same_gpu=la['gpu'] == lb['gpu'])
            for fa in sorted((a / 'sae').glob('sae_layer*_seed*.npz')):
                fb = b / 'sae' / fa.name
                if fb.is_file():
                    za, zb = np.load(fa), np.load(fb)
                    if za['W_dec'].shape == zb['W_dec'].shape:
                        mcc_rows.append(dict(pair, sae_file=fa.name, pw_mcc=_pw_mcc(za['W_dec'], zb['W_dec'])))
            sa, sb = a / 'circuits' / 'component_scores.csv', b / 'circuits' / 'component_scores.csv'
            if sa.is_file() and sb.is_file():
                try:
                    A, B = pd.read_csv(sa, dtype={'task_id': str}), pd.read_csv(sb, dtype={'task_id': str})
                except pd.errors.EmptyDataError:
                    continue
                keys = ['task_id', 'kind', 'layer', 'head']
                M = A.merge(B, on=keys, suffixes=('_a', '_b'))
                for tid, g in M.groupby('task_id'):
                    n = len(g)
                    rec = dict(pair, task_id=tid, components=n,
                               spearman_effect=float(spearmanr(g['effect_all_a'], g['effect_all_b']).correlation))
                    for frac in (0.01, 0.05, 0.1):
                        kk = max(1, int(round(frac * n)))
                        ta = set(map(tuple, g.nlargest(kk, 'abs_effect_all_a')[['kind', 'layer', 'head']].values))
                        tb = set(map(tuple, g.nlargest(kk, 'abs_effect_all_b')[['kind', 'layer', 'head']].values))
                        rec[f'jaccard_top{int(frac*100)}pct'] = len(ta & tb) / len(ta | tb)
                    circ_rows.append(rec)
    if mcc_rows:
        pd.DataFrame(mcc_rows).to_csv(out_dir / 'pwmcc_across_runs.csv', index=False)
    if circ_rows:
        pd.DataFrame(circ_rows).to_csv(out_dir / 'circuit_agreement_across_runs.csv', index=False)
    print('Compared', len(runs), 'runs; results in', out_dir, flush=True)
    if mcc_rows:
        print(pd.DataFrame(mcc_rows).groupby(['model', 'same_gpu']).pw_mcc.describe().round(4).to_string())
    if circ_rows:
        print(pd.DataFrame(circ_rows).groupby(['model', 'same_gpu'])[['spearman_effect', 'jaccard_top5pct']].mean().round(4).to_string())

elif __name__ == '__main__' and os.environ.get('APPS_MODEL_WORKER') != '1':
    selected = os.environ.get('APPS_MODEL_ID')
    models = [selected] if selected else MODEL_IDS
    if not models or len(set(models)) != len(models):
        raise ValueError('MODEL_IDS must contain unique model IDs')
    mode = os.environ.get('APPS_MODE', 'collect').lower()
    if mode in ('regrade', 'replay') and not selected:
        raise ValueError('Set APPS_MODEL_ID and RUN_ID for regrade/replay')
    # Persistent batch ID; override RUN_ID to adopt an existing interrupted batch.
    import json
    root = Path(os.environ.get('APPS_ROOT', str(Path.cwd()/'apps_2021'))).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    # One pointer per task count: a 10-task pilot must not adopt the 999-task run (its manifest would not
    # match and the worker would stop). The 999 name is kept so an existing interrupted run is still found.
    tasks_key = os.environ.get('APPS_TASKS', '10').strip()
    pointer = root / ('active_collect_run_first999.json' if tasks_key == '999'
                      else f'active_collect_run_tasks{tasks_key}.json')
    run_id = os.environ.get('RUN_ID')
    if mode == 'collect' and not run_id and os.environ.get('APPS_NEW_RUN') != '1' and pointer.is_file():
        run_id = json.loads(pointer.read_text())['run_id']
    run_id = run_id or (time.strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8])
    if mode == 'collect':
        tmp = pointer.with_suffix('.tmp')
        tmp.write_text(json.dumps({'run_id': run_id}))
        tmp.replace(pointer)
    import tempfile
    from contextlib import nullcontext
    # A notebook cell can launch isolated workers without a manually saved script.
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except ImportError:
        shell = None
    notebook_cell = shell is not None and not globals().get('__file__')
    if notebook_cell:
        history = shell.history_manager.input_hist_raw
        index = shell.execution_count
        source = history[index] if index < len(history) else ''
        if not source or '# APPS + mechanistic interpretability telemetry' not in source or 'MODEL_IDS = [' not in source:
            raise RuntimeError('Paste the entire updated code into one Jupyter cell and run it.')
        compile(source, '<apps notebook cell>', 'exec')
        workspace = tempfile.TemporaryDirectory(prefix='apps_worker_')
    else:
        workspace = nullcontext(None)
    with workspace as temp_dir:
        if notebook_cell:
            script_path = Path(temp_dir) / 'apps_worker.py'
            script_path.write_text(source, encoding='utf-8')
        else:
            script_path = Path(__file__).resolve()
        failed = []
        for model_id in models:
            env = os.environ.copy()
            env.update(APPS_MODEL_WORKER='1', APPS_MODEL_ID=model_id, RUN_ID=run_id)
            print(f'\n=== Running {model_id} | {run_id} ===', flush=True)
            # One failing model no longer stops the others; rerunning the same command resumes it.
            code = subprocess.run([sys.executable, str(script_path)], env=env).returncode
            if code != 0:
                failed.append((model_id, code))
                print(f'!!! {model_id} failed (exit {code}); continuing with the next model', flush=True)
    if failed:
        print('Models that failed (rerun the same command to resume them):', failed, '| RUN_ID:', run_id, flush=True)
        sys.exit(1)
    print('All selected model runs completed:', run_id, flush=True)
elif __name__ == '__main__':
    # APPS + mechanistic interpretability telemetry (v1.2: timeout=fail, KV-cache size, idle baseline,
    # nvmlDeviceGetSamples energy, logit lens, layer-skip ablation, eager attention replay; grading on Linux/macOS/WSL2)
    # Run in a disposable, network-restricted environment when grading generated code.
    # APPS_MODE=collect (default), regrade (no model), replay (saved token IDs), preflight.
    # Set RUN_ID to the old folder name for regrade/replay. Use the same working directory.
    # APPS_GRADE=required is mandatory (isolated Linux/macOS/WSL2 only).
    # On Windows use WSL2 for the complete experiment; native Windows is unsupported.
    import threading, contextlib
    import ast, gzip, hashlib, importlib.util, json, platform, re, shutil, subprocess, sys
    import importlib.metadata
    import logging
    import signal
    import textwrap, time, urllib.request, uuid, tempfile, os
    from pathlib import Path

    for module, package in [('pynvml', 'nvidia-ml-py'), ('datasets', 'datasets'), ('pandas', 'pandas'), ('numpy', 'numpy'),
                            ('transformers', 'transformers'), ('codecarbon', 'codecarbon'),
                            ('radon', 'radon'), ('lm_polygraph', 'lm-polygraph'), ('sortedcontainers', 'sortedcontainers'), ('scipy', 'scipy'), ('sklearn', 'scikit-learn')]:
        if importlib.util.find_spec(module) is None:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', package])
    if importlib.util.find_spec('torch') is None:
        # Not auto-installed: a plain `pip install torch` may pull a CPU-only wheel.
        raise ImportError('Install PyTorch for your CUDA version first: https://pytorch.org/get-started/')

    import pynvml
    import numpy as np
    import pandas as pd
    import torch
    import transformers
    import codecarbon
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from codecarbon import EmissionsTracker
    from radon.raw import analyze as radon_raw
    from radon.complexity import cc_visit
    from radon.metrics import h_visit, mi_visit
    from lm_polygraph.estimators.token_entropy import MeanTokenEntropy
    try:
        from IPython.display import display
    except ImportError:
        display = print

    # ====================== SETTINGS =============================
    MODEL_ID = os.environ.get('APPS_MODEL_ID', MODEL_IDS[0])
    SCHEMA_VERSION = 'apps_v2_0_mi'
    # Set the RUN_ID environment variable to reuse an earlier run folder (needed for IMPORT_RESULTS_ONLY).
    RUN_ID = os.environ.get('RUN_ID') or (time.strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8])
    ROOT = Path(os.environ.get('APPS_ROOT', str(Path.cwd()/'apps_2021'))).expanduser().resolve()
    ROOT.mkdir(parents=True, exist_ok=True)
    print('APPS root:',ROOT,flush=True)
    def gpu_folder_name():
        """Folder name for the GPU model, e.g. NVIDIA_GeForce_RTX_4070_Ti_SUPER. GPU_FOLDER overrides it."""
        override = os.environ.get('GPU_FOLDER')
        if override:
            name = override
        elif torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
        else:
            name = 'no_cuda_gpu'
        return re.sub(r'[^A-Za-z0-9_.-]+', '_', name).strip('_') or 'unknown_gpu'
    GPU_FOLDER = gpu_folder_name()
    MODEL_FOLDER = MODEL_ID.split('/')[-1]
    OUT = ROOT / 'gpu_telemetry_pilot' / GPU_FOLDER / MODEL_FOLDER / RUN_ID
    if not OUT.exists() and os.environ.get('RUN_ID') and not os.environ.get('GPU_FOLDER') and os.environ.get('APPS_MODE') in {'regrade','replay'}:
        # Regrade/replay on another machine (e.g. WSL2 or CPU-only): reuse the run's existing GPU folder.
        existing = sorted((ROOT / 'gpu_telemetry_pilot').glob(f'*/{MODEL_FOLDER}/{RUN_ID}'))
        if len(existing) == 1:
            OUT = existing[0]; GPU_FOLDER = OUT.parent.parent.name
    print('GPU folder:', GPU_FOLDER, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    RAW_DIR = OUT / 'codecarbon_raw'
    RAW_DIR.mkdir(exist_ok=True)

    # Persistent, timestamped logs; unique directory for each invocation.
    LOG_DIR = OUT / 'logs' / (time.strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8])
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print('Run output:',OUT.resolve(),flush=True)
    print('Diagnostic logs:',LOG_DIR.resolve(),flush=True)
    logger = logging.getLogger('apps.' + RUN_ID)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(LOG_DIR / 'experiment.log', encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logger.addHandler(handler)

    def log_event(message, level=None):
        line = f'[{level}] {message}' if level else message
        print(line, flush=True)
        logger.info(line)
        if level:
            with (LOG_DIR / f'{level.lower()}.log').open('a', encoding='utf-8') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + line + '\n')

    # Persist complete records separately by native complexity, at each checkpoint.
    def save_level_records(frame, filename):
        for level, group in frame.groupby('complexity_level', sort=False):
            folder = LOG_DIR / 'by_complexity' / str(level).lower()
            folder.mkdir(parents=True, exist_ok=True)
            group.to_csv(folder / filename, index=False)


    BACKUP_DIR = OUT / 'previous_results_backup' / time.strftime('%Y%m%d_%H%M%S')
    for prior in ('all_attempts.csv', 'all_attempts.jsonl', 'session_results.csv',
                  'model_summary.csv', 'accuracy_summary.csv', 'complexity_summary.csv', 'dataset_complexity_summary.csv',
                  'selected_complexity_summary.csv', 'task_manifest.csv', 'metadata.json', 'human_vs_qwen_exploratory.csv',
                  'human_cocomo_exploratory.csv', 'official_test_results.csv', 'diagnostics_checkpoint.jsonl'):
        source = OUT / prior
        if source.exists():
            BACKUP_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, BACKUP_DIR / prior)
    if BACKUP_DIR.exists():
        print('Previous outputs backed up to:', BACKUP_DIR.resolve())

    # True = do NOT regenerate or re-measure: reload all_attempts.csv from the previous run
    # and only (re)grade / import official results, then rebuild sessions/summary.
    MODE = os.environ.get('APPS_MODE', 'collect').lower()
    RESUME = MODE == 'collect'
    if RESUME and (OUT/'collect_complete.json').is_file():
        print(f'SKIP completed model {MODEL_ID} | {RUN_ID}', flush=True)
        raise SystemExit(0)

    def atomic_frame(frame, path, jsonl=False):
        path = Path(path)
        tmp = path.with_name(path.name + '.tmp')
        if jsonl:
            frame.to_json(tmp, orient='records', lines=True, force_ascii=False, double_precision=15)
        else:
            frame.to_csv(tmp, index=False)
        with tmp.open('rb') as f:
            os.fsync(f.fileno())
        tmp.replace(path)

    def atomic_json(obj, path):
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')
        with tmp.open('rb') as f:
            os.fsync(f.fileno())
        tmp.replace(path)

    def append_jsonl(record, path):
        """Append ONE record as one JSON line (same serialisation as atomic_frame), then flush and fsync.
        A 5,000-task run would otherwise rewrite a file of hundreds of MB after every task."""
        line = pd.DataFrame([record]).to_json(orient='records', lines=True, force_ascii=False, double_precision=15)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line if line.endswith('\n') else line + '\n')
            f.flush(); os.fsync(f.fileno())

    def saved_records(path):
        if not path.is_file():
            return []
        if path.suffix == '.jsonl':
            lines = [line for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
            records = []
            for i, line in enumerate(lines):
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    if i != len(lines) - 1:
                        # Refuse corrupted checkpoints instead of silently dropping measurements.
                        raise ValueError(f'Corrupted checkpoint line {i+1} in {path}')
                    # Only the LAST line is torn (crash during an append): that task was not completed.
                    # Rewrite the file without it so later appends start on a clean line; the task is redone.
                    print(f'Repairing {path.name}: dropped a partially written last line (task will be redone).', flush=True)
                    tmp = path.with_name(path.name + '.repair')
                    tmp.write_text(''.join(l + '\n' for l in lines[:-1]), encoding='utf-8')
                    with tmp.open('rb') as f:
                        os.fsync(f.fileno())
                    tmp.replace(path)
            return records
        return pd.read_csv(path, dtype=str, keep_default_na=False).to_dict('records')

    if MODE not in {'collect', 'regrade', 'replay', 'preflight'}:
        raise ValueError('APPS_MODE must be collect, regrade, replay or preflight')
    IMPORT_RESULTS_ONLY = MODE in {'regrade', 'replay'}
    if IMPORT_RESULTS_ONLY and not os.environ.get('RUN_ID'):
        raise ValueError('Set RUN_ID to the existing experiment folder name before importing')
    # In import mode, reuse saved diagnostics without running the model; grading is controlled separately.
    REUSE_SAVED_RESULTS = MODE == 'regrade'
    # In import mode, reuse diagnostics but regrade saved candidates with the new timeout.
    REGRADE_SAVED_CANDIDATES = MODE != 'replay'
    # How tasks that could not be graded (reference fails on this platform, grader error)
    # enter the HEADLINE Pass@1. All three are always saved; this only picks the headline.
    #   exclude_ungraded   : Pass@1 over gradable tasks; report coverage (default)
    #   unknown_as_failure : ungraded tasks count as failures (conservative lower bound)
    #   strict             : Pass@1 only if every task was graded, else unavailable
    PASS_AT_1_POLICY = os.environ.get('PASS_AT_1_POLICY', 'exclude_ungraded').lower()
    if PASS_AT_1_POLICY not in {'exclude_ungraded', 'unknown_as_failure', 'strict'}:
        raise ValueError('PASS_AT_1_POLICY must be exclude_ungraded, unknown_as_failure or strict')
    # target_aware: use the code block that defines the task's function/class (EvalPlus-style);
    # first_block : always the first fenced block (behaviour of earlier runs).
    CODE_EXTRACTION = os.environ.get('CODE_EXTRACTION', 'target_aware').lower()
    if CODE_EXTRACTION not in {'target_aware', 'first_block'}:
        raise ValueError('CODE_EXTRACTION must be target_aware or first_block')
    # Set APPS_TASKS=0 for the full 5,000-problem test split.
    # Default pilot: 10 problems (4 introductory, 3 interview, 3 competition).
    requested_tasks = int(os.environ.get('APPS_TASKS', '10'))
    if requested_tasks != 0 and not 3 <= requested_tasks <= 5000:
        raise ValueError('APPS_TASKS must be 0 (full test set) or 3..5000')
    MAX_TASKS = requested_tasks or 5000
    SAMPLE_COUNTS = None  # derived from actual split sizes below
    MODEL_REVISION = os.environ.get("MODEL_REVISION", "main")
    # Some models (e.g. infly/OpenCoder) ship custom Python code on Hugging Face and need
    # trust_remote_code=True. It runs that repo's code locally, so it is ON only for models
    # listed here (or when TRUST_REMOTE_CODE=1). Pin MODEL_REVISION to a commit SHA for these.
    REMOTE_CODE_MODELS = {'infly/OpenCoder-1.5B-Instruct', 'infly/OpenCoder-8B-Instruct'}
    TRUST_REMOTE_CODE = os.environ.get('TRUST_REMOTE_CODE', '0') == '1' or MODEL_ID in REMOTE_CODE_MODELS
    ENABLE_UNCERTAINTY = True  # replay exact saved token IDs outside energy measurement
    ENABLE_MI = MODE in {'collect', 'replay'}
    MI_SAVE_TENSORS = True   # fp16 vectors at sampled predictor positions
    MI_MAX_POSITIONS = 12   # bounded disk usage per task; full per-token summaries still saved
    MI_ENABLE_ABLATION = os.environ.get('MI_ABLATION', '1') == '1'
    MI_ABLATION_TASK_LIMIT = int(os.environ.get('MI_ABLATION_TASK_LIMIT', '10'))
    MI_CAPTURE_ATTENTION = os.environ.get('MI_ATTENTION', '1') == '1'  # recorded if backend supports returning weights
    MI_ATTENTION_MAX_SEQ = 768  # full attention matrices scale quadratically
    # fp16 eager attention can overflow (inf/NaN weights; seen with Qwen2.5). If so, the attention-only replay
    # is repeated once with the model temporarily in float32, then every tensor is put back in its own dtype.
    MI_ATTENTION_FP32_FALLBACK = os.environ.get('MI_ATTENTION_FP32_FALLBACK', '1') == '1'
    # Choose a fixed revision SHA for cross-machine comparisons, not moving "main".
    REPLAY_CHUNK_TOKENS = 32   # limits temporary float32 probability tensor size
    REPETITIONS = 1           # exactly ONE independent session per selected task
    MAX_NEW_TOKENS = int(os.environ.get('MAX_NEW_TOKENS', '2048'))  # 512 truncated many interview/competition answers
    # do_sample=False ignores temperature/top_p/top_k, but logits processors from the model's generation_config
    # (e.g. Qwen2.5's repetition_penalty=1.1) still act on greedy decoding. Off by default so new runs stay
    # comparable with earlier ones; GREEDY_STRICT=1 sets repetition_penalty=1.0 and no_repeat_ngram_size=0.
    GREEDY_STRICT = os.environ.get('GREEDY_STRICT', '0') == '1'
    SEED = 42
    REQUIRE_CUDA = True      # True = stop if no GPU is visible
    WARMUP_RUNS = 3           # warm-up, excluded from reporting
    MEASURE_POWER_SECS = 1

    MAX_ATTEMPTS = 1          # exactly ONE generated solution per task (Pass@1)
    # WARNING: local subprocesses do NOT safely isolate untrusted code.
    GRADING_TIMEOUT_SECONDS = int(os.environ.get('APPS_TEST_TIMEOUT', '4'))  # per case
    GRADING_PROCESS_TIMEOUT_SECONDS = int(os.environ.get('APPS_MIN_PROCESS_TIMEOUT', '70'))
    # How standard-input programs are executed. 'process' (default): each test case runs as a real Python process
    # with the input file on stdin, as on an online judge; outputs are judged with APPS's own comparison rules.
    # 'inprocess': the original APPS harness (exec inside a mocked stdin), which marks some correct programs as
    # failing: exit()/quit(), sys.stdin.buffer, global variables, `from sys import stdin/stdout`, os.read(0).
    GRADING_STDIN_RUNNER = os.environ.get('APPS_STDIN_RUNNER', 'process').strip().lower()
    if GRADING_STDIN_RUNNER not in {'process', 'inprocess'}:
        raise ValueError('APPS_STDIN_RUNNER must be process or inprocess')
    GRADING_PROCESS_GRACE_SECONDS = float(os.environ.get('APPS_PROCESS_GRACE_SECONDS', '1.0'))  # interpreter start-up per case
    # Also grade every standard-input candidate with the original in-process harness (column inprocess_pass), so
    # both numbers can be reported.
    GRADING_ALSO_INPROCESS = GRADING_STDIN_RUNNER == 'process' and os.environ.get('APPS_ALSO_INPROCESS', '1') == '1'
    # GPU idle power, measured once per model after warm-up, is subtracted to give energy above idle.
    IDLE_BASELINE_SECONDS = float(os.environ.get('IDLE_BASELINE_SECONDS', '10'))
    # Skip each decoder layer in turn (teacher-forced) for the first MI_ABLATION_TASK_LIMIT tasks.
    MI_LAYER_ABLATION = os.environ.get('MI_LAYER_ABLATION', '1') == '1'
    # Separate component-energy microbenchmark; does not alter generation or original MI statistics.
    CE_ENABLED = os.environ.get('COMPONENT_ENERGY', '1') == '1'
    CE_TASK_LIMIT = int(os.environ.get('COMPONENT_ENERGY_TASK_LIMIT', '1'))  # 0 = every task
    CE_LAYERS = os.environ.get('COMPONENT_ENERGY_LAYERS', 'all').strip().lower()
    CE_PHASES = tuple(dict.fromkeys(x.strip() for x in os.environ.get('COMPONENT_ENERGY_PHASES','prefill,replay').split(',') if x.strip()))
    CE_REPEATS = int(os.environ.get('COMPONENT_ENERGY_REPEATS','3'))
    CE_MIN_SECONDS = float(os.environ.get('COMPONENT_ENERGY_MIN_SECONDS','1.0'))
    CE_MAX_SECONDS = float(os.environ.get('COMPONENT_ENERGY_MAX_SECONDS','8.0'))
    CE_MAX_TOKENS = int(os.environ.get('COMPONENT_ENERGY_MAX_TOKENS','1024'))
    CE_PROJECTIONS = os.environ.get('COMPONENT_ENERGY_PROJECTIONS','0') == '1'
    CE_BYPASS = os.environ.get('COMPONENT_ENERGY_BYPASS','1') == '1'
    CE_PROFILE_ID = time.strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    # Wall-clock budget per task for component profiling; components not reached in time are recorded with
    # status 'time_budget_exceeded' (never measured, never estimated). 0 = no limit.
    CE_TASK_BUDGET_SECONDS = float(os.environ.get('COMPONENT_ENERGY_TASK_BUDGET_SECONDS', '900'))
    CE_PROGRESS_EVERY = int(os.environ.get('COMPONENT_ENERGY_PROGRESS_EVERY', '10'))  # progress line every N components
    if CE_ENABLED and (CE_TASK_LIMIT<0 or CE_REPEATS<1 or not (0<CE_MIN_SECONDS<=CE_MAX_SECONDS)
                      or CE_MAX_TOKENS<1 or not CE_PHASES or not set(CE_PHASES)<={'prefill','replay'}
                      or CE_TASK_BUDGET_SECONDS<0 or CE_PROGRESS_EVERY<1):
        raise ValueError('Invalid COMPONENT_ENERGY profiling settings')
    # Probes use at most this many tasks (stratified subset, see SUBSET_RANK); 0 = every task.
    PROBE_TASK_LIMIT = int(os.environ.get('PROBE_TASK_LIMIT', '100'))
    if PROBE_TASK_LIMIT < 0:
        raise ValueError('PROBE_TASK_LIMIT must be >= 0')
    # Large per-token MI files (layers/heads tables, sampled vectors, attention weights, probe activations) are
    # written only for the first MI_DETAIL_TASK_LIMIT tasks of SUBSET_RANK; 0 = every task.
    MI_DETAIL_TASK_LIMIT = int(os.environ.get('MI_DETAIL_TASK_LIMIT', '1000'))
    if MI_DETAIL_TASK_LIMIT < 0:
        raise ValueError('MI_DETAIL_TASK_LIMIT must be >= 0')
    if MI_DETAIL_TASK_LIMIT and (PROBE_TASK_LIMIT == 0 or PROBE_TASK_LIMIT > MI_DETAIL_TASK_LIMIT):
        raise ValueError('PROBE_TASK_LIMIT must be between 1 and MI_DETAIL_TASK_LIMIT: probes read the per-token '
                         'activations saved only for the detail subset (or set MI_DETAIL_TASK_LIMIT=0).')
    CSV_SNAPSHOT_EVERY = max(1, int(os.environ.get('APPS_CSV_SNAPSHOT_EVERY', '50')))

    # ---- v7: circuit sufficiency / completeness (all teacher-forced, after energy measurement) ----
    # Counterfactual input: the problem statement inside the prompt is masked (or shuffled) at the same
    # positions, so clean and corrupted runs have identical length and activations can be patched 1:1.
    # Components are attention heads (per-head slice of the o_proj input) and, optionally, MLP blocks.
    # Metric m = mean teacher-forced log-prob of the generated tokens (also reported for code tokens only).
    #   Faithfulness f(C) = (m(C) - m(empty)) / (m(full) - m(empty)); m(C): clean run, every component
    #   outside C patched with corrupted activations (MIB; Mueller et al. 2025). CPR = area under f over
    #   circuit size, CMD = area under |1 - f|. Completeness = 1 - f(full minus C).
    #   Retention and Rescue follow arXiv 2607.19954. With dP(x) = m(x) - m(corrupt):
    #     circuit_only = corrupted run with C restored from the clean run; none = clean run with C corrupted;
    #     Retention = dP(circuit_only) / dP(clean)    (share of the clean-corrupt gap that C alone recovers)
    #     Rescue    = dP(circuit_only) - dP(none) = m(circuit_only) - m(none), in nats.
    #   At size 0 these are exact without a forward pass: f = 0, Retention = 0, Rescue = -(m(clean) - m(corrupt)).
    #   These are node-level MIB-inspired metrics, not edge-level MIB benchmark scores.
    #   f can leave [0, 1] (a circuit can outperform the full model, removing it can be worse than the empty
    #   model), so CPR and integrated completeness are not capped at 1. Circuits are ranked in-sample and
    #   leave-one-task-out (ranked on the other tasks); the latter is the held-out estimate to report.
    MI_CIRCUIT = os.environ.get('MI_CIRCUIT', '1') == '1'
    CIRCUIT_TASK_LIMIT = int(os.environ.get('CIRCUIT_TASK_LIMIT', str(MI_ABLATION_TASK_LIMIT)))
    CIRCUIT_CORRUPTION = os.environ.get('CIRCUIT_CORRUPTION', 'mask_problem').lower()  # mask_problem | shuffle_problem
    if CIRCUIT_CORRUPTION not in {'mask_problem', 'shuffle_problem'}:
        raise ValueError('CIRCUIT_CORRUPTION must be mask_problem or shuffle_problem')
    CIRCUIT_COMPONENTS = os.environ.get('CIRCUIT_COMPONENTS', 'heads+mlp').lower()  # heads | heads+mlp
    if CIRCUIT_COMPONENTS not in {'heads', 'heads+mlp'}:
        raise ValueError('CIRCUIT_COMPONENTS must be heads or heads+mlp')
    CIRCUIT_RANK = os.environ.get('CIRCUIT_RANK', 'abs').lower()  # abs | signed (rank by single-component effect)
    if CIRCUIT_RANK not in {'abs', 'signed'}:
        raise ValueError('CIRCUIT_RANK must be abs or signed')
    # MIB's ten log-spaced circuit sizes, as a proportion of all components.
    CIRCUIT_PROPORTIONS = [float(x) for x in os.environ.get(
        'CIRCUIT_PROPORTIONS', '0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.5,1.0').split(',')]
    CIRCUIT_MIN_GAP = float(os.environ.get('CIRCUIT_MIN_GAP', '0.05'))  # nats; smaller or negative gaps flagged unreliable
    # Optional reference GPU component_scores.csv. Ranking excludes the evaluated task ID.
    CIRCUIT_REFERENCE_SCORES = os.environ.get('CIRCUIT_REFERENCE_SCORES') or None
    CIRCUIT_RANDOM_REPEATS = int(os.environ.get('CIRCUIT_RANDOM_REPEATS', '3'))
    # Where the clean/corrupted activation caches live: 'cuda' (fast) or 'cpu' (APPS_LOW_VRAM; saves ~1.3-1.7 GiB
    # of GPU memory on 4k-token tasks). Values are copied exactly, so results are identical either way.
    CIRCUIT_CACHE_DEVICE = os.environ.get('CIRCUIT_CACHE_DEVICE', 'cuda').strip().lower()
    if CIRCUIT_CACHE_DEVICE not in {'cuda', 'cpu'}:
        raise ValueError('CIRCUIT_CACHE_DEVICE must be cuda or cpu')
    LOW_VRAM = os.environ.get('APPS_LOW_VRAM', '0') == '1'
    if not CIRCUIT_PROPORTIONS or any(not 0 < p <= 1 for p in CIRCUIT_PROPORTIONS):
        raise ValueError('CIRCUIT_PROPORTIONS must contain values in (0,1]')
    if CIRCUIT_MIN_GAP <= 0 or CIRCUIT_RANDOM_REPEATS < 1:
        raise ValueError('CIRCUIT_MIN_GAP and CIRCUIT_RANDOM_REPEATS must be positive')

    # ---- v7: probe deconfounding ----
    # Residual-stream outputs are saved at EVERY generated predictor position for a few layers.
    MI_PROBES = os.environ.get('MI_PROBES', '1') == '1'
    PROBE_LAYER_FRACTIONS = [float(x) for x in os.environ.get('PROBE_LAYER_FRACTIONS', '0,0.25,0.5,0.75,1').split(',')]
    PROBE_C = float(os.environ.get('PROBE_C', '0.05'))          # fixed L2 strength of the residual-stream probes
    PROBE_MAX_FOLDS = int(os.environ.get('PROBE_MAX_FOLDS', '5'))  # grouped by task
    PROBE_CONTROL_REPEATS = int(os.environ.get('PROBE_CONTROL_REPEATS', '5'))  # ~40 probe fits per layer and label
    # The surface baseline gets its own C, chosen by an inner GroupKFold inside each outer training fold
    # (nested, so no held-out task is used to pick it); a fixed small C would under-fit one-hot features
    # and inflate the probe's gain over the baseline.
    PROBE_SURFACE_C_GRID = [float(x) for x in os.environ.get('PROBE_SURFACE_C_GRID', '0.01,0.1,1,10').split(',')]
    PROBE_INNER_FOLDS = int(os.environ.get('PROBE_INNER_FOLDS', '3'))
    PROBE_ENTROPY_CUTOFF = float(os.environ.get('PROBE_ENTROPY_CUTOFF', '0.5'))  # nats; fixed before seeing data
    if PROBE_MAX_FOLDS < 2 or PROBE_CONTROL_REPEATS < 1 or PROBE_INNER_FOLDS < 2:
        raise ValueError('PROBE_MAX_FOLDS and PROBE_INNER_FOLDS must be >=2 and PROBE_CONTROL_REPEATS >=1')
    if not PROBE_SURFACE_C_GRID or any(c <= 0 for c in PROBE_SURFACE_C_GRID):
        raise ValueError('PROBE_SURFACE_C_GRID must hold positive values')
    PROBE_HASH_FEATURES = 2**12                                  # hashed token-identity surface features

    # ---- v7: sparse autoencoders (trained after replay, on saved activations; never during energy runs) ----
    MI_SAE = os.environ.get('MI_SAE', '0') == '1'  # opt in: needs much more data than a 10-task pilot
    SAE_LAYER_FRACTION = float(os.environ.get('SAE_LAYER_FRACTION', '0.5'))  # must be one of PROBE_LAYER_FRACTIONS
    SAE_EXPANSION = int(os.environ.get('SAE_EXPANSION', '4'))
    SAE_K = int(os.environ.get('SAE_K', '32'))                  # TopK sparsity
    SAE_STEPS = int(os.environ.get('SAE_STEPS', '1000'))
    SAE_BATCH = int(os.environ.get('SAE_BATCH', '512'))
    SAE_LR = float(os.environ.get('SAE_LR', '1e-3'))
    SAE_SEEDS = [int(x) for x in os.environ.get('SAE_SEEDS', '0,1').split(',')]
    SAE_MIN_TOKENS = int(os.environ.get('SAE_MIN_TOKENS', '20000'))  # exploratory guard, not a validated adequacy threshold
    if MI_SAE and len(set(SAE_SEEDS)) < 2:
        raise ValueError('Use at least two distinct SAE seeds for PW-MCC')
    # CPU float32 with a fixed thread count makes training repeatable for identical inputs, so a
    # cross-platform PW-MCC isolates differences in the activations themselves.
    SAE_DEVICE = os.environ.get('SAE_DEVICE', 'cpu')
    SAE_THREADS = int(os.environ.get('SAE_THREADS', '8'))
    # DAME (Dominance-Aware Monosemanticity Evaluation): dominance quartiles always; the LLM explainer/judge
    # runs only when DAME_JUDGE_MODEL is set (e.g. mistralai/Mistral-7B-Instruct-v0.2); otherwise the
    # judging packets are written to dame_packets.jsonl for offline judging.
    DAME_JUDGE_MODEL = os.environ.get('DAME_JUDGE_MODEL') or None
    # The DAME paper keeps features with >= 80 SEQUENCE firings; a 10-task run is far smaller, so this
    # counts TOKEN firings with a lower default. Raise it for larger task samples.
    DAME_MIN_FIRINGS = int(os.environ.get('DAME_MIN_FIRINGS', '20'))
    DAME_FEATURES_PER_QUARTILE = int(os.environ.get('DAME_FEATURES_PER_QUARTILE', '20'))
    DAME_EXPLAIN_EXAMPLES = int(os.environ.get('DAME_EXPLAIN_EXAMPLES', '20'))
    DAME_QUESTIONS = int(os.environ.get('DAME_QUESTIONS', '20'))
    DAME_CONTEXT_TOKENS = int(os.environ.get('DAME_CONTEXT_TOKENS', '12'))
    if min(GRADING_TIMEOUT_SECONDS,GRADING_PROCESS_TIMEOUT_SECONDS,MAX_NEW_TOKENS)<=0:
        raise ValueError('Timeouts and MAX_NEW_TOKENS must be positive')
    TIMEOUT_MECHANISM = ('stdin: per-case process wall limit (case timeout + start-up grace); call-based: sigalrm per case; '
                         'plus an outer watchdog' if GRADING_STDIN_RUNNER == 'process' else 'sigalrm_per_case_plus_process_watchdog')
    GRADER_DESCRIPTION = ('APPS testing_util comparison rules; standard-input programs run as real Python processes, one per '
                          'test case, with the case input as a file on stdin; call-based programs through testing_util.run_test'
                          if GRADING_STDIN_RUNNER == 'process' else
                          'APPS original testing_util.run_test (in-process, mocked stdin), per-case timeout and outer watchdog')
    # Mandatory correctness grading (replay must reuse matching saved results).
    GRADE_MODE = os.environ.get('APPS_GRADE', 'required').strip().lower()
    if GRADE_MODE != 'required':
        raise ValueError('APPS_GRADE must be required; remove stale auto/off settings.')
    ENABLE_LOCAL_OFFICIAL_TESTS = MODE!='replay'
    GRADER_STATUS='pending' if ENABLE_LOCAL_OFFICIAL_TESTS else 'replay_existing_results'
    GRADER_SETUP_ERROR=None

    # Sanity-check the benchmark tests against their own reference solutions.
    # Reference failure is UNKNOWN; tasks without a supplied reference are still graded against APPS tests.
    VALIDATE_REFERENCE_TESTS = True
    # Reference validation depends on the task and this machine's grader, not on the model, so its results
    # are shared by all models (and later runs) on this machine instead of being recomputed per model.
    # Only definite results (pass/fail) are shared; grader errors and watchdog timeouts are retried.
    REFERENCE_CACHE_SHARED = os.environ.get('APPS_SHARED_REFERENCE_CACHE', '1') == '1'
    # Preserve whole candidate, including stdin/stdout and main guards.
    SANITIZE_GENERATED_CODE = False
    PROMPT_FORMAT = 'apps_question_starter_io_contract'
    # Not used in one-pass evaluation (kept for schema compatibility).
    PUBLIC_GRADER_COMMAND = None
    PUBLIC_GRADER_TIMEOUT_S = 45
    PUBLIC_FEEDBACK_CSV = ROOT / 'public_feedback.csv'
    # Official results: task_id, code_sha256, official_pass (written by local grading)
    OFFICIAL_RESULTS_CSV = OUT / 'official_test_results.csv'

    GRID_CARBON_G_PER_KWH = None      # [R2] gCO2e/kWh for the actual grid and period
    GRID_WATER_L_PER_KWH = None       # [R3] L/kWh, offsite (electricity generation)
    ONSITE_WUE_L_PER_KWH_IT = None    # [R3] facility onsite cooling; not for a desktop
    PUE = 1.0                         # change only with documented facility data
    REGION = 'NOT_CONFIGURED'
    FACTOR_SOURCE = 'NOT_CONFIGURED'

    # =================== APPS TEST SPLIT =========================
    from datasets import load_dataset
    DATASET_ID = 'metr-evals/apps'  # parquet mirror of original APPS
    DATASET_REVISION = os.environ.get('APPS_DATASET_REVISION', 'main')
    DATASET_URL = 'https://huggingface.co/datasets/' + DATASET_ID
    LEVELS = {1: 'Beginner', 2: 'Intermediate', 3: 'Advanced'}
    NATIVE_LEVELS = {'introductory': 1, 'interview': 2, 'competition': 3}
    COMPLEXITY_LEVELS = [1, 2, 3]
    ds = load_dataset(DATASET_ID, split='test', revision=DATASET_REVISION)
    def parse_json_field(value, default):
        if value is None or value == '':
            return default
        return json.loads(value) if isinstance(value, str) else value

    records = []
    for item in ds:
        difficulty = str(item['difficulty']).lower().strip()
        if difficulty not in NATIVE_LEVELS:
            raise ValueError(f'Unexpected APPS difficulty: {difficulty}')
        io = parse_json_field(item.get('input_output'), {})
        if not isinstance(io, dict):
            raise ValueError(f'Invalid tests for APPS {item["problem_id"]}')
        inputs, outputs = io.get('inputs', []), io.get('outputs', [])
        if not isinstance(inputs, list) or not isinstance(outputs, list) or len(inputs) != len(outputs) or not inputs:
            raise ValueError(f'Missing or mismatched APPS tests: {item["problem_id"]}')
        refs = parse_json_field(item.get('solutions'), [])
        refs = [x for x in refs if isinstance(x, str) and x.strip()] if isinstance(refs, list) else []
        starter = str(item.get('starter_code') or '').strip()
        fn = io.get('fn_name')
        question = str(item['question']).strip()
        if fn:
            contract = f'Implement the required callable {fn}. Preserve the starter signature/class when provided. Return the answer; do not read stdin.'
        else:
            contract = 'Write a complete Python program reading standard input and printing the required output to standard output.'
        prompt = question + ('\n\nStarter code:\n' + starter if starter else '') + '\n\n' + contract + '\nInclude required imports. Output Python code only.'
        records.append(dict(task_id=str(item['problem_id']), name=fn or '', problem=question,
                            native_difficulty=difficulty, complexity=NATIVE_LEVELS[difficulty],
                            complexity_level=LEVELS[NATIVE_LEVELS[difficulty]],
                            topic='not_provided', problem_type='call_based' if fn else 'standard_input',
                            input_output=io, tests=inputs, canonical_solution=refs[0] if refs else '',
                            reference_available=bool(refs), source_url=item.get('url') or '', prompt=prompt))
    tasks = pd.DataFrame(records)
    if len(tasks)!=5000 or not tasks['task_id'].is_unique:
        raise ValueError(f'Expected 5,000 unique APPS test problems, got {len(tasks)}')
    actual_distribution = {int(k):int(v) for k,v in tasks.groupby('complexity').size().items()}
    if actual_distribution != {1:1000,2:3000,3:1000}:
        raise ValueError(f'Unexpected APPS test difficulty distribution: {actual_distribution}')
    # Hash the exact benchmark content so another machine can verify the same data.
    digest = hashlib.sha256()
    for record in sorted(records,key=lambda r:r['task_id']):
        digest.update(json.dumps(record,sort_keys=True,ensure_ascii=False).encode('utf-8')+b'\n')
    DATASET_SHA256 = digest.hexdigest()
    if IMPORT_RESULTS_ONLY and (OUT/'metadata.json').is_file():
        prior = json.loads((OUT/'metadata.json').read_text(encoding='utf-8'))
        if prior.get('dataset_sha256') != DATASET_SHA256:
            raise ValueError('APPS dataset content changed; use the original APPS_DATASET_REVISION before regrade/replay.')
    tasks['task_sha256'] = [hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest() for r in records]
    del records, ds

    SAMPLE_COUNTS = {k:0 for k in actual_distribution}
    # Near-balanced until a difficulty level is exhausted; full selection keeps native counts.
    for _ in range(MAX_TASKS):
        eligible = [k for k in COMPLEXITY_LEVELS if SAMPLE_COUNTS[k]<actual_distribution[k]]
        k = min(eligible,key=lambda x:(SAMPLE_COUNTS[x],x))
        SAMPLE_COUNTS[k]+=1

    def save_complexity_distribution(frame, filename):
        table = (frame.groupby(['complexity', 'complexity_level']).size()
                 .reset_index(name='total_tasks').sort_values('complexity'))
        table['percentage'] = (100 * table['total_tasks'] / len(frame)).round(2)
        table.to_csv(OUT / filename, index=False)
        print(filename + ':')
        print(table.to_string(index=False))

    save_complexity_distribution(tasks, 'dataset_complexity_summary.csv')
    tasks = tasks[tasks['complexity'].isin(COMPLEXITY_LEVELS)].sort_values(['complexity','task_id'])
    manifest_override=os.environ.get('APPS_TASK_MANIFEST')
    manifest_source=Path(manifest_override).expanduser().resolve() if manifest_override else None
    if IMPORT_RESULTS_ONLY or (RESUME and (OUT/'task_manifest.csv').is_file()):
        saved_manifest=OUT/'task_manifest.csv'
        if saved_manifest.is_file():
            manifest_source=saved_manifest
        else:
            raise FileNotFoundError(f'Original task manifest missing: {saved_manifest}; cannot safely regrade a different task sample.')
    if manifest_source is not None:
        if not manifest_source.is_file():
            raise FileNotFoundError(f'Task manifest not found: {manifest_source}')
        previous_manifest=pd.read_csv(manifest_source,dtype={'task_id':str})
        if 'task_id' not in previous_manifest or previous_manifest['task_id'].isna().any() or previous_manifest['task_id'].duplicated().any():
            raise ValueError('Manifest must contain unique nonempty task_id values')
        task_ids=previous_manifest['task_id'].astype(str).tolist()
        if not IMPORT_RESULTS_ONLY and len(task_ids)!=MAX_TASKS:
            raise ValueError(f'Manifest contains {len(task_ids)} tasks; requested {MAX_TASKS}. Set APPS_TASKS to match.')
        if missing_ids:=set(task_ids)-set(tasks['task_id']):
            raise ValueError(f'Task manifest IDs absent in benchmark: {sorted(missing_ids)}')
        tasks=tasks.set_index('task_id',drop=False).loc[task_ids].reset_index(drop=True)
        if 'task_sha256' in previous_manifest and previous_manifest['task_sha256'].tolist() != tasks['task_sha256'].tolist():
            raise ValueError('Task content differs from manifest; use original APPS dataset revision.')
        MAX_TASKS=len(tasks)
        SAMPLE_COUNTS={int(k):int(v) for k,v in tasks.groupby('complexity').size().items()}
        print('Reusing exact task identities and order from:',manifest_source)
    else:
        if sum(SAMPLE_COUNTS.values()) != MAX_TASKS:
            raise ValueError(f'SAMPLE_COUNTS sums to {sum(SAMPLE_COUNTS.values())}, not MAX_TASKS={MAX_TASKS}')
        # Deterministic first tasks within each difficulty, ordered by numeric problem ID.
        groups = [tasks[tasks['complexity'] == level]
                  .sort_values('task_id', key=lambda ids: ids.map(int))
                  .head(SAMPLE_COUNTS[level]) for level in COMPLEXITY_LEVELS]
        tasks = pd.concat(groups, ignore_index=True)
        assert len(tasks) == MAX_TASKS
    tasks = tasks.reset_index(drop=True)
    if tasks.empty:
        raise ValueError('No tasks selected; check COMPLEXITY_LEVELS and MAX_TASKS')
    if MAX_TASKS == 999 and tasks.groupby('complexity').size().to_dict() != {1:333, 2:333, 3:333}:
        raise ValueError('Expected exactly 333 tasks per complexity level for the 999-task experiment.')
    if MAX_TASKS == 5000 and tasks.groupby('complexity').size().to_dict() != {1:1000, 2:3000, 3:1000}:
        raise ValueError('Expected the full APPS test split: 1,000 introductory, 3,000 interview, 1,000 competition.')
    save_complexity_distribution(tasks, 'selected_complexity_summary.csv')
    benchmark_status = 'APPS_2021_test'
    benchmark_source = DATASET_URL
    tasks[['task_id','complexity','complexity_level','native_difficulty','topic','problem_type','reference_available','source_url','task_sha256']].to_csv(OUT / 'task_manifest.csv', index=False)
    print(tasks.groupby('complexity_level').size())
    print('APPS tasks:', len(tasks))
    # Balanced, seeded order for the heavier analyses (detail files, ablations, circuits, probes, energy).
    # tasks is sorted by difficulty, so "the first N" would all be introductory. Each level is shuffled
    # (seeded) and the levels are taken in turn (1,2,3,1,2,3,...), so a prefix of N tasks has N/3 per level
    # (the full split has 3x more interview tasks; once introductory and competition run out at rank 3,000,
    # the remaining 2,000 interview tasks follow). It depends only on the task IDs and SEED: identical on every
    # GPU and in replay/regrade. Written to its own file so task_manifest.csv (and the manifest hash that
    # compare mode matches runs on) stays exactly as before.
    _rng_subset = np.random.default_rng(SEED + 7)
    _keys = []
    for _lvl, _g in tasks.groupby('complexity', sort=True):
        _ids = _rng_subset.permutation(np.array(sorted(_g['task_id'].astype(str), key=int)))
        _keys += [(j, int(_lvl), str(t)) for j, t in enumerate(_ids)]
    SUBSET_RANK = {t: i for i, (_, _, t) in enumerate(sorted(_keys))}
    pd.DataFrame({'task_id': list(SUBSET_RANK), 'subset_rank': list(SUBSET_RANK.values())}) \
        .merge(tasks[['task_id', 'complexity_level']].astype({'task_id': str}), on='task_id') \
        .to_csv(OUT / 'task_subset_order.csv', index=False)
    # Reject changed experiment settings for checkpoints created by this version.
    settings = {k:v for k,v in globals().copy().items() if k.isupper() and k.startswith(('MI_', 'CE_', 'CIRCUIT_', 'PROBE_', 'SAE_', 'DAME_', 'GRADING_')) and k not in ('CE_PROFILE_ID', 'CE_PROGRESS_EVERY') and isinstance(v,(str,int,float,bool,list,tuple,type(None)))}
    settings.update(model=MODEL_ID, revision=MODEL_REVISION, dataset=DATASET_SHA256,
                    manifest=tasks['task_sha256'].tolist(), gpu=GPU_FOLDER,
                    max_new_tokens=MAX_NEW_TOKENS, seed=SEED, greedy_strict=GREEDY_STRICT,
                    code_extraction=CODE_EXTRACTION, pass_policy=PASS_AT_1_POLICY,
                    torch=str(torch.__version__), cuda=str(torch.version.cuda), transformers=str(transformers.__version__))
    settings = json.loads(json.dumps(settings, default=str))
    config_path=OUT/'resume_config.json'
    if RESUME:
        if config_path.exists() and json.loads(config_path.read_text()) != settings:
            old_settings = json.loads(config_path.read_text())
            changed = sorted(k for k in set(old_settings) | set(settings) if old_settings.get(k) != settings.get(k))
            # Analysis settings only act after generation. If they changed before any diagnostics were saved,
            # the saved generations stay valid: keep them and apply the new analysis settings.
            # Grader settings only act at grading, the last step: they may change until grading has started.
            analysis_keys = [k for k in changed if k.startswith(('MI_', 'CE_', 'CIRCUIT_', 'PROBE_', 'SAE_', 'DAME_'))]
            grading_keys = [k for k in changed if k.startswith('GRADING_')]
            other_keys = [k for k in changed if k not in analysis_keys and k not in grading_keys]
            diagnostics_started = (bool(saved_records(OUT/'diagnostics_checkpoint.jsonl'))
                                   or any(OUT.glob('resume_v7_*.json')))
            grading_started = OFFICIAL_RESULTS_CSV.is_file()
            if not other_keys and not (analysis_keys and diagnostics_started) and not (grading_keys and grading_started):
                log_event('RESUME: analysis/grader settings changed before those steps started; saved generations are kept '
                          'and the new settings apply: ' + ', '.join(changed), 'RESUME')
                atomic_json(settings, config_path)
            else:
                raise ValueError(
                    f'Resume configuration changed: {", ".join(changed)}. Generation/grading settings must match the '
                    f'saved run; use APPS_NEW_RUN=1 for a new run. To keep the generations and redo only the analyses '
                    f'with new settings, first move diagnostics_checkpoint.jsonl, mi_replay/, component_energy/, '
                    f'circuits/, probes/, resume_v7_*.json and resume_component_profile.json out of {OUT}.')
        if not config_path.exists():
            if (OUT/'all_attempts.jsonl').exists():
                print('Adopting legacy checkpoint: verify original hardware, dependencies and settings manually.', flush=True)
            atomic_json(settings, config_path)
        profiles = {str(x.get('component_energy_profile_dir')) for x in saved_records(OUT/'diagnostics_checkpoint.jsonl') if x.get('component_energy_profile_dir')}
        if len(profiles)==1:
            CE_PROFILE_ID=Path(next(iter(profiles))).name
        elif len(profiles)>1:
            raise ValueError('Multiple legacy component profiles; reconcile before resuming.')
        profile_pointer=OUT/'resume_component_profile.json'
        if profile_pointer.exists():
            CE_PROFILE_ID=json.loads(profile_pointer.read_text())['profile_id']
        else:
            atomic_json({'profile_id':CE_PROFILE_ID}, profile_pointer)


    # ==================== MODEL LOAD =============================
    torch.manual_seed(SEED)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    tokenizer = model = None
    model_info={}
    generation_info={}


    def load_model():
        global tokenizer, model
        if REQUIRE_CUDA and device != 'cuda':
            raise RuntimeError('REQUIRE_CUDA=True but no GPU is visible to PyTorch.')
        print('Device:', device, '| PyTorch:', torch.__version__, '| transformers:',
              transformers.__version__, '| codecarbon:', codecarbon.__version__,
              '| trust_remote_code:', TRUST_REMOTE_CODE)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                                  trust_remote_code=TRUST_REMOTE_CODE)
        try:
            loaded = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=dtype,
                                                          trust_remote_code=TRUST_REMOTE_CODE)
        except TypeError:  # older transformers
            loaded = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, torch_dtype=dtype,
                                                          trust_remote_code=TRUST_REMOTE_CODE)
        model = loaded.to(device).eval()
        if device == 'cuda':
            unexpected = {str(p.dtype) for p in model.parameters() if p.is_floating_point() and p.dtype != torch.float16}
            if unexpected:
                raise RuntimeError(f'FP16 comparison requires floating model parameters to be FP16; found {sorted(unexpected)}')
        print('Loaded model dtype:', model.dtype, flush=True)
        if device == 'cuda':
            total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
            weights_gib = sum(p.numel()*p.element_size() for p in model.parameters()) / 2**30
            print(f'GPU memory: {total_gib:.1f} GiB total; fp16 weights {weights_gib:.2f} GiB; '
                  f'low-VRAM mode {"ON" if LOW_VRAM else "off"}; circuit caches on {CIRCUIT_CACHE_DEVICE}', flush=True)
            if total_gib < 7.5 and not LOW_VRAM:
                log_event(f'This GPU has {total_gib:.1f} GiB. Set APPS_LOW_VRAM=1 (results unchanged) so circuit caches '
                          'live in CPU RAM; otherwise long tasks may be skipped for lack of GPU memory.', 'MEMORY')
        # Fail before measurement if the new architecture cannot expose the
        # decoder hooks required by mechanistic replay.
        if ENABLE_MI:
            layers = getattr(getattr(model, 'model', None), 'layers', None)
            if layers is None:
                layers = getattr(getattr(model, 'transformer', None), 'h', None)
            if layers is None or not len(layers):
                raise RuntimeError(f'Model {MODEL_ID} does not expose required decoder/attention hooks.')
        # Configuration-level model provenance; requires no data transfer and is outside measurement.
        params=list(model.parameters())
        model_info.update(parameter_count=sum(p.numel() for p in params),
                          parameter_bytes=sum(p.numel()*p.element_size() for p in params),
                          requires_grad_parameter_count=sum(p.numel() for p in params if p.requires_grad),
                          num_hidden_layers=getattr(model.config,'num_hidden_layers',None),
                          num_attention_heads=getattr(model.config,'num_attention_heads',None),
                          num_key_value_heads=getattr(model.config,'num_key_value_heads',None),
                          hidden_size=getattr(model.config,'hidden_size',None),
                          resolved_model_revision=getattr(model.config,'_commit_hash',None),
                          model_config_sha256=hashlib.sha256(model.config.to_json_string().encode()).hexdigest(),
                          attn_implementation_at_load=getattr(model.config,'_attn_implementation',None))
        # What greedy decoding actually applies: the model's generation_config plus this script's arguments.
        gc = getattr(model, 'generation_config', None)
        gc_dict = gc.to_dict() if gc is not None else {}
        rp = 1.0 if GREEDY_STRICT else (gc_dict.get('repetition_penalty') or 1.0)
        ngram = 0 if GREEDY_STRICT else (gc_dict.get('no_repeat_ngram_size') or 0)
        generation_info.update(model_generation_config=gc_dict,
                               call_arguments={k: v for k, v in generation_kwargs().items() if k != 'pad_token_id'},
                               greedy_strict=GREEDY_STRICT, effective_repetition_penalty=float(rp),
                               effective_no_repeat_ngram_size=int(ngram),
                               scope='do_sample=False: temperature/top_p/top_k unused; logits processors still apply')
        if float(rp) != 1.0 or int(ngram):
            log_event(f'Greedy decoding uses repetition_penalty={rp}, no_repeat_ngram_size={ngram} from the model\'s '
                      'generation_config; teacher-forced replay scores raw logits. Set GREEDY_STRICT=1 to disable.',
                      'GENERATION')


    def generation_kwargs():
        """One set of decoding arguments for warm-up, measured and telemetry generations."""
        kw = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        if GREEDY_STRICT:
            kw.update(repetition_penalty=1.0, no_repeat_ngram_size=0)
        return kw


    def numerics_info():
        """Library settings that change floating-point results across platforms (recorded, never changed).
        The SDPA flags say which kernels were allowed, not which one PyTorch picked."""
        info = {'dtype': str(dtype), 'device': device}
        def put(key, fn):
            try:
                info[key] = fn()
            except Exception as exc:
                info[key] = f'unavailable: {type(exc).__name__}'
        put('float32_matmul_precision', torch.get_float32_matmul_precision)
        put('cuda_matmul_allow_tf32', lambda: torch.backends.cuda.matmul.allow_tf32)
        put('cudnn_allow_tf32', lambda: torch.backends.cudnn.allow_tf32)
        put('cuda_matmul_allow_fp16_reduced_precision_reduction',
            lambda: torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
        put('cuda_matmul_allow_bf16_reduced_precision_reduction',
            lambda: torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        put('sdpa_flash_enabled', torch.backends.cuda.flash_sdp_enabled)
        put('sdpa_mem_efficient_enabled', torch.backends.cuda.mem_efficient_sdp_enabled)
        put('sdpa_math_enabled', torch.backends.cuda.math_sdp_enabled)
        put('sdpa_cudnn_enabled', torch.backends.cuda.cudnn_sdp_enabled)
        put('cudnn_version', torch.backends.cudnn.version)
        put('cudnn_deterministic', lambda: torch.backends.cudnn.deterministic)
        put('cudnn_benchmark', lambda: torch.backends.cudnn.benchmark)
        put('deterministic_algorithms', torch.are_deterministic_algorithms_enabled)
        put('attn_implementation', lambda: getattr(model.config, '_attn_implementation', None) if model is not None else None)
        if device == 'cuda':
            put('compute_capability', lambda: '.'.join(map(str, torch.cuda.get_device_capability(0))))
        for var in ('CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE', 'CUDA_LAUNCH_BLOCKING', 'PYTORCH_CUDA_ALLOC_CONF'):
            info[f'env_{var}'] = os.environ.get(var)
        return info



    def sync():
        if device == 'cuda':
            torch.cuda.synchronize()


    def kv_cache_info(input_tokens, generated_tokens):
        """Analytic KV-cache size for standard/grouped-query attention (K and V, every layer)."""
        cfg = model.config
        kv_heads = getattr(cfg, 'num_key_value_heads', None) or (1 if getattr(cfg, 'multi_query', False) else cfg.num_attention_heads)
        head_dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
        per_tok = 2 * cfg.num_hidden_layers * kv_heads * head_dim * next(model.parameters()).element_size()
        cached = int(input_tokens) + max(int(generated_tokens) - 1, 0)  # last token is never fed back
        window = getattr(cfg, 'sliding_window', None)
        if window and getattr(cfg, 'use_sliding_window', False):
            cached = min(cached, int(window))
        return {'kv_bytes_per_token': per_tok, 'kv_heads': kv_heads, 'kv_head_dim': head_dim,
                'kv_cache_prefill_mib': per_tok * int(input_tokens) / 2**20,
                'kv_cache_final_mib': per_tok * cached / 2**20,
                'kv_cache_enabled': bool(getattr(model.generation_config, 'use_cache', True))}


    # ==================== MEASUREMENT ============================
    def numeric(log_row, field):
        if field not in log_row.index:
            return np.nan
        try:
            x = float(log_row[field])
            return x if np.isfinite(x) else np.nan
        except (ValueError, TypeError):
            return np.nan


    def power_from_wh(energy_wh, seconds):
        if pd.notna(energy_wh) and pd.notna(seconds) and seconds > 0:
            return 3600.0 * energy_wh / seconds
        return np.nan


    HARDWARE_FIELDS = ('codecarbon_version', 'tracking_mode', 'cpu_model', 'cpu_count', 'gpu_model',
                       'gpu_count', 'ram_total_size', 'os', 'python_version', 'country_name', 'region')
    hardware_info = {}


    def make_tracker(prefix, name):
        return EmissionsTracker(
            project_name=f'qwen_apps_{prefix}', output_dir=str(RAW_DIR.resolve()),
            output_file=name, save_to_file=True, measure_power_secs=MEASURE_POWER_SECS,
            tracking_mode='machine', pue=1.0, log_level='error')


    def codecarbon_measure(fn, *args, prefix='workflow'):
        """One non-nested CodeCarbon run in its own CSV file."""
        name = f'{RUN_ID}_{prefix}_{uuid.uuid4().hex}.csv'
        tracker = make_tracker(prefix, name)
        sync()
        tracker.start()
        start = time.perf_counter()
        try:
            result = fn(*args)
        finally:
            sync()
            wall_seconds = time.perf_counter() - start
            tracker.stop()
        path = RAW_DIR / name
        if not path.exists():
            raise RuntimeError(f'CodeCarbon did not write a CSV: {path}')
        log = pd.read_csv(path)
        if log.empty:
            raise RuntimeError(f'Empty CodeCarbon CSV: {path}')
        raw = log.iloc[-1]  # one file per run; rows are cumulative within the run
        if not hardware_info:
            hardware_info.update({k: (None if pd.isna(raw.get(k)) else str(raw.get(k)))
                                  for k in HARDWARE_FIELDS if k in raw.index})
        seconds = numeric(raw, 'duration')
        seconds = seconds if pd.notna(seconds) and seconds > 0 else np.nan
        energy_wh = numeric(raw, 'energy_consumed') * 1000
        m = {
            f'{prefix}_codecarbon_csv': str(path.resolve()),
            f'{prefix}_codecarbon_run_id': None if pd.isna(raw.get('run_id')) else str(raw.get('run_id')),
            f'{prefix}_wall_time_s': wall_seconds,
            f'{prefix}_duration_s': seconds,
            f'{prefix}_energy_wh': energy_wh,
            f'{prefix}_avg_power_w': power_from_wh(energy_wh, seconds),
        }
        comps = []
        for c in ('cpu', 'gpu', 'ram'):
            e = numeric(raw, f'{c}_energy') * 1000
            m[f'{prefix}_{c}_energy_wh'] = e
            m[f'{prefix}_{c}_avg_power_w'] = power_from_wh(e, seconds)
            m[f'{prefix}_{c}_reported_power_w'] = numeric(raw, f'{c}_power')  # diagnostic only
            comps.append(e)
        complete = all(pd.notna(v) for v in comps)
        m[f'{prefix}_components_complete'] = complete
        m[f'{prefix}_components_sum_energy_wh'] = sum(comps) if complete else np.nan
        return result, m


    SYSTEM_MESSAGE = 'Solve the programming problem in Python. Follow the requested input/output contract. Output only Python code.'


    def tokenize_prompt(prompt):
        """Chat template where the tokenizer has one (system text merged into the user turn for DeepSeek, and
        for templates that reject a system role, e.g. Gemma); plain text for base models without a template.
        The format used is recorded in model_info['prompt_format']."""
        merged = [{'role': 'user', 'content': SYSTEM_MESSAGE + '\n\n' + prompt}]
        if getattr(tokenizer, 'chat_template', None):
            def apply(msgs):
                return tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt',
                                                     return_dict=True).to(device)
            if MODEL_ID.lower().startswith(('deepseek-ai/deepseek-coder-', 'infly/opencoder-')):
                model_info['prompt_format'] = 'chat_template_system_merged'
                return apply(merged)
            try:
                out = apply([{'role': 'system', 'content': SYSTEM_MESSAGE}, {'role': 'user', 'content': prompt}])
                model_info['prompt_format'] = 'chat_template'
                return out
            except Exception as exc:
                if 'system' not in str(exc).lower():
                    raise
                model_info['prompt_format'] = 'chat_template_system_merged'
                return apply(merged)
        model_info['prompt_format'] = 'plain_completion_no_chat_template'
        return tokenizer(SYSTEM_MESSAGE + '\n\n' + prompt + '\n', return_tensors='pt').to(device)


    def inference_only(batch):
        """Only model.generate is tracked; the batch is prepared before the tracker starts."""
        with torch.inference_mode():
            tokens = model.generate(**batch, **generation_kwargs())
        sync()
        return int(tokens.shape[-1] - batch['input_ids'].shape[-1])


    FENCE = re.compile(r'```[^\n]*\n(.*?)(?:```|\Z)', re.S)


    def _compiles(code):
        try:
            compile(code, '<candidate>', 'exec')
            return True
        except (SyntaxError, ValueError):
            return False


    def select_code(response, target_name=None):
        """Return (code, method). Prefers the fenced block that defines the task's target
    function/class, so a leading `pip install` or usage-example block is not graded
    in place of the solution. Never edits the code inside a block."""
        response = str(response)
        blocks = [m.group(1).strip() for m in FENCE.finditer(response)]
        blocks = [b for b in blocks if b]
        if not blocks:
            return response.strip(), 'no_fence_raw_response'
        if CODE_EXTRACTION == 'first_block' or len(blocks) == 1:
            return blocks[0], 'first_block'
        if target_name:
            target = re.compile(rf'^\s*(?:async\s+def|def|class)\s+{re.escape(str(target_name))}\b', re.M)
            for b in blocks:
                if target.search(b) and _compiles(b):
                    return b, 'block_defining_target'
        if not target_name:
            for b in blocks:
                if _compiles(b):
                    return b, 'first_compiling_program_block'
        any_def = re.compile(r'^\s*(?:async\s+def|def|class)\s+\w+', re.M)
        for b in blocks:
            if any_def.search(b) and _compiles(b):
                return b, 'first_compiling_definition_block'
        return blocks[0], 'first_block_fallback'


    def extract_code(response):
        match = FENCE.search(response)
        return (match.group(1) if match else response).strip()


    def generate(prompt):
        """Tracked workflow: tokenize + generate + decode + extract."""
        batch = tokenize_prompt(prompt)
        length = int(batch['input_ids'].shape[-1])
        sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**batch, **generation_kwargs())
        sync()
        generation_s = time.perf_counter() - t0
        continuation = output[0][length:]
        n_new = int(continuation.numel())
        response = tokenizer.decode(continuation, skip_special_tokens=True)
        return {'code': extract_code(response), 'input_tokens': length, 'generated_tokens': n_new,
                'truncated': n_new >= MAX_NEW_TOKENS, 'generation_s': generation_s, 'raw_response': response,
                '_prompt_ids': batch['input_ids'][0].detach(), '_generated_ids': continuation.detach()}


    def warm_up():
        """Full-length generations inside a throwaway tracker; all discarded."""
        warm_prompt = tasks['prompt'].iloc[0]
        for _ in range(WARMUP_RUNS):
            _, warm = codecarbon_measure(generate, warm_prompt, prefix='warmup')
            Path(warm['warmup_codecarbon_csv']).unlink(missing_ok=True)
        hardware_info.clear()  # re-read from the first measured run
        print(f'Warm-up complete ({WARMUP_RUNS} runs, not recorded). Warm-up code is not executed.')


    def impact(energy_wh):
        kwh = energy_wh / 1000 if pd.notna(energy_wh) else np.nan
        grid_kwh = kwh * PUE
        carbon = grid_kwh * GRID_CARBON_G_PER_KWH if GRID_CARBON_G_PER_KWH is not None else np.nan
        offsite = grid_kwh * GRID_WATER_L_PER_KWH if GRID_WATER_L_PER_KWH is not None else np.nan
        onsite = kwh * ONSITE_WUE_L_PER_KWH_IT if ONSITE_WUE_L_PER_KWH_IT is not None else np.nan
        return {'carbon_gco2e': carbon, 'offsite_water_l': offsite, 'onsite_water_l': onsite,
                'combined_water_l': offsite + onsite if pd.notna(offsite) and pd.notna(onsite) else np.nan}


    def code_hash(code):
        return hashlib.sha256(code.encode('utf-8')).hexdigest()


    # ===================== CORRECTNESS SOURCES =====================
    def parse_pass(value):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        v = str(value).strip().lower()
        if v in ('true', '1', '1.0', 'yes', 'pass', 'passed'):
            return True
        if v in ('false', '0', '0.0', 'no', 'fail', 'failed'):
            return False
        return None


    def load_code_keyed(path, value_cols):
        """Results keyed by (task_id, code_sha256): they depend only on task and code."""
        cols = ['task_id', 'code_sha256'] + value_cols
        if not path.is_file():
            return pd.DataFrame(columns=cols)
        f = pd.read_csv(path)
        missing = set(cols) - set(f.columns)
        if missing:
            raise ValueError(f'{path} missing columns {sorted(missing)}. Results must carry '
                             'code_sha256 from all_attempts.csv so they match the exact code evaluated.')
        f = f[cols].copy()
        f['task_id'] = f['task_id'].astype(str)
        f['code_sha256'] = f['code_sha256'].astype(str).str.strip().str.lower()
        if f.duplicated(['task_id', 'code_sha256']).any():
            raise ValueError(f'Duplicate task_id/code_sha256 rows in {path}')
        return f


    manual_feedback = load_code_keyed(PUBLIC_FEEDBACK_CSV, ['public_pass', 'public_feedback'])
    feedback_lookup = {(r['task_id'], r['code_sha256']): r for r in manual_feedback.to_dict('records')}


    def get_public_result(task_id, repetition, attempt, code, sha):
        """Public feedback only (unused in one-pass mode). Never executes code."""
        if PUBLIC_GRADER_COMMAND is not None:
            if not isinstance(PUBLIC_GRADER_COMMAND, (list, tuple)) or not PUBLIC_GRADER_COMMAND:
                raise ValueError('PUBLIC_GRADER_COMMAND must be a nonempty argument list')
            payload = {'task_id': task_id, 'repetition': repetition, 'attempt': attempt,
                       'code': code, 'code_sha256': sha}
            try:
                proc = subprocess.run(list(PUBLIC_GRADER_COMMAND), input=json.dumps(payload), text=True,
                                      capture_output=True, timeout=PUBLIC_GRADER_TIMEOUT_S, check=False)
            except subprocess.TimeoutExpired:
                return None, 'Grader timeout; outcome unknown', 'grader_timeout'
            if proc.returncode != 0:
                return None, 'Grader failed: ' + proc.stderr[-500:], 'grader_error'
            try:
                result = json.loads(proc.stdout)
            except json.JSONDecodeError:
                return None, 'Grader returned invalid JSON', 'grader_error'
            passed = parse_pass(result.get('passed'))
            tests_run = result.get('tests_run')
            if isinstance(tests_run, (int, float)) and tests_run <= 0:
                passed = None
            feedback = str(result.get('feedback', ''))[-1400:]
            return passed, feedback, 'external_public_tests' if passed is not None else 'grader_unknown'
        hit = feedback_lookup.get((str(task_id), sha))
        if hit is not None:
            return parse_pass(hit['public_pass']), str(hit['public_feedback'])[-1400:], 'feedback_csv'
        return None, 'No public feedback for this exact code', 'pending_external_public_test'


    # ==================== GPU PHASE TELEMETRY ====================
    def nv_safe(fn, *args):
        try:
            return fn(*args)
        except (pynvml.NVMLError, AttributeError, TypeError, NotImplementedError):
            return None


    def gpu_handle():
        pynvml.nvmlInit()
        props = torch.cuda.get_device_properties(0)
        uid = os.environ.get('NVML_GPU_UUID') or getattr(props, 'uuid', None)
        if uid is None:
            raise RuntimeError('Set NVML_GPU_UUID to the physical CUDA GPU UUID from nvidia-smi -L')
        uid = str(uid)
        if not uid.startswith('GPU-'):
            uid = 'GPU-' + uid
        return pynvml.nvmlDeviceGetHandleByUUID(uid)


    IDLE_BASELINE = {}

    def measure_idle_baseline():
        """Median idle power and counter-based idle power, once per model, after warm-up."""
        if device != 'cuda' or IDLE_BASELINE_SECONDS <= 0:
            return
        sync(); torch.cuda.empty_cache(); time.sleep(2.0)
        h = gpu_handle()
        try:
            e0 = nv_safe(pynvml.nvmlDeviceGetTotalEnergyConsumption, h); t0 = time.perf_counter(); powers = []
            while time.perf_counter() - t0 < IDLE_BASELINE_SECONDS:
                p = nv_safe(pynvml.nvmlDeviceGetPowerUsage, h)
                if p is not None:
                    powers.append(p / 1000)
                time.sleep(0.05)
            e1 = nv_safe(pynvml.nvmlDeviceGetTotalEnergyConsumption, h); dt = time.perf_counter() - t0
        finally:
            pynvml.nvmlShutdown()
        IDLE_BASELINE.update(
            idle_power_sampled_w=float(np.median(powers)) if powers else np.nan,
            idle_power_counter_w=((e1 - e0) / 1000 / dt) if e0 is not None and e1 is not None and e1 >= e0 and dt > 0 else np.nan,
            idle_baseline_seconds=dt)
        print('GPU idle baseline:', {k: round(v, 2) for k, v in IDLE_BASELINE.items()}, flush=True)


    def gpu_diagnostic(prompt, task_id, rep, attempt):
        h = gpu_handle()
        batch = tokenize_prompt(prompt)
        samples = []
        stop = threading.Event()
        def energy():
            x = nv_safe(pynvml.nvmlDeviceGetTotalEnergyConsumption, h)
            return None if x is None else x / 1000
        def nv_optional(name,*args):
            func=getattr(pynvml,name,None)
            return nv_safe(func,*args) if func is not None else None
        def process_snapshot():
            processes={}
            for api in ('nvmlDeviceGetComputeRunningProcesses','nvmlDeviceGetGraphicsRunningProcesses'):
                records=nv_optional(api,h)
                if records is not None:
                    for proc in records:
                        mem=getattr(proc,'usedGpuMemory',None)
                        if not isinstance(mem,int) or mem<0 or mem>=2**63: mem=None
                        processes[int(proc.pid)]={'pid':int(proc.pid),'used_gpu_memory_mib':mem/2**20 if mem is not None else None}
            return list(processes.values())
        processes_before=process_snapshot()
        driver=nv_optional('nvmlSystemGetDriverVersion')
        device_uuid=nv_optional('nvmlDeviceGetUUID',h)
        power_limit=nv_optional('nvmlDeviceGetPowerManagementLimit',h)
        def sample():
            t = time.perf_counter()
            u = nv_safe(pynvml.nvmlDeviceGetUtilizationRates, h)
            m = nv_safe(pynvml.nvmlDeviceGetMemoryInfo, h)
            p = nv_safe(pynvml.nvmlDeviceGetPowerUsage, h)
            return dict(timestamp_s=t, power_w=None if p is None else p/1000,
                        gpu_util_pct=None if u is None else u.gpu,
                        memory_util_pct=None if u is None else u.memory,
                        vram_mib=None if m is None else m.used/2**20,
                        temperature_c=nv_safe(pynvml.nvmlDeviceGetTemperature,h,pynvml.NVML_TEMPERATURE_GPU),
                        core_clock_mhz=nv_safe(pynvml.nvmlDeviceGetClockInfo,h,pynvml.NVML_CLOCK_GRAPHICS),
                        memory_clock_mhz=nv_safe(pynvml.nvmlDeviceGetClockInfo,h,pynvml.NVML_CLOCK_MEM),
                        energy_counter_j=energy(),
                        performance_state=nv_optional('nvmlDeviceGetPerformanceState',h),
                        clock_event_reasons=nv_optional('nvmlDeviceGetCurrentClocksThrottleReasons',h))
        # Native NVML power samples (~20 ms on recent GPUs); readings are attributed to the interval before them.
        nvml_power_samples = []; last_seen = [0]
        def sample_value(value, value_type):
            field = {0: 'dVal', 1: 'uiVal', 2: 'ulVal', 3: 'ullVal', 4: 'sllVal'}.get(int(value_type))
            return None if field is None else float(getattr(value, field))
        def poll_samples():
            func = getattr(pynvml, 'nvmlDeviceGetSamples', None)
            if func is None:
                return
            try:
                value_type, records = func(h, getattr(pynvml, 'NVML_TOTAL_POWER_SAMPLES', 0), last_seen[0])
            except (pynvml.NVMLError, TypeError, AttributeError):
                return
            for r in records:
                ts = int(r.timeStamp)
                if ts <= last_seen[0]:
                    continue
                v = sample_value(r.sampleValue, value_type)
                if v is not None:
                    nvml_power_samples.append((ts, v / 1000.0))  # mW -> W
                last_seen[0] = max(last_seen[0], ts)
        def samples_energy(a, b):
            if not nvml_power_samples:
                return np.nan, 0, np.nan, 'no_samples'
            s = sorted(set(nvml_power_samples))
            ts = np.array([x[0] for x in s], dtype=float) / 1e6; ps = np.array([x[1] for x in s])
            A, B = a + clock_offset, b + clock_offset
            if abs(ts[-1] - B) > 86400:
                return np.nan, 0, np.nan, 'timestamp_base_unknown'
            prev = np.r_[ts[0], ts[:-1]]
            overlap = np.clip(np.minimum(ts, B) - np.maximum(prev, A), 0, None)
            count = int(((ts > A) & (ts <= B)).sum())
            interval = float(np.median(np.diff(ts)) * 1000) if len(ts) > 1 else np.nan
            status = 'ok' if (ts >= B).any() and (prev <= A).any() else 'partial_coverage'
            return float((ps * overlap).sum()), count, interval, status
        def monitor():
            while not stop.is_set():
                samples.append(sample())
                poll_samples()
                stop.wait(.02)
        boundary = {}
        forward_events = []
        active_event = []
        def before_forward(mod,args):
            event=torch.cuda.Event(enable_timing=True)
            event.record()
            active_event.append((event,time.perf_counter()))
        def hook(mod, args, output):
            end_event=torch.cuda.Event(enable_timing=True)
            end_event.record()
            if active_event:
                start_event, host_start = active_event.pop()
                forward_events.append((start_event,end_event,host_start,time.perf_counter()))
            if not boundary:
                sync()
                boundary.update(t=time.perf_counter(), e=energy(), peak=torch.cuda.max_memory_allocated()/2**20)
                torch.cuda.reset_peak_memory_stats()
        pre_handle = model.register_forward_pre_hook(before_forward)
        handle = model.register_forward_hook(hook)
        clock_offset = time.time() - time.perf_counter()
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            time.sleep(.06)
            sync()
            torch.cuda.reset_peak_memory_stats()
            e0 = energy(); t0 = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(**batch, **generation_kwargs(), use_cache=True)
            sync()
            t2 = time.perf_counter(); e2 = energy()
            peak2 = torch.cuda.max_memory_allocated()/2**20
        finally:
            handle.remove(); pre_handle.remove()
            time.sleep(.06)
            stop.set(); thread.join()
            poll_samples()
            processes_after=process_snapshot()
            pynvml.nvmlShutdown()
        if not boundary:
            raise RuntimeError('First forward hook did not fire')
        def summary(a,b,ea,eb):
            rows = [x for x in samples if a <= x['timestamp_s'] <= b]
            d = {'duration_s':b-a, 'sample_count':len(rows), 'energy_j':np.nan, 'energy_method':'unavailable',
                 'counter_energy_j':np.nan,'integrated_power_energy_j':np.nan}
            valid = [x for x in samples if x['power_w'] is not None]
            if len(valid)>=2 and valid[0]['timestamp_s']<=a and valid[-1]['timestamp_s']>=b:
                ts=np.array([x['timestamp_s'] for x in valid]); ps=np.array([x['power_w'] for x in valid])
                grid=np.r_[a,ts[(ts>a)&(ts<b)],b]
                integrate=getattr(np,'trapezoid',None) or np.trapz
                d['integrated_power_energy_j']=float(integrate(np.interp(grid,ts,ps),grid))
            if ea is not None and eb is not None and eb>=ea: d['counter_energy_j']=eb-ea
            (d['nvml_samples_energy_j'], d['nvml_samples_count'],
             d['nvml_samples_interval_ms'], d['nvml_samples_status']) = samples_energy(a, b)
            change_times=[samples[i]['timestamp_s'] for i in range(1,len(samples))
                          if samples[i]['energy_counter_j'] is not None and samples[i]['energy_counter_j']!=samples[i-1]['energy_counter_j']]
            update=float(np.median(np.diff(change_times))) if len(change_times)>1 else np.nan
            d['observed_counter_update_s']=update
            d['phase_energy_resolved']=bool(np.isfinite(update) and b-a>=3*update)
            if not d['phase_energy_resolved']:
                # Retain raw estimates for diagnostics; suppress reported phase energy later.
                pass
            if ea is not None and eb is not None and eb >= ea:
                d.update(energy_j=eb-ea, energy_method='nvml_counter')
            else:
                valid = [x for x in samples if x['power_w'] is not None]
                if len(valid)>=2 and valid[0]['timestamp_s']<=a and valid[-1]['timestamp_s']>=b:
                    ts=np.array([x['timestamp_s'] for x in valid]); ps=np.array([x['power_w'] for x in valid])
                    grid=np.r_[a,ts[(ts>a)&(ts<b)],b]
                    integrate=getattr(np,'trapezoid',None) or np.trapz
                    d.update(energy_j=float(integrate(np.interp(grid,ts,ps),grid)),energy_method='sampled_power_estimate')
            for k in ('power_w','gpu_util_pct','memory_util_pct','vram_mib','temperature_c','core_clock_mhz','memory_clock_mhz'):
                vals=[x[k] for x in rows if x[k] is not None]
                d['mean_'+k]=float(np.mean(vals)) if vals else np.nan
                d['max_'+k]=float(np.max(vals)) if vals else np.nan
            if not d['phase_energy_resolved']:
                d['energy_j']=np.nan; d['energy_method']='unresolved_short_phase'
            d['average_power_w']=d['energy_j']/(b-a) if b>a else np.nan
            return d
        pre=summary(t0,boundary['t'],e0,boundary['e']); dec=summary(boundary['t'],t2,boundary['e'],e2)
        n=int(batch['input_ids'].shape[-1]); ids=out[0,n:].cpu().tolist(); steps=max(len(ids)-1,0)
        pre.update(input_tokens=n, peak_allocated_mib=boundary['peak'], tokens_per_s=n/pre['duration_s'], energy_per_token_j=pre['energy_j']/n)
        dec.update(decode_steps=steps, peak_allocated_mib=peak2, tokens_per_s=steps/dec['duration_s'] if steps and dec['duration_s']>0 else np.nan, energy_per_token_j=dec['energy_j']/steps if steps else np.nan, time_per_output_token_ms=1000*dec['duration_s']/steps if steps else np.nan)
        folder=ROOT/'gpu_telemetry'/GPU_FOLDER/MODEL_FOLDER; folder.mkdir(parents=True, exist_ok=True)
        gpu_slug=re.sub(r'[^a-zA-Z0-9_-]+','_',torch.cuda.get_device_name(0))
        model_slug=re.sub(r'[^a-zA-Z0-9_-]+','_',MODEL_ID)
        key=f'{model_slug}_{gpu_slug}_{RUN_ID}_{rep}_{attempt}_{hashlib.sha256(str(task_id).encode()).hexdigest()[:16]}_{uuid.uuid4().hex[:8]}'
        path=folder/f'{key}.csv'
        frame=pd.DataFrame(samples); frame['relative_time_s']=frame.timestamp_s-t0
        frame['phase']=np.select([frame.timestamp_s<t0,frame.timestamp_s<=boundary['t'],frame.timestamp_s<=t2],['before','prefill','decode'],default='after')
        frame['model']=MODEL_ID; frame['gpu_name']=torch.cuda.get_device_name(0); frame['run_id']=RUN_ID; frame['task_id']=task_id; frame['repetition']=rep; frame['attempt']=attempt
        frame.to_csv(path,index=False)
        timing_path=folder/f'{key}_token_timing.csv'
        timing_rows=[]
        for i,(begin,end,host_begin,host_end) in enumerate(forward_events):
            timing_rows.append(dict(model=MODEL_ID,gpu_name=torch.cuda.get_device_name(0),run_id=RUN_ID,task_id=task_id,repetition=rep,attempt=attempt,
                                    forward_index=i,phase='prefill' if i==0 else 'decode',
                                    predicted_token_id=ids[i] if i<len(ids) else None,
                                    host_start_relative_s=host_begin-t0,host_end_relative_s=host_end-t0,
                                    cuda_forward_ms=begin.elapsed_time(end),
                                    timing_scope='forward_only_not_inter_token_latency'))
        pd.DataFrame(timing_rows).to_csv(timing_path,index=False)
        total_summary=summary(t0,t2,e0,e2)
        props=torch.cuda.get_device_properties(0)
        result={'gpu_name_telemetry':props.name,'gpu_compute_capability':f'{props.major}.{props.minor}', 'gpu_total_vram_mib':props.total_memory/2**20,'gpu_sm_count':props.multi_processor_count,'gpu_telemetry_file':str(path),'telemetry_generated_tokens':len(ids),'telemetry_model_revision':getattr(model.config,'_commit_hash',None),'prefill_forward_latency_ms':1000*pre['duration_s']}
        result.update({'prefill_'+k:v for k,v in pre.items()}); result.update({'decode_'+k:v for k,v in dec.items()})
        result.update({'total_telemetry_'+k:v for k,v in total_summary.items()})
        result['token_timing_file']=str(timing_path)
        result['gpu_driver_version']=driver.decode() if isinstance(driver,bytes) else driver
        result['gpu_device_uuid']=device_uuid.decode() if isinstance(device_uuid,bytes) else device_uuid
        result['gpu_power_limit_w']=power_limit/1000 if power_limit is not None else None
        result['gpu_processes_before_json']=json.dumps(processes_before)
        result['gpu_processes_after_json']=json.dumps(processes_after)
        result['gpu_telemetry_scope']='whole_device_not_process_energy'
        idle_w = IDLE_BASELINE.get('idle_power_counter_w', np.nan)
        if not np.isfinite(idle_w):
            idle_w = IDLE_BASELINE.get('idle_power_sampled_w', np.nan)
        result['idle_power_w'] = idle_w
        for phase in ('prefill', 'decode', 'total_telemetry'):
            e, dur = result.get(f'{phase}_energy_j'), result.get(f'{phase}_duration_s')
            ok = all(isinstance(x, (int, float)) and np.isfinite(x) for x in (e, dur, idle_w))
            result[f'{phase}_energy_above_idle_j'] = e - idle_w * dur if ok else np.nan
            es = result.get(f'{phase}_nvml_samples_energy_j')
            ok = all(isinstance(x, (int, float)) and np.isfinite(x) for x in (es, dur, idle_w))
            result[f'{phase}_nvml_samples_energy_above_idle_j'] = es - idle_w * dur if ok else np.nan
        result['gpu_telemetry_status']='ok'
        result['forward_count_matches_generated_tokens']=len(forward_events)==len(ids)
        return result, ids


    # ===================== EXPERIMENT LOOP =========================
    # The inference-only run is a separate diagnostic run, NOT an additive part of the
    # workflow energy. One measured workflow run per task (one-pass Pass@1).
    def validate_saved_attempts(rows):
        seen = set()
        allowed = set(tasks['task_id'].astype(str))
        for row in rows:
            tid = str(row['task_id'])
            if (tid in seen or tid not in allowed or row.get('run_id') != RUN_ID
                    or row.get('model') != MODEL_ID or row.get('schema_version') != SCHEMA_VERSION
                    or row.get('prompt_format') != PROMPT_FORMAT or row.get('code_extraction_policy') != CODE_EXTRACTION
                    or row.get('attempt') != 1 or row.get('repetition') != 1
                    or code_hash(row['code']) != row['code_sha256']):
                raise ValueError(f'Invalid or mismatched checkpoint task {tid}')
            revision = row.get('model_revision')
            if revision and revision != getattr(model.config, '_commit_hash', None):
                raise ValueError('Model revision changed; pin MODEL_REVISION to the original commit.')
            for field in ('official_pass','pass_at_1','correctness_unknown','scoring_policy','pass_at_1_percent_task','inprocess_pass'):
                row.pop(field, None)
            seen.add(tid)
        return seen

    def run_attempts():
        rows = saved_records(OUT/'all_attempts.jsonl') if RESUME else []
        done = validate_saved_attempts(rows)
        print(f'RESUME GENERATION: {len(done)}/{len(tasks)} saved', flush=True)
        for rep in range(1, REPETITIONS + 1):
            for index, task in enumerate(tasks.to_dict('records'), 1):
                if str(task['task_id']) in done:
                    continue
                prompt = task['prompt']  # problem description only
                for attempt in range(1, MAX_ATTEMPTS + 1):
                    batch = tokenize_prompt(prompt)
                    sync()
                    infer_tokens, infer = codecarbon_measure(inference_only, batch, prefix='inference_only')
                    del batch
                    generated, workflow = codecarbon_measure(generate, prompt, prefix='workflow')
                    # Extraction happens after the energy measurement; it never changes the model output.
                    code, extraction_method = select_code(generated['raw_response'], task['name'])
                    sha = code_hash(code)

                    # Parsing checks only parseability, NOT functional correctness.
                    try:
                        ast.parse(code)
                        syntax_valid, syntax_feedback = True, ''
                    except SyntaxError as exc:
                        syntax_valid, syntax_feedback = False, f'SyntaxError: {exc.msg} at line {exc.lineno}'

                    if not syntax_valid:
                        public_pass, public_feedback, feedback_source = False, syntax_feedback, 'static_syntax_check'
                    else:
                        public_pass, public_feedback, feedback_source = get_public_result(
                            task['task_id'], rep, attempt, code, sha)

                    row = {
                        'schema_version': SCHEMA_VERSION, 'run_id': RUN_ID,
                        'model_revision':getattr(model.config,'_commit_hash',None),
                        **{'model_'+k:v for k,v in model_info.items()},
                        'model': MODEL_ID, 'task_id': task['task_id'],
                        'complexity': task['complexity'], 'complexity_level': task['complexity_level'], 'topic': task['topic'], 'problem_type': task['problem_type'], 'raw_response': generated['raw_response'],
                        'native_difficulty':task['native_difficulty'], 'reference_available':task['reference_available'],
                        'benchmark_status': benchmark_status, 'prompt_format': PROMPT_FORMAT,
                        'repetition': rep, 'attempt': attempt, 'is_correction': attempt > 1,
                        'code_executed_locally': False, 'syntax_valid': syntax_valid,
                        'truncated': generated['truncated'],
                        'public_pass': public_pass, 'public_feedback': public_feedback,
                        'public_feedback_source': feedback_source,
                        'inference_boundary': 'pretokenized_model_generate_only_separate_run',
                        'workflow_boundary': 'tokenization_model_generate_decode_separate_run',
                        'input_tokens': generated['input_tokens'],
                        'generated_tokens': generated['generated_tokens'],
                        'prompt_token_ids': generated['_prompt_ids'].cpu().tolist(),
                        'generated_token_ids': generated['_generated_ids'].cpu().tolist(),
                        'inference_generated_tokens': infer_tokens,
                        'token_counts_match': infer_tokens == generated['generated_tokens'],
                        'generation_s': generated['generation_s'],
                        'code_sha256': sha, 'code': code, 'region': REGION,
                        'code_extraction': extraction_method, 'code_extraction_policy': CODE_EXTRACTION,
                    }
                    row.update(kv_cache_info(generated['input_tokens'], generated['generated_tokens']))
                    if device == 'cuda':  # NVML/CUDA telemetry is GPU-only
                        try:
                            telemetry, diagnostic_ids = gpu_diagnostic(prompt, task['task_id'], rep, attempt)
                            row.update(telemetry)
                            row['telemetry_token_ids'] = diagnostic_ids
                            row['telemetry_tokens_match'] = diagnostic_ids == row['generated_token_ids']
                        except Exception as exc:
                            row['gpu_telemetry_status']=f'{type(exc).__name__}: {exc}'
                            row['telemetry_tokens_match']=np.nan
                            log_event(f'GPU telemetry failed task={task["task_id"]}: {exc}','TELEMETRY_ERROR')
                    else:
                        row['telemetry_tokens_match'] = np.nan
                    row.update(infer)
                    row.update(workflow)
                    row.update(impact(row['workflow_energy_wh']))
                    rows.append(row)
                    log_event(f"GENERATION [{index}/{len(tasks)}] task={task['task_id']} rep={rep} attempt={attempt} "
                          f"syntax_valid={syntax_valid} truncated={generated['truncated']} "
                          f"inference={row['inference_only_energy_wh']:.5f}Wh "
                          f"workflow={row['workflow_energy_wh']:.5f}Wh", task['complexity_level'])
                    # Resume source of truth: one appended line per task (fsynced). The CSV copies are
                    # convenience snapshots, refreshed every CSV_SNAPSHOT_EVERY tasks and at the end.
                    append_jsonl(row, OUT/'all_attempts.jsonl')
                    if len(rows) % CSV_SNAPSHOT_EVERY == 0 or len(rows) == len(tasks):
                        snapshot = pd.DataFrame(rows)
                        atomic_frame(snapshot, OUT/'all_attempts.csv')
                        save_level_records(snapshot, 'all_attempts.csv')
        order = {str(t):i for i,t in enumerate(tasks['task_id'])}
        rows.sort(key=lambda x:order[str(x['task_id'])])
        return pd.DataFrame(rows)


    def sanitize_code(code):
        """Keep only top-level imports, definitions and assignments (EvalPlus convention).
    Returns (code_to_test, changed). Unparseable code is returned unchanged."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return code, False
        keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef,
                ast.ClassDef, ast.Assign, ast.AnnAssign)
        body = [n for n in tree.body if isinstance(n, keep)]
        if len(body) == len(tree.body):
            return code, False
        return ast.unparse(ast.Module(body=body, type_ignores=[])), True


    GRADER_WORKER = r"""
import copy, json, os, signal, subprocess, sys, tempfile, traceback
from pathlib import Path

# Standard-input programs are executed the way online judges run them: one real Python process per test
# case, the case input as a real file on stdin, stdout captured from that process. exit()/quit(),
# sys.stdin.buffer, global variables, `from sys import stdin/stdout` and fast I/O (os.read on fd 0) all
# behave normally. The captured output is then judged with APPS's own comparison rules (testing_util.run_test
# on a stand-in program that prints exactly that output), so the scoring rules are unchanged.
# Destructive os/shutil/subprocess calls are disabled in the candidate process, as in APPS reliability_guard,
# but exit()/quit() keep working. This is NOT a security sandbox.
CANDIDATE_RUNNER = '''
import os, runpy, shutil, subprocess, sys
path = sys.argv[1]
sys.argv = [path]
for _name in ("kill", "killpg", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir", "setuid",
              "fork", "forkpty", "rename", "renames", "truncate", "replace", "unlink", "chroot"):
    if hasattr(os, _name):
        setattr(os, _name, None)
shutil.rmtree = None
shutil.move = None
subprocess.Popen = None
try:
    runpy.run_path(path, run_name="__main__")
except SystemExit:
    pass  # as in the APPS harness: sys.exit()/exit()/quit() end the program normally
'''

def run_cases_as_processes(candidate, inputs, timeout, grace):
    killpg = os.killpg  # kept: APPS run_test later disables os.killpg and subprocess.Popen in this process
    statuses, outputs, errors = [], [], []
    with tempfile.TemporaryDirectory(prefix='apps_case_') as d:
        d = Path(d)
        (d / 'candidate.py').write_text(candidate, encoding='utf-8')
        (d / 'runner.py').write_text(CANDIDATE_RUNNER, encoding='utf-8')
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'TMPDIR', 'TEMP', 'TMP', 'SYSTEMROOT',
                                          'VIRTUAL_ENV', 'CONDA_PREFIX', 'LD_LIBRARY_PATH') if k in os.environ}
        env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        for i, case_input in enumerate(inputs):
            text = '\n'.join(case_input) if isinstance(case_input, list) else str(case_input)
            in_path, out_path, err_path = d / f'in{i}.txt', d / f'out{i}.txt', d / f'err{i}.txt'
            in_path.write_text(text, encoding='utf-8')
            with in_path.open('rb') as fin, out_path.open('wb') as fout, err_path.open('wb') as ferr:
                proc = subprocess.Popen([sys.executable, '-I', '-B', '-X', 'utf8', str(d / 'runner.py'),
                                         str(d / 'candidate.py')], stdin=fin, stdout=fout, stderr=ferr,
                                        cwd=str(d), env=env, start_new_session=True)
                try:
                    code = proc.wait(timeout=timeout + grace)
                    status = 'ok' if code == 0 else f'exit_{code}'
                except subprocess.TimeoutExpired:
                    status = 'timeout'
                finally:
                    try:
                        killpg(proc.pid, signal.SIGKILL)  # also ends anything the program started
                    except (ProcessLookupError, PermissionError):
                        pass
                    proc.wait()
            statuses.append(status)
            outputs.append(out_path.read_text(encoding='utf-8', errors='replace'))
            errors.append(err_path.read_text(encoding='utf-8', errors='replace')[-400:])
    return statuses, outputs, errors

def main():
    evaluator_dir, payload_path, result_path = sys.argv[1], sys.argv[2], sys.argv[3]
    timeout = int(sys.argv[4])
    runner = sys.argv[5] if len(sys.argv) > 5 else 'inprocess'
    grace = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
    sys.path.insert(0, evaluator_dir)
    payload = json.loads(Path(payload_path).read_text(encoding='utf-8'))
    io_spec = payload["task"]["input_output"]
    standard_input = not io_spec.get("fn_name")
    use_processes = standard_input and runner == 'process'
    runtime_backend = ("subprocess_per_case_stdin_file_apps_compare" if use_processes
                       else "types.ModuleType_compat_main_guard")
    extra = {}
    if use_processes:
        try:
            compile(payload["candidate"], "<apps_candidate>", "exec")
        except (SyntaxError, ValueError):
            Path(result_path).write_text(json.dumps({'results': [-2], 'runtime_backend': runtime_backend}),
                                         encoding='utf-8')
            return
        # Run every case BEFORE testing_util.run_test is called: its reliability_guard disables subprocesses here.
        statuses, outputs, errors = run_cases_as_processes(payload["candidate"], io_spec["inputs"], timeout, grace)
        extra = {'case_status': statuses, 'stderr_tail': [e for e in errors if e.strip()][:3]}
    # APPS uses pyext only to construct a Python module from source.
    # A deterministic ModuleType shim avoids version-dependent pyext behavior.
    import types
    shim = types.ModuleType("pyext")
    class RuntimeModule:
        @staticmethod
        def from_string(name, doc, source):
            mod = types.ModuleType(name, doc)
            sys.modules[name] = mod
            # The APPS evaluator wraps stdin programs in a function. Present
            # __main__ to that function so a normal main guard is executed.
            # Do not change the generated text or its code hash.
            if standard_input:
                mod.__dict__["__name__"] = "__main__"
            exec(compile(source, "<apps_candidate>", "exec"), mod.__dict__)
            return mod
    shim.RuntimeModule = RuntimeModule
    sys.modules["pyext"] = shim
    import testing_util
    import numpy as np
    testing_util.timeout = timeout
    if use_processes:
        # APPS's own comparison rules, in ONE run_test call (its reliability_guard can run only once per process):
        # a stand-in program that, case by case, prints exactly what the candidate printed for that case's input
        # (outputs queued per input text, in case order, so repeated inputs keep their own outputs).
        queued = {}
        for i, case_input in enumerate(io_spec["inputs"]):
            key = '\n'.join(case_input) if isinstance(case_input, list) else str(case_input)
            queued.setdefault(key, []).append(outputs[i] if statuses[i] == 'ok' else '')
        stand_in = ("import sys\n"
                    "_q = sys.__dict__.setdefault('_apps_case_outputs', " + repr(queued) + ")\n"
                    "sys.stdout.write(_q[sys.stdin.read()].pop(0))\n")
        judged = testing_util.run_test(problem={"input_output": copy.deepcopy(io_spec)}, test=stand_in, debug=False)
        if len(judged) != len(statuses) or any(judged[i] in (-1, -2) and not isinstance(judged[i], bool)
                                               for i in range(len(statuses)) if statuses[i] == 'ok'):
            # A replay failure is a grader problem, never the candidate's: stop so the task is UNKNOWN, not FAIL.
            raise RuntimeError(f'Output replay through testing_util failed: {judged!r}')
        raw = [-1 if statuses[i] != 'ok' else judged[i] for i in range(len(statuses))]  # -1: runtime error/time limit
    else:
        raw = testing_util.run_test(problem={"input_output": io_spec}, test=payload["candidate"], debug=False)
    # The original APPS evaluator returns booleans, -1 (runtime/timeout),
    # and -2 (compile error). Never treat negative codes as truthy.
    result = []
    for value in raw:
        if isinstance(value, (bool, np.bool_)):
            result.append(bool(value))
        elif isinstance(value, (int, np.integer)) and int(value) in (-2,-1,0,1):
            result.append(int(value))
        else:
            raise ValueError(f"Unexpected APPS result: {value!r}")
    Path(result_path).write_text(json.dumps({'results': result, 'runtime_backend': runtime_backend, **extra}),
                                 encoding='utf-8')

if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
"""

    def run_apps_tests(candidate, task, role='candidate', runner=None):
        """APPS tests for one program, executed in a separate worker process. Standard-input programs run
    judge-style (runner='process', default) or in the original APPS in-process harness (runner='inprocess').
    Subprocess is NOT a sandbox. Only run in an isolated environment."""
        runner = runner or GRADING_STDIN_RUNNER
        if not candidate.strip():
            return False, 'NoCompletionError', 'candidate', 'Empty response'
        # A demonstrably invalid Python candidate is a known failure, not an infrastructure failure.
        if role=='candidate':
            try: compile(candidate,'<candidate>','exec')
            except (SyntaxError,ValueError) as exc: return False,'SyntaxError','candidate',str(exc)
        diagnostic_dir = LOG_DIR / 'grader_workers'
        diagnostic_dir.mkdir(exist_ok=True)
        tag = hashlib.sha256((str(task['task_id']) + role + candidate).encode()).hexdigest()[:12]
        log_path = diagnostic_dir / f'{tag}_{role}_{runner}_{uuid.uuid4().hex[:8]}.json'
        diag = {'task_id':str(task['task_id']), 'role':role, 'python':sys.executable,
                'platform':platform.platform(), 'stdin_runner':runner}
        def finish(value, kind, where, details):
            diag.update(status=value, error_type=kind, failure_location=where, details=details)
            log_path.write_text(json.dumps(diag, indent=2, default=str), encoding='utf-8')
            return value, kind, where, json.dumps({'diagnostic_file':str(log_path), 'details':details}, default=str)
        with tempfile.TemporaryDirectory(prefix='apps_', ignore_cleanup_errors=True) as temp:
            temp = Path(temp)
            payload, result_path, worker = temp/'input.json', temp/'result.json', temp/'worker.py'
            payload.write_text(json.dumps({'candidate':candidate, 'task':task}, default=str), encoding='utf-8')
            worker.write_text(GRADER_WORKER, encoding='utf-8')
            # Keep platform/venv essentials, not API keys or arbitrary PYTHONPATH.
            env_keys = ('PATH','SYSTEMROOT','SystemDrive','TEMP','TMP','USERPROFILE','COMSPEC',
                        'WINDIR','HOME','LOCALAPPDATA','APPDATA','VIRTUAL_ENV','CONDA_PREFIX',
                        'PATHEXT','LD_LIBRARY_PATH','LANG','LC_ALL')
            worker_env = {k:os.environ[k] for k in env_keys if k in os.environ}
            worker_env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
            grader_python = os.environ.get('APPS_GRADER_PYTHON', sys.executable)
            diag['python'] = grader_python
            cmd = [grader_python, '-B', '-u', str(worker), str(EVALUATOR_DIR.resolve()),
                   str(payload), str(result_path), str(GRADING_TIMEOUT_SECONDS),
                   str(runner), str(GRADING_PROCESS_GRACE_SECONDS)]
            timed_out = False
            try:
                with (temp/'stdout.log').open('wb') as stdout, (temp/'stderr.log').open('wb') as stderr:
                    proc = subprocess.Popen(cmd, cwd=str(temp), stdin=subprocess.DEVNULL,
                        stdout=stdout, stderr=stderr, start_new_session=(os.name=='posix'), env=worker_env)
                    try:
                        per_case = GRADING_TIMEOUT_SECONDS + (GRADING_PROCESS_GRACE_SECONDS if runner == 'process' else 0)
                        proc.wait(timeout=max(GRADING_PROCESS_TIMEOUT_SECONDS, per_case*(len(task["tests"])+2)+15))
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        if os.name == 'nt':
                            subprocess.run(['taskkill','/F','/T','/PID',str(proc.pid)], capture_output=True, check=False)
                        else:
                            try: os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError: pass
                        if proc.poll() is None: proc.kill()
                        proc.wait(timeout=10)
                    finally:
                        if os.name == 'posix':
                            try: os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError: pass
                diag.update(returncode=proc.returncode,
                            stdout=(temp/'stdout.log').read_text(encoding='utf-8',errors='replace')[-20000:],
                            stderr=(temp/'stderr.log').read_text(encoding='utf-8',errors='replace')[-20000:])
            except (OSError, subprocess.TimeoutExpired) as exc:
                return finish(None,'GraderInfrastructureError','grader',str(exc))
            if timed_out:
                # Candidates are graded only after their reference passed (or with released tests when no
                # reference exists), so exceeding the watchdog is the candidate's failure, not an unknown.
                if role == 'candidate':
                    return finish(False,'TimeoutError','official_test','Outer process watchdog expired')
                return finish(None,'GradingWatchdogTimeout','grader','Outer process watchdog expired')
            if proc.returncode != 0 or not result_path.exists():
                return finish(None,'GraderProcessError','grader',diag['stderr'] or diag['stdout'])
            try:
                worker_result = json.loads(result_path.read_text(encoding='utf-8'))
                diag['runtime_backend'] = worker_result['runtime_backend']
                diag['case_status'] = worker_result.get('case_status')
                diag['stderr_tail'] = worker_result.get('stderr_tail')
                result = worker_result['results']
                if not isinstance(result,list) or not result or any(type(x) not in (int,bool) or x not in (-2,-1,0,1) for x in result):
                    raise ValueError('Unexpected APPS test result')
                diag['raw_result'] = result
            except (ValueError,TypeError,OSError,KeyError) as exc:
                return finish(None,'GraderResultError','grader',str(exc))
            if any(x == -2 for x in result):
                return finish(False,'CompilationError','official_test',result)
            if any(x == -1 for x in result):
                return finish(False,'RuntimeErrorOrTimeout','official_test',result)
            if any(x == 0 for x in result):
                return finish(False,'WrongAnswer','official_test',result)
            if len(result) != len(task['tests']):
                return finish(None,'GraderTestCountMismatch','grader',result)
            return finish(True,'PASS','official_test',result)

    REFERENCE_VALIDATION_CACHE = {}

    def verify_grader_dependencies():
        grader_python = os.environ.get('APPS_GRADER_PYTHON', sys.executable)
        probe = subprocess.run(
            [grader_python, '-B', '-c', 'import signal, numpy, sortedcontainers; assert hasattr(signal, "SIGALRM")'],
            capture_output=True, text=True, timeout=30)
        if probe.returncode != 0:
            raise RuntimeError(f'APPS grader dependencies/platform unavailable in {grader_python!r}. '
                               f'Use Linux/WSL2 and run "{grader_python}" -m pip install numpy sortedcontainers. '
                               f'Details: {probe.stderr.strip()}')

    def grader_preflight():
        """Validate both interfaces and every available reference before generation."""
        verify_grader_dependencies()
        checks = [
            ('call', {'task_id':'preflight_call','input_output':{'fn_name':'add','inputs':[[2,3],[-1,1]],'outputs':[5,0]},'tests':[None,None]}, 'def add(a,b): return a+b', 'def add(a,b): return 42'),
            ('class', {'task_id':'preflight_class','input_output':{'fn_name':'add','inputs':[[2,3]],'outputs':[5]},'tests':[None]}, 'class Solution:\n    def add(self,a,b): return a+b', 'class Solution:\n    def add(self,a,b): return 42'),
            ('stdin', {'task_id':'preflight_stdin','input_output':{'inputs':['2 3\n','-1 1\n'],'outputs':['5\n','0\n']},'tests':[None,None]}, 'a,b=map(int,input().split())\nprint(a+b)', 'print(42)'),
            ('main_guard', {'task_id':'preflight_main_guard','input_output':{'inputs':['2 3\n'],'outputs':['5\n']},'tests':[None]}, 'def main():\n    a,b=map(int,input().split())\n    print(a+b)\nif __name__ == "__main__":\n    main()', 'def main():\n    print(42)\nif __name__ == "__main__":\n    main()'),
        ]
        if GRADING_STDIN_RUNNER == 'process':
            # Correct programs that the original in-process harness fails; the judge-style runner must pass them,
            # still reject wrong output, and enforce the time limit.
            two = {'inputs':['2 3\n','-1 1\n'],'outputs':['5\n','0\n']}
            checks += [
                ('stdin_exit', {'task_id':'preflight_stdin_exit','input_output':two,'tests':[None,None]},
                 'a,b=map(int,input().split())\nprint(a+b)\nexit()', 'print(42)\nexit()'),
                ('stdin_buffer', {'task_id':'preflight_stdin_buffer','input_output':two,'tests':[None,None]},
                 'import sys\nfor line in sys.stdin.buffer.read().decode().splitlines():\n    a,b=map(int,line.split())\n    print(a+b)',
                 'import sys\nsys.stdin.buffer.read()\nprint(42)'),
                ('stdin_global', {'task_id':'preflight_stdin_global','input_output':two,'tests':[None,None]},
                 'total=0\ndef add(x):\n    global total\n    total+=x\nfor v in map(int,input().split()):\n    add(v)\nprint(total)',
                 'print(42)'),
                ('stdin_time_limit', {'task_id':'preflight_stdin_time_limit','input_output':{'inputs':['2 3\n'],'outputs':['5\n']},'tests':[None]},
                 'a,b=map(int,input().split())\nprint(a+b)', 'while True:\n    pass'),
            ]
        previous_refs = {x['task_id']:x for x in saved_records(OUT/'grader_preflight.csv') if x.get('role')=='reference'
                         and x.get('stdin_runner', 'inprocess') == GRADING_STDIN_RUNNER} if RESUME else {}
        reference_rows=[]
        for label,task,good,bad in checks:
            for role,code,want in [('positive',good,True),('negative',bad,False)]:
                result=run_apps_tests(code,task,role='preflight_'+role)
                reference_rows.append(dict(task_id=task['task_id'],role=role,status=result[0],expected=want,error_type=result[1],details=result[3]))
        ready=all(r['status'] is r['expected'] for r in reference_rows)
        # Machine-level cache shared by all models: same machine, grader, evaluator and timeouts only.
        grader_id = hashlib.sha256((str(EVALUATOR_DIR.resolve()) + '|' +
                                    os.environ.get('APPS_GRADER_PYTHON', sys.executable) + '|' + GRADING_STDIN_RUNNER
                                    + '|' + str(GRADING_PROCESS_GRACE_SECONDS)).encode()).hexdigest()[:10]
        shared_path = ROOT/'reference_validation_cache'/(
            re.sub(r'[^A-Za-z0-9_.-]+', '_', f'{platform.node()}_{platform.system()}')
            + f'_grader{grader_id}_case{GRADING_TIMEOUT_SECONDS}s_proc{GRADING_PROCESS_TIMEOUT_SECONDS}s.csv')
        shared_refs = {}
        if REFERENCE_CACHE_SHARED:
            shared_path.parent.mkdir(parents=True, exist_ok=True)
            shared_refs = {(str(x['task_id']), str(x['task_sha256'])): x for x in saved_records(shared_path)}
        shared_hits = 0
        def save_shared():
            if REFERENCE_CACHE_SHARED and shared_refs:
                atomic_frame(pd.DataFrame(list(shared_refs.values())), shared_path)
        if ready:
            for task in tasks.to_dict('records'):
                tid=str(task['task_id']); tsha=str(task['task_sha256'])
                if tid in previous_refs:
                    old=previous_refs[tid]
                    result=(parse_pass(old['status']),old['error_type'],'reference',old['details'])
                elif (tid, tsha) in shared_refs:
                    old=shared_refs[(tid, tsha)]
                    result=(parse_pass(old['status']),old['error_type'],'reference',old['details'])
                    shared_hits += 1
                elif task['reference_available']:
                    result=run_apps_tests(task['canonical_solution'],task,role='reference')
                    if REFERENCE_CACHE_SHARED and result[0] is not None:   # share only definite pass/fail results
                        shared_refs[(tid, tsha)] = dict(task_id=tid, task_sha256=tsha, status=result[0],
                                                        error_type=result[1], details=result[3])
                else:
                    result=(None,'MISSING_REFERENCE','reference','Released APPS input/output tests will be used without canonical validation.')
                REFERENCE_VALIDATION_CACHE[tid]=result
                reference_rows.append(dict(task_id=tid,role='reference',status=result[0],expected=True,error_type=result[1],details=result[3],complexity_level=task['complexity_level'],stdin_runner=GRADING_STDIN_RUNNER))
                if len(REFERENCE_VALIDATION_CACHE)%25==0:
                    atomic_frame(pd.DataFrame(reference_rows), OUT/'grader_preflight.csv')
                    save_shared()
                    print(f'Reference validation: {len(REFERENCE_VALIDATION_CACHE)}/{len(tasks)} '
                          f'({shared_hits} reused from {shared_path.name})',flush=True)
            save_shared()
            valid=sum(r[0] is True for r in REFERENCE_VALIDATION_CACHE.values())
            no_ref=sum(r[1]=='MISSING_REFERENCE' for r in REFERENCE_VALIDATION_CACHE.values())
            ready=(valid+no_ref)>0
            print(f'Validated references: {valid}/{len(tasks)}; missing references: {no_ref}; failed references remain UNKNOWN.',flush=True)
        atomic_frame(pd.DataFrame(reference_rows), OUT/'grader_preflight.csv')
        print(f'APPS grader preflight ({len(checks)} interface checks; stdin runner={GRADING_STDIN_RUNNER}):',ready,flush=True)
        return ready

    # Constructs the original in-process APPS harness mishandles (recorded per candidate, whatever the runner).
    IO_CONSTRUCTS = {'exit_or_quit': r'(?<![\w.])(?:exit|quit)\s*\(', 'stdin_buffer': r'stdin\.buffer',
                     'global_statement': r'^\s*global\s+\w', 'from_sys_import_stdio': r'^\s*from\s+sys\s+import\s+[^\n]*\b(?:stdin|stdout)\b',
                     'os_read_fd0': r'os\.read\(\s*0'}
    def io_constructs(code):
        found = [name for name, pattern in IO_CONSTRUCTS.items() if re.search(pattern, code, re.M)]
        reads = bool(re.search(r'\binput\s*\(|sys\.stdin|\bstdin\b|open\(\s*0\b|os\.read\(\s*0|fileinput', code))
        return ';'.join(found), reads

    def grade_official_locally(attempt_rows):
        """Evaluate generated solutions after generation; no retry, no re-measurement."""
        if not ENABLE_LOCAL_OFFICIAL_TESTS or not GRADE_READY:
            raise RuntimeError('Required APPS correctness grader is not ready.')
        print('WARNING: locally executing generated AND reference code without a security sandbox.')
        tasks_by_id = {str(t['task_id']): t for t in tasks.to_dict('records')}
        outputs = []
        prior = saved_records(OFFICIAL_RESULTS_CSV) if RESUME else []
        saved = {}
        for old in prior:
            key=(old['task_id'],old['code_sha256'])
            if key in saved: raise ValueError('Duplicate saved grade')
            for field in ('official_pass','raw_pass','reference_tests_pass','reference_available','sanitized_changed_code','inprocess_pass','reads_stdin'):
                if field in old: old[field]=parse_pass(old[field])
            for field in ('complexity','tests_expected'):
                if field in old: old[field]=int(old[field])
            for field in ('pass_at_1','pass_at_1_percent_task','correctness_unknown','scoring_policy'):
                old.pop(field,None)
            saved[key]=old
        expected=set(zip(attempt_rows.task_id.astype(str),attempt_rows.code_sha256))
        if not set(saved)<=expected: raise ValueError('Saved grades do not match generated candidates')
        # Retain all existing grades in the checkpoint even if tasks are visited out of order.
        outputs=list(saved.values())
        print(f'RESUME GRADING: {len(outputs)}/{len(attempt_rows)} saved',flush=True)
        for row in attempt_rows.to_dict('records'):
            task_id = str(row['task_id'])
            task = tasks_by_id[task_id]
            raw_code = str(row['code'])
            sha = code_hash(raw_code)
            if sha != str(row['code_sha256']).lower():
                raise ValueError(f'Code hash mismatch for {task_id}')

            if (task_id,sha) in saved:
                continue
            ref_pass, ref_diag = None, ''
            if VALIDATE_REFERENCE_TESTS and task['reference_available']:
                if task_id not in REFERENCE_VALIDATION_CACHE:
                    raise RuntimeError(f'Missing preflight reference result for {task_id}')
                ref_pass, ref_error, _, ref_diag = REFERENCE_VALIDATION_CACHE[task_id]
            if VALIDATE_REFERENCE_TESTS and task['reference_available'] and ref_pass is not True:
                # Preserve the raw benchmark failure; apply the scoring policy separately.
                raw = clean = (None, 'REFERENCE_TEST_FAILED:' + str(ref_error), 'reference', ref_diag)
                sanitized_changed = False
            else:
                log_event(f'START CANDIDATE GRADING task={task_id} timeout={GRADING_TIMEOUT_SECONDS}s '
                          f'runner={GRADING_STDIN_RUNNER if task["problem_type"] == "standard_input" else "call_based"}', task['complexity_level'])
                raw = run_apps_tests(raw_code, task)
                clean_code, sanitized_changed = (sanitize_code(raw_code) if SANITIZE_GENERATED_CODE
                                                 else (raw_code, False))
                clean = run_apps_tests(clean_code, task) if sanitized_changed else raw
            final = clean if SANITIZE_GENERATED_CODE else raw
            # The same candidate under the original in-process APPS harness, for comparison (standard-input tasks;
            # call-based tasks always use that harness, so their result is the same).
            if final[2] != 'official_test':
                alt = (None, 'not_graded', None, '')
            elif GRADING_ALSO_INPROCESS and task['problem_type'] == 'standard_input':
                alt = run_apps_tests(raw_code, task, runner='inprocess')
            else:
                alt = final
            constructs, reads_stdin = io_constructs(raw_code)
            outputs.append({
                'task_id': task_id, 'code_sha256': sha,
                'complexity': task['complexity'], 'complexity_level': task['complexity_level'], 'topic': task['topic'], 'problem_type': task['problem_type'],
                'official_pass': final[0], 'error_type': final[1],
                'failure_location': final[2], 'test_diagnostic': final[3],
                'raw_pass': raw[0], 'raw_error_type': raw[1], 'raw_failure_location': raw[2],
                'sanitized_changed_code': sanitized_changed,
                'tests_expected': len(task['tests']),
                'reference_available':task['reference_available'], 'reference_tests_pass': ref_pass, 'reference_test_diagnostic': ref_diag,
                'stdin_runner': GRADING_STDIN_RUNNER if task['problem_type'] == 'standard_input' else 'call_based_inprocess',
                'inprocess_pass': alt[0], 'inprocess_error_type': alt[1],
                'io_constructs': constructs, 'reads_stdin': reads_stdin if task['problem_type'] == 'standard_input' else None,
            })
            label = 'PASS' if final[0] is True else 'FAIL' if final[0] is False else 'UNKNOWN (not scored)'
            level = task['complexity_level']
            seen = [r for r in outputs if r['complexity_level'] == level]
            known = sum(r['official_pass'] is not None for r in seen)
            correct = sum(r['official_pass'] is True for r in seen)
            planned = int(tasks['complexity_level'].eq(level).sum())
            rate = f'{100 * correct / known:.2f}% among graded' if known else 'unavailable'
            alt_note = ('' if alt is final or alt[1] == 'not_graded' else
                        ' | original APPS harness: ' + ('PASS' if alt[0] is True else 'FAIL' if alt[0] is False else 'UNKNOWN')
                        + f' ({alt[1]})')
            log_event(f'GRADING {len(seen)}/{planned} task={task_id}: {label} '
                      f'({final[1]}, {final[2]}){alt_note}; running Pass@1={rate} '
                      f'({correct}/{len(seen)} scored; {known} known; {len(seen)-known} unknown not graded)', level)
            # Keep diagnostics even if testing is interrupted after this task.
            atomic_frame(pd.DataFrame(outputs), OFFICIAL_RESULTS_CSV)
            save_level_records(pd.DataFrame(outputs), 'official_test_results.csv')
        result_table = pd.DataFrame(outputs)
        print('Saved APPS test results:', OFFICIAL_RESULTS_CSV.resolve())
        print('\nFAILURE TYPES (error type, where it failed):')
        print(result_table.groupby(['error_type', 'failure_location']).size().to_string())
        flipped = int((result_table['raw_pass'].eq(False) & result_table['official_pass'].eq(True)).sum())
        print(f'Tasks that failed only because of the model\'s extra top-level code: {flipped}')
        if len(result_table) and 'inprocess_pass' in result_table:
            graded = result_table[result_table['official_pass'].map(parse_pass).isin([True, False])]
            stdin_graded = graded[graded['problem_type'].eq('standard_input')]
            if GRADING_STDIN_RUNNER == 'process' and GRADING_ALSO_INPROCESS and len(stdin_graded):
                a = int(stdin_graded['official_pass'].map(parse_pass).eq(True).sum())
                b = int(stdin_graded['inprocess_pass'].map(parse_pass).eq(True).sum())
                print(f'\nSTDIN GRADER COMPARISON ({len(stdin_graded)} graded standard-input tasks): judge-style process '
                      f'runner {a} pass; original in-process APPS harness {b} pass')
                only = stdin_graded[stdin_graded['official_pass'].map(parse_pass).eq(True)
                                    & ~stdin_graded['inprocess_pass'].map(parse_pass).eq(True)]
                if len(only):
                    print('  passed only judge-style (harness artifact in the original):', ', '.join(only['task_id'].astype(str)))
            used = graded['io_constructs'].fillna('').astype(str).str.split(';').explode()
            used = used[used != '']
            if len(used):
                print('I/O constructs the original APPS harness mishandles, in graded candidates:', used.value_counts().to_dict())
            silent = stdin_graded[stdin_graded['reads_stdin'].map(parse_pass).eq(False)]
            if len(silent):
                print(f'Standard-input tasks whose code never reads stdin (e.g. a hard-coded example): {len(silent)} '
                      f'({", ".join(silent["task_id"].astype(str))})')
        return result_table


    EVALUATOR_DIR = Path(os.environ.get('APPS_EVALUATOR_DIR',str(ROOT/'apps_repo'/'eval'))).expanduser().resolve()
    GRADE_READY=False
    if ENABLE_LOCAL_OFFICIAL_TESTS and MODE in {'collect','regrade','preflight'}:
        try:
            if os.name!='posix' or not hasattr(signal,'SIGALRM'):
                raise RuntimeError('Mandatory APPS grading requires Linux/macOS/WSL2. Run the entire experiment in an isolated Linux environment with CUDA.')
            entry=EVALUATOR_DIR/'testing_util.py'
            if not entry.is_file():
                checkout=EVALUATOR_DIR.parent
                if checkout.exists():
                    raise FileNotFoundError(f'Existing APPS checkout incomplete: {entry}')
                subprocess.check_call(['git','clone','https://github.com/hendrycks/apps.git',str(checkout)])
                if not entry.is_file():
                    raise FileNotFoundError(f'APPS testing_util.py missing: {entry}')
            print('APPS evaluator:',entry,flush=True)
            print('Grader Python:',os.environ.get('APPS_GRADER_PYTHON',sys.executable),flush=True)
            print('WARNING: evaluator executes Python. Use an isolated disposable environment with networking disabled.',flush=True)
            GRADE_READY=bool(grader_preflight())
            GRADER_STATUS='preflight_passed' if GRADE_READY else 'preflight_failed'
        except Exception as exc:
            GRADER_SETUP_ERROR=f'{type(exc).__name__}: {exc}'
            GRADER_STATUS='setup_error'
            print('GRADER SETUP ERROR:',GRADER_SETUP_ERROR,flush=True)
        if not GRADE_READY:
            ENABLE_LOCAL_OFFICIAL_TESTS=False
            print('Grading unavailable. Diagnostics:',LOG_DIR.resolve(),flush=True)
            print('Do not interpret ungraded solutions as incorrect.',flush=True)
    else:
        GRADER_STATUS='replay_existing_results' if MODE=='replay' else 'disabled_by_configuration'
    (OUT/'grader_status.json').write_text(json.dumps({
        'mode':MODE,'grade_mode':GRADE_MODE,'status':GRADER_STATUS,'ready':GRADE_READY,
        'error':GRADER_SETUP_ERROR,'evaluator_dir':str(EVALUATOR_DIR),
        'timeout_mechanism':TIMEOUT_MECHANISM,
        'log_dir':str(LOG_DIR.resolve())},indent=2),encoding='utf-8')
    if MODE=='preflight':
        print('Preflight complete. No model generation performed.',flush=True)
        raise SystemExit(0 if GRADE_READY else 2)
    if MODE in {'collect','regrade'} and not GRADE_READY:
        raise RuntimeError('Mandatory APPS grader preflight failed. No inference or regrading was performed. See grader_status.json and grader_preflight.csv.')

    if IMPORT_RESULTS_ONLY:
        if not (OUT / 'all_attempts.jsonl').is_file():
            raise FileNotFoundError('Saved all_attempts.jsonl does not exist. Check RUN_ID and APPS_ROOT.')
        attempts = pd.read_json(OUT / 'all_attempts.jsonl', lines=True, dtype={'task_id':str,'code':str,'code_sha256':str})
        attempts['code'] = attempts['code'].astype(str)
        attempts['task_id'] = attempts['task_id'].astype(str)
        if 'code_sha256' not in attempts.columns:
            raise ValueError('all_attempts.csv has no code_sha256; it predates this version. Re-run generation.')
        if attempts.get('prompt_format', pd.Series(dtype=str)).ne(PROMPT_FORMAT).any():
            raise ValueError('all_attempts.csv was generated with a different prompt format; '
                             'set IMPORT_RESULTS_ONLY=False and regenerate.')
        attempts['code_sha256'] = attempts['code_sha256'].astype(str).str.lower()
        run_ids = attempts['run_id'].dropna().unique() if 'run_id' in attempts else []
        if len(run_ids) != 1:
            raise ValueError(f'all_attempts.csv should come from exactly one run; found run_ids {list(run_ids)}')
        if str(run_ids[0]) != RUN_ID:
            raise ValueError(f'all_attempts.jsonl belongs to run {run_ids[0]}, but RUN_ID={RUN_ID}. '
                             'Set the RUN_ID environment variable to the original run ID.')
        attempts = attempts.drop(columns=[c for c in ('official_pass', 'pass_at_1', 'correctness_unknown', 'scoring_policy', 'inprocess_pass') if c in attempts.columns])
        print(f'IMPORT_RESULTS_ONLY: reloaded {len(attempts)} attempts from run {RUN_ID}; nothing regenerated.')
    else:
        load_model()
        warm_up()
        measure_idle_baseline()
        attempts = run_attempts()

    # Exactly one attempt per task. Enforce one-pass evaluation invariant.
    if not (attempts['attempt'].eq(1).all() and attempts['repetition'].eq(1).all()):
        raise ValueError('This dataset contains repeats/retries; use a fresh one-pass experiment.')
    if set(attempts['task_id']) != set(tasks['task_id']):
        raise ValueError('Attempt IDs differ from selected task manifest')
    if not attempts['model'].eq(MODEL_ID).all():
        raise ValueError('Stored model ID does not match configuration')
    if not attempts['task_id'].is_unique:
        raise ValueError('Expected exactly one row for each selected APPS task.')

    def require_saved_grades(attempt_rows, results):
        expected=set(zip(attempt_rows['task_id'].astype(str),attempt_rows['code_sha256'].astype(str)))
        actual=set(zip(results['task_id'].astype(str),results['code_sha256'].astype(str)))
        if expected!=actual or len(results)!=len(attempt_rows):
            raise ValueError('Replay requires matching saved grade records. Run APPS_MODE=regrade first.')
        if not results['official_pass'].map(parse_pass).notna().any():
            raise ValueError('Replay requires at least one known grade. Run APPS_MODE=regrade first.')
        return results

    replay_grades=None
    if MODE=='replay':
        replay_grades=require_saved_grades(attempts,load_code_keyed(OFFICIAL_RESULTS_CSV,['official_pass']))

    # ===================== OFFLINE DIAGNOSTICS =====================
    # No CodeCarbon tracker is running here. No candidate is regenerated.
    RADON_FIELDS = ('loc', 'sloc', 'lloc', 'cyclomatic_complexity_mean',
                    'cyclomatic_complexity_max', 'halstead_volume', 'halstead_difficulty',
                    'halstead_effort', 'maintainability_index', 'ast_nodes', 'ast_depth')
    UE_FIELDS = ('mean_token_entropy', 'normalized_token_entropy', 'max_token_entropy',
                 'std_token_entropy', 'mean_token_probability', 'mean_negative_log_likelihood',
                 'perplexity', 'sequence_uncertainty')
    DIAGNOSTIC_FIELDS = ([f'{p}_{f}' for p in ('generated', 'reference') for f in RADON_FIELDS]
                         + ['generated_reference_loc_ratio', 'generated_reference_cc_ratio']
                         + list(UE_FIELDS))


    def structure_metrics(code, prefix):
        out = {f'{prefix}_{f}': np.nan for f in RADON_FIELDS}
        out[f'{prefix}_radon_status'] = 'ok'
        try:
            if not code.strip():
                raise ValueError('empty code')
            tree = ast.parse(code)
            compile(tree, '<static-analysis>', 'exec')  # compile only; never executes code
            raw = radon_raw(code)
            # Radon returns class aggregates and method blocks. Avoid counting methods
            # twice or mixing class aggregate scores with function-level scores.
            from radon.visitors import Function
            blocks = cc_visit(code)
            functions = []
            def visit_block(b):
                if isinstance(b, Function):
                    functions.append(b.complexity)
                    for child in b.closures:
                        visit_block(child)
                else:
                    for child in getattr(b, 'inner_classes', []):
                        visit_block(child)
            for b in blocks:
                visit_block(b)
            h = h_visit(code).total
            stack = [(tree, 1)]
            depth = nodes = 0
            while stack:
                node, d = stack.pop()
                nodes += 1
                depth = max(depth, d)
                stack.extend((child, d+1) for child in ast.iter_child_nodes(node))
            values = dict(loc=raw.loc, sloc=raw.sloc, lloc=raw.lloc,
                          cyclomatic_complexity_mean=float(np.mean(functions)) if functions else np.nan,
                          cyclomatic_complexity_max=max(functions) if functions else np.nan,
                          halstead_volume=h.volume, halstead_difficulty=h.difficulty,
                          halstead_effort=h.effort, maintainability_index=mi_visit(code, multi=True),
                          ast_nodes=nodes, ast_depth=depth)
            out.update({f'{prefix}_{k}': v for k, v in values.items()})
        except Exception as exc:
            out[f'{prefix}_radon_status'] = f'{type(exc).__name__}: {exc}'
        return out


    def uncertainty_metrics(prompt_ids, generated_ids):
        # Teacher-forced replay of the original workflow candidate. Raw model logits,
        # not logits altered by generation processors. Include terminal EOS if present.
        # LM-Polygraph's estimator consumes one entropy vector per sequence.
        if not isinstance(prompt_ids, (list, tuple, np.ndarray)) or not isinstance(generated_ids, (list, tuple, np.ndarray)):
            raise ValueError('Exact token IDs unavailable; cannot reconstruct uncertainty reliably')
        if len(prompt_ids) == 0 or len(generated_ids) == 0:
            raise ValueError('Empty prompt or generated token sequence')
        ids = torch.tensor([list(prompt_ids) + list(generated_ids)], device=device, dtype=torch.long)
        start = len(prompt_ids)-1
        n = len(generated_ids)
        entropies, selected_logp = [], []
        with torch.inference_mode():
            # A single forward pass with no new generation. Chunk only the probability
            # calculation; model output logits can still require substantial GPU memory.
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
            vocab = logits.shape[-1]
            for i in range(0, n, REPLAY_CHUNK_TOKENS):
                k = min(n, i + REPLAY_CHUNK_TOKENS)
                lp = torch.log_softmax(logits[0, start+i:start+k].float(), dim=-1)
                probs = lp.exp()
                entropy = -torch.where(probs > 0, probs * lp, 0.0).sum(dim=-1)
                target = ids[0, len(prompt_ids)+i:len(prompt_ids)+k]
                selected_logp.extend(lp.gather(1, target[:, None]).squeeze(1).cpu().tolist())
                entropies.extend(entropy.cpu().tolist())
            del logits
        e = np.asarray(entropies, dtype=float)
        logp = np.asarray(selected_logp, dtype=float)
        if not np.isfinite(e).all() or not np.isfinite(logp).all():
            raise ValueError('Nonfinite replay statistics')
        mean_entropy = float(MeanTokenEntropy()({'entropy': [e]})[0])
        nll = float(-logp.mean())
        return dict(mean_token_entropy=mean_entropy,
                    normalized_token_entropy=mean_entropy/np.log(vocab),
                    max_token_entropy=float(e.max()), std_token_entropy=float(e.std()),
                    mean_token_probability=float(np.exp(logp).mean()),
                    mean_negative_log_likelihood=nll,
                    perplexity=float(np.exp(nll)) if nll < 709 else np.nan,
                    sequence_uncertainty=mean_entropy,
                    uncertainty_tokens=n, uncertainty_status='ok')


    class ModelStateError(RuntimeError):
        """The model could not be put back as it was; every later measurement would be invalid, so stop."""

    @contextlib.contextmanager
    def float32_model():
        """Temporarily cast the model to float32, then put every parameter and buffer back in its own dtype
        (fp16/bf16 -> fp32 -> fp16/bf16 is exact). Buffers kept in float32 by the model (e.g. rotary inv_freq)
        stay float32: a plain model.half() afterwards would have changed them."""
        before = {('p', n): t.dtype for n, t in model.named_parameters()}
        before.update({('b', n): t.dtype for n, t in model.named_buffers()})
        try:
            model.float()
            yield
        finally:
            for n, p in model.named_parameters():
                want = before.get(('p', n))
                if want is not None and p.dtype != want:
                    p.data = p.data.to(want)
            for n, b in model.named_buffers():
                want = before.get(('b', n))
                if want is not None and b.dtype != want:
                    owner, _, attr = n.rpartition('.')
                    (model.get_submodule(owner) if owner else model)._buffers[attr] = b.to(want)
            after = {('p', n): t.dtype for n, t in model.named_parameters()}
            after.update({('b', n): t.dtype for n, t in model.named_buffers()})
            if after != before:
                raise ModelStateError('float32 fallback did not restore the model dtypes')

    def mi_replay(row, task_index):
        """Teacher-forced instrumentation of EXACT saved IDs; outside energy measurement.
    Vectors are recorded at predictor positions, i.e. position p predicts token p+1.
    This is observational data, plus optional controlled zero-head intervention.
    """
        prompt, generated = row.get('prompt_token_ids'), row.get('generated_token_ids')
        if not isinstance(prompt,(list,tuple,np.ndarray)) or not isinstance(generated,(list,tuple,np.ndarray)) or not len(prompt) or not len(generated):
            raise ValueError('Missing exact prompt/generated token IDs')
        prompt, generated = list(map(int,prompt)), list(map(int,generated))
        ids=torch.tensor([prompt+generated],dtype=torch.long,device=device)
        n=len(generated); start=len(prompt)-1
        positions=torch.arange(start,start+n,device=device)
        sampled=np.unique(np.rint(np.linspace(start,start+n-1,min(n,MI_MAX_POSITIONS))).astype(int))
        saved_positions=np.unique(np.r_[0,len(prompt)-1,sampled])
        save_idx=torch.as_tensor(saved_positions,device=device,dtype=torch.long)
        layers=decoder_layers()
        heads=int(model.config.num_attention_heads)
        lens_norm=final_norm(); lens_head=model.get_output_embeddings()
        key=f"{row['repetition']}_{row['attempt']}_{hashlib.sha256(str(row['task_id']).encode()).hexdigest()[:16]}"
        folder=OUT/'mi_replay'; folder.mkdir(exist_ok=True)
        ident=dict(run_id=RUN_ID,task_id=str(row['task_id']),repetition=row['repetition'],attempt=row['attempt'],
                   code_sha256=row['code_sha256'],model=MODEL_ID)
        pred_index=np.arange(n); pred_position=start+pred_index; gen_ids=np.asarray(generated,dtype=np.int64)
        stats=[]; head_rows=[]; arrays={}; handles=[]; head_norms={}; lens_top1={}
        all_ids=np.asarray(prompt+generated,dtype=np.int64)
        arrays['sequence_token_ids']=all_ids
        arrays['sampled_positions']=saved_positions
        arrays['sampled_input_token_ids']=all_ids[saved_positions]
        arrays['sampled_next_token_ids']=all_ids[saved_positions+1]
        # Full per-token files only for the detail subset (SUBSET_RANK < MI_DETAIL_TASK_LIMIT, or every task when 0).
        # Every task still gets the token table (logit lens, settling layer) and per-layer/per-head mean summaries.
        detail = MI_DETAIL_TASK_LIMIT == 0 or task_index < MI_DETAIL_TASK_LIMIT
        # v7: residual outputs at EVERY generated predictor position, for probes and SAEs (detail subset only).
        probe_layers=probe_layer_indices(len(layers)) if (MI_PROBES or MI_SAE) and detail else []
        probe_arrays={}
        pending={}
        def as_tensor(x):
            return x[0] if isinstance(x,(tuple,list)) else x
        def capture(layer,component,t):
            t=as_tensor(t)
            if not isinstance(t,torch.Tensor) or t.ndim != 3:
                return
            if t.shape[1] != ids.shape[1]: return
            pred=t[0].index_select(0,positions).float()
            norms=pred.norm(dim=-1).cpu().numpy()
            means=pred.mean(dim=-1).cpu().numpy()
            stds=pred.std(dim=-1,unbiased=False).cpu().numpy()
            stats.append(pd.DataFrame({'layer':layer,'component':component,'prediction_index':pred_index,
                                       'predictor_position':pred_position,'target_token_id':gen_ids,
                                       'l2_norm':norms,'mean':means,'std':stds}))
            # Logit lens: this layer's residual stream read out through the final norm and LM head.
            if component=='residual_output' and lens_norm is not None and lens_head is not None:
                tops=[]
                for lo in range(0,n,REPLAY_CHUNK_TOKENS):
                    hh=t[0].index_select(0,positions[lo:lo+REPLAY_CHUNK_TOKENS])
                    tops.append(lens_head(lens_norm(hh)).argmax(-1).cpu().numpy())
                lens_top1[layer]=np.concatenate(tops)
            if MI_SAVE_TENSORS and detail:
                arrays[f'layer_{layer:02d}_{component}']=t[0].index_select(0,save_idx).detach().to(torch.float16).cpu().numpy()
            if component=='residual_output' and layer in probe_layers:
                probe_arrays[f'layer_{layer:02d}']=t[0].index_select(0,positions).detach().to(torch.float16).cpu().numpy()
        def pre_layer(layer):
            def fn(module,args,kwargs):
                x=args[0] if args else kwargs.get('hidden_states')
                if x is None: return
                capture(layer,'residual_input',x)
                pending[layer]=x.detach()
            return fn
        def post_layer(layer):
            def fn(module,args,output):
                result=as_tensor(output)
                capture(layer,'residual_output',result)
                if layer in pending:
                    capture(layer,'residual_delta',result-pending.pop(layer))
            return fn
        def component_hook(layer,component):
            def fn(module,args,output):
                capture(layer,component,output)
            return fn
        def head_hook(layer):
            def fn(module,args):
                x=args[0]
                if not isinstance(x,torch.Tensor) or x.ndim!=3 or x.shape[-1]%heads:
                    return
                # Input to o_proj is concatenated attention-head context (before output projection).
                capture(layer,'attention_head_context',x)
                pred=x[0].index_select(0,positions).reshape(n,heads,-1).float()
                norms=pred.norm(dim=-1).cpu().numpy()
                head_norms[layer]=norms.mean(axis=0)
                head_rows.append(pd.DataFrame({'layer':layer,'head':np.tile(np.arange(heads),n),
                    'prediction_index':np.repeat(pred_index,heads),'predictor_position':np.repeat(pred_position,heads),
                    'target_token_id':np.repeat(gen_ids,heads),'context_l2_norm':norms.reshape(-1)}))
            return fn
        for i,layer in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(pre_layer(i),with_kwargs=True))
            handles.append(layer.register_forward_hook(post_layer(i)))
            handles.append(attn_of(layer).register_forward_hook(component_hook(i,'attention_output')))
            handles.append(mlp_of(layer).register_forward_hook(component_hook(i,'mlp_output')))
            handles.append(oproj_of(layer).register_forward_pre_hook(head_hook(i)))
        def token_scores(logits):
            result=[]
            for low in range(0,n,REPLAY_CHUNK_TOKENS):
                high=min(n,low+REPLAY_CHUNK_TOKENS)
                z=logits[0,start+low:start+high].float()
                lp=torch.log_softmax(z,dim=-1); prob=lp.exp()
                ent=-torch.where(prob>0,prob*lp,0.0).sum(-1)
                top_vals,top_ids=torch.topk(lp,k=min(5,lp.shape[-1]),dim=-1)
                target=torch.tensor(generated[low:high],device=lp.device)
                chosen=lp.gather(1,target[:,None]).squeeze(1)
                chosen_logit=z.gather(1,target[:,None]).squeeze(1)
                for off in range(high-low):
                    j=low+off
                    result.append({**ident,'prediction_index':j,'predictor_position':start+j,
                        'target_token_id':generated[j],
                        'token_text':tokenizer.decode([generated[j]],skip_special_tokens=False),
                        'target_logprob':float(chosen[off]),'target_probability':float(chosen[off].exp()),
                        'target_logit':float(chosen_logit[off]),'entropy_nats':float(ent[off]),
                        'top1_top2_logprob_margin':float(top_vals[off,0]-top_vals[off,1]),
                        'top1_matches_target':int(top_ids[off,0])==generated[j],
                        'topk_token_ids':json.dumps(top_ids[off].cpu().tolist()),
                        'topk_logprobs':json.dumps(top_vals[off].cpu().tolist()),
                        'scope':'teacher_forced_raw_logits_not_generation_processor_scores'})
            return result
        full_attention=MI_CAPTURE_ATTENTION and ids.shape[-1]<=MI_ATTENTION_MAX_SEQ
        attention_status='disabled' if not MI_CAPTURE_ATTENTION else 'sequence_limit'
        # Core activation replay must succeed independently of optional attention-weight support.
        try:
            with torch.inference_mode():
                output=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                             output_attentions=False)
                baseline=token_scores(output.logits)
                del output
        finally:
            for h in handles: h.remove()
            pending.clear()
        # Settling layer: first layer from which the final token is top-1 at every later layer.
        if lens_top1 and len(lens_top1)==len(layers):
            L=len(layers); tops=np.stack([lens_top1[i] for i in range(L)])
            settled=np.full(n,L)
            for i in range(L-1,-1,-1):
                settled=np.where((tops[i]==gen_ids)&(settled==i+1),i,settled)
            for j,rec in enumerate(baseline):
                rec['settle_layer']=int(settled[j]) if settled[j]<L else None
                rec['settle_depth_fraction']=float((settled[j]+1)/L) if settled[j]<L else np.nan
            ok=settled<L
            lens_summary={'mi_logit_lens_status':'ok',
                          'mi_mean_settle_depth_fraction':float(((settled[ok]+1)/L).mean()) if ok.any() else np.nan,
                          'mi_median_settle_layer':float(np.median(settled[ok])) if ok.any() else np.nan,
                          'mi_tokens_not_settled':int((~ok).sum())}
        else:
            lens_summary={'mi_logit_lens_status':'unavailable'}
        # Request attention weights in a separate optional replay; an unsupported backend or
        # insufficient memory must not erase the core MI measurements.
        attention_share=None; attention_precision=None
        if full_attention:
            # SDPA/flash attention return no weights; use eager attention for this replay only.
            # All generation and energy measurement finished before diagnostics run.
            previous_attn=getattr(model.config,'_attn_implementation',None)
            switch_attn=previous_attn not in (None,'eager')
            def set_attn(name):
                if hasattr(model,'set_attn_implementation'):
                    model.set_attn_implementation(name)
                else:
                    model.config._attn_implementation=name
            def attention_replay():
                with torch.inference_mode():
                    att_output=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                                     output_attentions=True)
                at=getattr(att_output,'attentions',None)
                del att_output
                if at is None or not len(at) or not all(isinstance(a,torch.Tensor) for a in at):
                    return None
                return at
            def all_finite(at):
                return all(bool(torch.isfinite(a).all()) for a in at)
            try:
                if switch_attn:
                    set_attn('eager')
                at=attention_replay()
                if at is None:
                    attention_status='backend_did_not_return_weights'
                elif all_finite(at):
                    attention_precision=str(next(model.parameters()).dtype)
                elif MI_ATTENTION_FP32_FALLBACK and next(model.parameters()).dtype!=torch.float32:
                    del at
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
                    with float32_model():
                        at=attention_replay()
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
                    if at is not None and all_finite(at):
                        attention_precision='float32_fallback'
                    else:
                        at=None; attention_status='nonfinite_attention_weights_after_float32'
                else:
                    at=None; attention_status='nonfinite_attention_weights'
                if at is not None:
                    P=len(prompt); share_parts=[]
                    for i,a in enumerate(at):
                        w=a[0].index_select(1,save_idx)
                        if detail:
                            arrays[f'layer_{i:02d}_attention_weights']=w.to(torch.float16).cpu().numpy()
                        share=w[...,:P].float().sum(-1).mean(0).cpu().numpy()  # mean over heads
                        share_parts.append(pd.DataFrame({'layer':i,'query_position':saved_positions,
                            'is_generated_query':saved_positions>=P-1,'attention_mass_on_prompt':share}))
                    attention_share=pd.concat(share_parts,ignore_index=True)
                    attention_status='sampled_query_rows_separate_replay_eager'+(
                        '_float32_fallback' if attention_precision=='float32_fallback' else '')
                    del at
            except ModelStateError:
                raise
            except Exception as exc:
                attention_status=f'unavailable:{type(exc).__name__}:{exc}'
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            finally:
                if switch_attn:
                    try:
                        set_attn(previous_attn)
                    except Exception as exc:
                        log_event(f'Could not restore attention backend {previous_attn}: {exc}','MI_ERROR')
        # Save observational data even if optional intervention subsequently fails.
        token_path=folder/f'{key}_tokens.csv'
        layer_path=folder/f'{key}_layers.csv.gz'
        head_path=folder/f'{key}_heads.csv.gz'
        tensor_path=folder/f'{key}_vectors.npz'
        pd.DataFrame(baseline).to_csv(token_path,index=False)
        def with_ident(parts):
            frame=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
            for k,v in reversed(list(ident.items())):
                frame.insert(0,k,v)
            return frame
        # Every task: per-layer/component and per-head MEAN summaries (small; enough for layer profiles and the
        # head-norm fingerprint). Detail subset only: the per-token tables and the sampled vectors.
        layer_mean_path=folder/f'{key}_layers_mean.csv'
        head_mean_path=folder/f'{key}_heads_mean.csv'
        if stats:
            S_=pd.concat(stats,ignore_index=True)
            with_ident([S_.groupby(['layer','component'],as_index=False)
                          .agg(tokens=('l2_norm','size'),mean_l2_norm=('l2_norm','mean'),
                               mean_mean=('mean','mean'),mean_std=('std','mean'))]).to_csv(layer_mean_path,index=False)
        if head_rows:
            H_=pd.concat(head_rows,ignore_index=True)
            with_ident([H_.groupby(['layer','head'],as_index=False)
                          .agg(tokens=('context_l2_norm','size'),mean_context_l2_norm=('context_l2_norm','mean'))]
                      ).to_csv(head_mean_path,index=False)
        vectors_written=False
        if detail:
            with_ident(stats).to_csv(layer_path,index=False)
            with_ident(head_rows).to_csv(head_path,index=False)
            if MI_SAVE_TENSORS or attention_status.startswith('sampled_query_rows'):
                np.savez_compressed(tensor_path,**arrays); vectors_written=True
        result={'mi_status':'ok','mi_detail':bool(detail),'mi_tokens_file':str(token_path),
                'mi_layers_file':str(layer_path) if detail else None,
                'mi_heads_file':str(head_path) if detail else None,
                'mi_layers_mean_file':str(layer_mean_path) if stats else None,
                'mi_heads_mean_file':str(head_mean_path) if head_rows else None,
                'mi_vectors_file':str(tensor_path) if vectors_written else None,
                'mi_attention_status':attention_status,'mi_attention_precision':attention_precision,
                'mi_prediction_count':n,'mi_layer_count':len(layers),
                'mi_sampled_vector_positions':len(saved_positions),'mi_ablation_status':'disabled'}
        result.update(lens_summary)
        if probe_arrays:
            probe_path=folder/f'{key}_probe_acts.npz'
            np.savez_compressed(probe_path,layers=np.asarray(probe_layers,dtype=np.int64),
                                prediction_index=pred_index,predictor_position=pred_position,
                                input_token_ids=all_ids[pred_position],
                                prev_input_token_ids=all_ids[np.maximum(pred_position-1,0)],
                                next_token_ids=gen_ids,**probe_arrays)
            result['mi_probe_acts_file']=str(probe_path)
        if attention_share is not None and len(attention_share):
            ap=folder/f'{key}_attention_prompt_share.csv'
            with_ident([attention_share]).to_csv(ap,index=False)
            result['mi_attention_share_file']=str(ap)
            gq=attention_share[attention_share['is_generated_query']]
            result['mi_mean_attention_on_prompt']=float(gq['attention_mass_on_prompt'].mean()) if len(gq) else np.nan
        # Separate layer timing replay: no vector copies or observational hooks.
        if device=='cuda':
            timing=[]; timing_handles=[]; starts={}
            def start_t(i):
                def fn(mod,args):
                    ev=torch.cuda.Event(enable_timing=True); ev.record(); starts[i]=ev
                return fn
            def end_t(i):
                def fn(mod,args,out):
                    ev=torch.cuda.Event(enable_timing=True); ev.record(); timing.append((i,starts.pop(i),ev))
                return fn
            try:
                for i,layer in enumerate(layers):
                    timing_handles += [layer.register_forward_pre_hook(start_t(i)),layer.register_forward_hook(end_t(i))]
                sync()
                with torch.inference_mode():
                    timed_output=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
                    del timed_output
                sync()
                lp=folder/f'{key}_layer_timing.csv'
                pd.DataFrame([{**ident,'layer':i,'cuda_ms':a.elapsed_time(b),'sequence_tokens':ids.shape[1],
                               'timing_scope':'teacher_forced_full_sequence_no_cache_separate_from_energy'}
                              for i,a,b in timing]).to_csv(lp,index=False)
                result['mi_layer_timing_file']=str(lp)
            except Exception as exc:
                result['mi_layer_timing_status']=f'{type(exc).__name__}: {exc}'
            finally:
                for h in timing_handles: h.remove()
        # Optional intervention pilot. Fixed layer/head index across GPUs (not selected on noisy norms).
        # Sham clone controls extra hook/copy overhead; no energy is attributed to this pilot.
        if MI_ENABLE_ABLATION and task_index < MI_ABLATION_TASK_LIMIT:
            try:
                i=len(layers)//2
                selected=0
                control=heads-1 if heads>1 else 0
                results=[]
                for condition,hid in [('sham',None),('zero_head_0',selected),('zero_control_head',control)]:
                    def intervene(mod,args):
                        x=args[0].clone()
                        if hid is not None:
                            v=x.reshape(*x.shape[:-1],heads,-1)
                            v[...,hid,:]=0
                        return (x,)+args[1:]
                    handle=oproj_of(layers[i]).register_forward_pre_hook(intervene)
                    try:
                        with torch.inference_mode():
                            out=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
                            scored=token_scores(out.logits)
                            del out
                        for orig,alt in zip(baseline,scored):
                            results.append({**ident,'condition':condition,'layer':i,'head':hid,
                                'prediction_index':orig['prediction_index'],'target_token_id':orig['target_token_id'],
                                'baseline_target_logprob':orig['target_logprob'],'intervened_target_logprob':alt['target_logprob'],
                                'delta_target_logprob':alt['target_logprob']-orig['target_logprob'],
                                'baseline_top1_matches':orig['top1_matches_target'],'intervened_top1_matches':alt['top1_matches_target'],
                                'scope':'teacher_forced_all_positions_head_output_ablation_not_free_generation'})
                    finally:
                        handle.remove()
                ab=folder/f'{key}_ablation.csv'
                pd.DataFrame(results).to_csv(ab,index=False)
                result.update(mi_ablation_status='ok',mi_ablation_file=str(ab))
            except Exception as exc:
                result['mi_ablation_status']=f'unavailable:{type(exc).__name__}:{exc}'
                if torch.cuda.is_available(): torch.cuda.empty_cache()
        # Layer-skip ablation: replace each decoder layer's output with its input (teacher-forced).
        if MI_LAYER_ABLATION and task_index < MI_ABLATION_TASK_LIMIT:
            def quick_scores(logits):
                lps=[]; hits=[]
                for lo in range(0,n,REPLAY_CHUNK_TOKENS):
                    hi=min(n,lo+REPLAY_CHUNK_TOKENS)
                    lp=torch.log_softmax(logits[0,start+lo:start+hi].float(),dim=-1)
                    tgt=torch.tensor(generated[lo:hi],device=lp.device)
                    lps.append(lp.gather(1,tgt[:,None]).squeeze(1).cpu().numpy())
                    hits.append((lp.argmax(-1)==tgt).cpu().numpy())
                return np.concatenate(lps), np.concatenate(hits)
            try:
                base_lp=np.array([b['target_logprob'] for b in baseline])
                base_hit=np.array([b['top1_matches_target'] for b in baseline],dtype=float)
                skip_rows=[]
                for li,layer in enumerate(layers):
                    held={}
                    def grab(mod,args,kwargs):
                        held['x']=args[0] if args else kwargs.get('hidden_states')
                    def skip(mod,args,kwargs,output):
                        x=held.get('x')
                        if x is None: return output
                        return (x,)+tuple(output[1:]) if isinstance(output,(tuple,list)) else x
                    h1=layer.register_forward_pre_hook(grab,with_kwargs=True)
                    h2=layer.register_forward_hook(skip,with_kwargs=True)
                    try:
                        with torch.inference_mode():
                            out=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
                            lp,hit=quick_scores(out.logits)
                            del out
                    finally:
                        h1.remove(); h2.remove(); held.clear()
                    skip_rows.append({**ident,'layer':li,'mean_delta_target_logprob':float((lp-base_lp).mean()),
                                      'top1_agreement_after_skip':float(hit.mean()),
                                      'baseline_top1_agreement':float(base_hit.mean()),
                                      'scope':'teacher_forced_layer_skip_not_free_generation'})
                sp=folder/f'{key}_layer_skip_ablation.csv'
                pd.DataFrame(skip_rows).to_csv(sp,index=False)
                result.update(mi_layer_skip_status='ok',mi_layer_skip_file=str(sp))
            except Exception as exc:
                result['mi_layer_skip_status']=f'unavailable:{type(exc).__name__}:{exc}'
                if torch.cuda.is_available(): torch.cuda.empty_cache()
        return result


    # ===================== v7: SHARED HELPERS =====================
    def probe_layer_indices(n_layers):
        """Layers whose residual output is saved at every generated position (probes and SAE)."""
        fr = sorted(set(PROBE_LAYER_FRACTIONS) | ({SAE_LAYER_FRACTION} if MI_SAE else set()))
        return sorted({min(n_layers-1, max(0, int(round(f*(n_layers-1))))) for f in fr})

    def decoder_layers():
        """Decoder blocks: model.model.layers (Qwen2, Llama, Gemma, StableLM, Granite, Starcoder2) or
        model.transformer.h (GPTBigCode, e.g. bigcode/starcoder-1b)."""
        layers = getattr(getattr(model, 'model', None), 'layers', None)
        if layers is None:
            layers = getattr(getattr(model, 'transformer', None), 'h', None)
        if layers is None or not len(layers):
            raise TypeError('Expected decoder layers at model.model.layers or model.transformer.h')
        return layers

    def attn_of(layer):
        return layer.self_attn if hasattr(layer, 'self_attn') else layer.attn

    def oproj_of(layer):
        """Output projection of attention; its input is the concatenated per-head context."""
        a = attn_of(layer)
        return a.o_proj if hasattr(a, 'o_proj') else a.c_proj

    def mlp_of(layer):
        return layer.mlp

    def final_norm():
        return (getattr(getattr(model, 'model', None), 'norm', None)
                or getattr(getattr(model, 'transformer', None), 'ln_f', None))

    def segment_labels(token_texts):
        """'code' / 'prose' / 'fence' for each generated token, from the parity of ``` fences before it."""
        out, text = [], ''
        for t in token_texts:
            t = '' if t is None or (isinstance(t, float) and np.isnan(t)) else str(t)
            out.append('fence' if '`' in t else ('code' if text.count('```') % 2 == 1 else 'prose'))
            text += t
        return np.array(out, dtype=object)

    def trapezoid(y, x):
        integrate = getattr(np, 'trapezoid', None) or np.trapz
        return float(integrate(np.asarray(y, dtype=float), np.asarray(x, dtype=float)))

    def target_logprobs(logits, start, generated):
        """Teacher-forced log-prob of each generated token (raw logits, float32 softmax)."""
        n = len(generated); out = []
        tgt = torch.tensor(generated, device=logits.device)
        for lo in range(0, n, REPLAY_CHUNK_TOKENS):
            hi = min(n, lo+REPLAY_CHUNK_TOKENS)
            lp = torch.log_softmax(logits[0, start+lo:start+hi].float(), dim=-1)
            out.append(lp.gather(1, tgt[lo:hi, None]).squeeze(1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    # ===================== v7: CIRCUIT SUFFICIENCY / COMPLETENESS =====================
    def problem_span(prompt_ids, problem_text):
        """Token span of the problem statement inside the chat-formatted prompt (>= 80% of its tokens matched)."""
        import difflib
        target = tokenizer(str(problem_text).strip(), add_special_tokens=False)['input_ids']
        if not target:
            return None
        sm = difflib.SequenceMatcher(a=list(prompt_ids), b=list(target), autojunk=False)
        blocks = [b for b in sm.get_matching_blocks() if b.size >= 3]
        if not blocks:
            return None
        coverage = sum(b.size for b in blocks) / len(target)
        lo, hi = min(b.a for b in blocks), max(b.a+b.size for b in blocks)
        return (lo, hi, coverage) if coverage >= 0.8 else None

    def corrupt_prompt(prompt_ids, span, task_index):
        """Counterfactual prompt of identical length: the problem statement masked or shuffled."""
        ids = list(prompt_ids); lo, hi = span[0], span[1]
        if CIRCUIT_CORRUPTION == 'mask_problem':
            fill = tokenizer(' ', add_special_tokens=False)['input_ids']
            fill_id = fill[-1] if fill else (tokenizer.unk_token_id if tokenizer.unk_token_id is not None
                                            else tokenizer.eos_token_id)
            ids[lo:hi] = [int(fill_id)] * (hi-lo)
        else:
            rng = np.random.default_rng(SEED+task_index)
            seg = np.array(ids[lo:hi]); rng.shuffle(seg); ids[lo:hi] = seg.tolist()
        return ids

    def circuit_components():
        n_layers, heads = len(decoder_layers()), int(model.config.num_attention_heads)
        comps = [('head', l, h) for l in range(n_layers) for h in range(heads)]
        if CIRCUIT_COMPONENTS == 'heads+mlp':
            comps += [('mlp', l, -1) for l in range(n_layers)]
        return comps

    def patched_logits(ids, cache=None, source=None, patch=()):
        """Teacher-forced forward pass. cache: filled with every layer's o_proj input (all heads) and MLP
        output. source/patch: overwrite the listed components with the activations held in source."""
        layers = decoder_layers(); heads = int(model.config.num_attention_heads)
        by_layer = {}
        for kind, l, h in patch:
            by_layer.setdefault((kind, l), []).append(h)
        handles = []
        # CIRCUIT_CACHE_DEVICE='cpu' keeps the caches in CPU RAM; .to() copies are exact, so the patched values
        # (and every result) are bit-identical to keeping them on the GPU. With 'cuda' the .to() calls are no-ops.
        store = 'cpu' if CIRCUIT_CACHE_DEVICE == 'cpu' else None
        def keep(t):
            return t.detach().to(store) if store else t.detach().clone()
        def o_pre(l):
            def fn(mod, args):
                x = args[0]
                if cache is not None:
                    cache[('head', l)] = keep(x)
                hs = by_layer.get(('head', l))
                if hs:
                    v = x.clone().view(*x.shape[:-1], heads, -1)
                    s = source[('head', l)].to(x.device).view(*x.shape[:-1], heads, -1)
                    v[..., hs, :] = s[..., hs, :]
                    return (v.view_as(x),) + tuple(args[1:])
            return fn
        def mlp_post(l):
            def fn(mod, args, out):
                if cache is not None:
                    cache[('mlp', l)] = keep(out)
                if ('mlp', l) in by_layer:
                    return source[('mlp', l)].to(out.device)
            return fn
        try:
            for l, layer in enumerate(layers):
                handles.append(oproj_of(layer).register_forward_pre_hook(o_pre(l)))
                handles.append(mlp_of(layer).register_forward_hook(mlp_post(l)))
            with torch.inference_mode():
                return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        finally:
            for h in handles:
                h.remove()

    def circuit_faithfulness(attempt_rows):
        """Rank components by single-component activation patching, then measure circuit sufficiency
        (faithfulness, CPR, CMD, Retention, Rescue) and completeness over circuit sizes. Circuits are taken
        in-sample, leave-one-task-out (ranked on the other tasks) and, with CIRCUIT_REFERENCE_SCORES, from
        another GPU's scores on the other tasks; random circuits of each size give a baseline."""
        folder = OUT/'circuits'; folder.mkdir(exist_ok=True)
        comps = circuit_components(); N = len(comps)
        sizes = sorted({N} | {max(1, min(N, int(round(p*N)))) for p in CIRCUIT_PROPORTIONS})
        lookup = {str(t['task_id']): t for t in tasks.to_dict('records')}
        prepared, score_rows, status_rows = [], [], []
        # Stratified subset: tasks in SUBSET_RANK order; ti = the task's rank (also seeds its corruption/random circuits).
        ranked_rows = sorted(attempt_rows.to_dict('records'),
                             key=lambda r: SUBSET_RANK.get(str(r['task_id']), len(SUBSET_RANK)))
        for row in ranked_rows:
            ti = SUBSET_RANK.get(str(row['task_id']), len(SUBSET_RANK))
            if ti >= CIRCUIT_TASK_LIMIT:
                break
            tid = str(row['task_id'])
            prompt, generated = row.get('prompt_token_ids'), row.get('generated_token_ids')
            if not isinstance(prompt, (list, tuple, np.ndarray)) or not isinstance(generated, (list, tuple, np.ndarray)) \
                    or not len(prompt) or not len(generated):
                status_rows.append(dict(task_id=tid, circuit_status='missing_token_ids')); continue
            prompt, generated = list(map(int, prompt)), list(map(int, generated))
            span = problem_span(prompt, lookup[tid]['problem'])
            if span is None:
                status_rows.append(dict(task_id=tid, circuit_status='problem_span_not_found')); continue
            texts = [tokenizer.decode([g], skip_special_tokens=False) for g in generated]
            P = dict(task_id=tid, ti=ti, prompt=prompt, bad=corrupt_prompt(prompt, span, ti), generated=generated,
                     start=len(prompt)-1, code_mask=segment_labels(texts) == 'code', span=span)
            if P['prompt'] == P['bad']:
                status_rows.append(dict(task_id=tid, circuit_status='unchanged_corruption')); continue
            # A GPU out-of-memory error on one long task skips that task only (recorded in circuit_status.csv);
            # before, it aborted the circuit analysis for every task of the model.
            n_rows_before = len(score_rows); cc = {}
            try:
                clean = torch.tensor([P['prompt']+generated], device=device)
                corrupt = torch.tensor([P['bad']+generated], device=device)
                lp_clean = target_logprobs(patched_logits(clean, cache=cc), P['start'], generated)
                lp_cor = target_logprobs(patched_logits(corrupt), P['start'], generated)
                masks = {'all': np.ones(len(generated), bool), 'code': P['code_mask']}
                for comp in comps:
                    lp = target_logprobs(patched_logits(corrupt, source=cc, patch=[comp]), P['start'], generated)
                    rec = dict(task_id=tid, kind=comp[0], layer=comp[1], head=comp[2])
                    for sub, mk in masks.items():
                        if mk.any():
                            e = float(lp[mk].mean() - lp_cor[mk].mean())
                            rec[f'effect_{sub}'] = e; rec[f'abs_effect_{sub}'] = abs(e)
                    score_rows.append(rec)
            except torch.cuda.OutOfMemoryError:
                del score_rows[n_rows_before:]
                cc.clear(); clean = corrupt = None
                if device == 'cuda':
                    torch.cuda.empty_cache()
                status_rows.append(dict(task_id=tid, circuit_status='oom_skipped_scoring',
                                        sequence_tokens=len(P['prompt'])+len(generated)))
                log_event(f'CIRCUIT SCORING task={tid} skipped: GPU out of memory '
                          f'({len(P["prompt"])+len(generated)} tokens)', 'MI_ERROR')
                continue
            del cc
            if device == 'cuda':
                torch.cuda.empty_cache()
            status_rows.append(dict(task_id=tid, circuit_status='scored', span_start=span[0], span_end=span[1],
                                    span_coverage=span[2], base_gap_all=float(lp_clean.mean()-lp_cor.mean())))
            prepared.append(P)
            log_event(f'CIRCUIT SCORING task={tid} components={N}')
        S = pd.DataFrame(score_rows)
        S.to_csv(folder/'component_scores.csv', index=False)
        if S.empty:
            pd.DataFrame(status_rows).to_csv(folder/'circuit_status.csv', index=False)
            return {'circuit_status': 'no_scored_tasks', 'circuit_tasks': 0}
        key_cols = ['kind', 'layer', 'head']
        rank_col = ('abs_effect_all' if CIRCUIT_RANK == 'abs' else 'effect_all')
        def order_from(frame):
            return [tuple(x) for x in frame.sort_values([rank_col]+key_cols, ascending=[False,True,True,True], kind='mergesort')[key_cols]
                    .itertuples(index=False, name=None)]
        reference = None
        if CIRCUIT_REFERENCE_SCORES:
            ref_path = Path(CIRCUIT_REFERENCE_SCORES).expanduser().resolve()
            ref_meta = json.loads((ref_path.parent.parent/'metadata.json').read_text(encoding='utf-8'))
            if ref_meta.get('model') != MODEL_ID or ref_meta.get('resolved_model_revision') != getattr(model.config, '_commit_hash', None):
                raise ValueError('Reference scores must come from the identical model and revision')
            if not ref_meta.get('resolved_model_revision'):
                raise ValueError('Reference transfer requires a recorded immutable model revision')
            ref_cfg = ref_meta.get('v7_analyses', {}).get('circuit', {})
            if ref_cfg.get('components') != CIRCUIT_COMPONENTS or ref_cfg.get('corruption') != CIRCUIT_CORRUPTION:
                raise ValueError('Reference configuration must match circuit components and corruption')
            reference = pd.read_csv(ref_path, dtype={'task_id': str})
            if set(map(tuple, reference[key_cols].drop_duplicates().to_numpy())) != set(comps):
                raise ValueError('Reference component universe differs from current model')
            if reference.duplicated(['task_id'] + key_cols).any() or not np.isfinite(reference[rank_col]).all():
                raise ValueError('Invalid reference scores: duplicate components or nonfinite scores')
        curve_rows, selection_rows = [], []
        full_set = frozenset(comps)
        for P in prepared:
            n_curve_before, n_sel_before = len(curve_rows), len(selection_rows)
            cc = xc = memo = random_lps = None
            try:
                tid, gen, start = P['task_id'], P['generated'], P['start']
                clean = torch.tensor([P['prompt']+gen], device=device)
                corrupt = torch.tensor([P['bad']+gen], device=device)
                cc, xc = {}, {}
                lp = {'clean': target_logprobs(patched_logits(clean, cache=cc), start, gen),
                      'corrupt': target_logprobs(patched_logits(corrupt, cache=xc), start, gen)}
                lp['empty'] = target_logprobs(patched_logits(clean, source=xc, patch=comps), start, gen)
                # One forward pass per distinct (run, circuit); identical circuits from different rankings (always
                # the full set, often the smallest sizes) and the random circuits are computed once per task.
                # Size 0 and the full set need no pass: they are these definitions exactly.
                memo = {('circuit', frozenset()): lp['empty'], ('complement', frozenset()): lp['clean'],
                        ('circuit_only', frozenset()): lp['corrupt'],
                        ('circuit', full_set): lp['clean'], ('complement', full_set): lp['empty']}
                def run(kind, C):
                    key = (kind, frozenset(C))
                    if key not in memo:
                        if kind == 'circuit':         # MIB: clean run, every component OUTSIDE the circuit corrupted
                            ids_, src, pt = clean, xc, [c for c in comps if c not in key[1]]
                        elif kind == 'complement':    # "none": clean run, circuit components corrupted
                            ids_, src, pt = clean, xc, list(C)
                        else:                         # "circuit_only": corrupted run, circuit restored from the clean run
                            ids_, src, pt = corrupt, cc, list(C)
                        memo[key] = target_logprobs(patched_logits(ids_, source=src, patch=pt), start, gen)
                    return memo[key]
                orders = {'in_sample': order_from(S[S.task_id == tid])}
                others = S[S.task_id != tid]
                if len(others):
                    orders['leave_one_task_out'] = order_from(others.groupby(key_cols, as_index=False)[rank_col].mean())
                if reference is not None:
                    ref_other = reference[reference.task_id != tid]
                    ref_complete = ref_other.groupby('task_id').size()
                    ref_other = ref_other[ref_other.task_id.isin(ref_complete[ref_complete == N].index)]
                    if len(ref_other):
                        orders['reference_gpu_heldout'] = order_from(ref_other.groupby(key_cols, as_index=False)[rank_col].mean())
                # Random circuits of each size: CIRCUIT_RANDOM_REPEATS draws per task, shared by every ranking.
                rng = np.random.default_rng(SEED + 1000 + P['ti'])
                random_orders = [rng.permutation(N) for _ in range(CIRCUIT_RANDOM_REPEATS)]
                random_lps = {n_c: [run('circuit', [comps[i] for i in ro[:n_c]]) for ro in random_orders]
                              for n_c in [0] + sizes}
                for source_name, order in orders.items():
                    if len(order) != N or set(order) != set(comps):
                        raise ValueError('Incomplete component ranking')
                    selection_rows.extend(dict(task_id=tid, ranking=source_name, rank=r+1, kind=c[0], layer=c[1], head=c[2])
                                          for r,c in enumerate(order))
                    for n_c in [0] + sizes:
                        C = order[:n_c]
                        lpk = {'circuit': run('circuit', C), 'complement': run('complement', C),
                               'circuit_only': run('circuit_only', C), 'random': np.mean(random_lps[n_c], axis=0)}
                        for sub, mk in {'all': np.ones(len(gen), bool), 'code': P['code_mask']}.items():
                            if not mk.any():
                                continue
                            m = {k: float(v[mk].mean()) for k, v in {**lp, **lpk}.items()}
                            full_gap = m['clean'] - m['empty']; base_gain = m['clean'] - m['corrupt']
                            faith_reliable = bool(np.isfinite(full_gap) and full_gap >= CIRCUIT_MIN_GAP)
                            rescue_reliable = bool(np.isfinite(base_gain) and base_gain >= CIRCUIT_MIN_GAP)
                            def f(x):
                                return (x - m['empty'])/full_gap if faith_reliable else np.nan
                            gain_c = m['circuit_only'] - m['corrupt']   # dP(circuit_only)
                            gain_n = m['complement'] - m['corrupt']     # dP(none): circuit corrupted in the clean run
                            random_f = [f(float(v[mk].mean())) for v in random_lps[n_c]]
                            curve_rows.append(dict(
                                task_id=tid, ranking=source_name, subset=sub, n_components=n_c, total_components=N,
                                proportion=n_c/N, tokens=int(mk.sum()), m_clean=m['clean'], m_corrupt=m['corrupt'],
                                m_empty=m['empty'], m_circuit=m['circuit'], m_complement=m['complement'],
                                m_circuit_only=m['circuit_only'], m_random=m['random'],
                                faithfulness=f(m['circuit']), faithfulness_random=f(m['random']),
                                faithfulness_random_sd=float(np.std(random_f)) if faith_reliable else np.nan,
                                complement_faithfulness=f(m['complement']), completeness=1-f(m['complement']),
                                retention=gain_c/base_gain if rescue_reliable else np.nan,
                                rescue=gain_c-gain_n,
                                circuit_only_gain=gain_c, none_gain=gain_n,
                                necessity_nats=m['clean']-m['complement'],
                                base_gain=base_gain, full_gap=full_gap, random_repeats=CIRCUIT_RANDOM_REPEATS,
                                faithfulness_reliable=faith_reliable, rescue_reliable=rescue_reliable,
                                reliable=faith_reliable and rescue_reliable))
                passes = len(memo) - 5
                del cc, xc, memo, random_lps
                if device == 'cuda':
                    torch.cuda.empty_cache()
                log_event(f'CIRCUIT EVALUATION task={tid} sizes={sizes} patched_forward_passes={passes}')
            except torch.cuda.OutOfMemoryError:
                # Out of GPU memory on this task only: drop its partial rows, free memory, go on with the next task.
                del curve_rows[n_curve_before:]; del selection_rows[n_sel_before:]
                cc = xc = memo = random_lps = clean = corrupt = lp = None
                if device == 'cuda':
                    torch.cuda.empty_cache()
                for srow in status_rows:
                    if srow.get('task_id') == P['task_id'] and srow.get('circuit_status') == 'scored':
                        srow['circuit_status'] = 'oom_skipped_evaluation'
                log_event(f"CIRCUIT EVALUATION task={P['task_id']} skipped: GPU out of memory "
                          f"({len(P['prompt'])+len(P['generated'])} tokens)", 'MI_ERROR')
                continue
        pd.DataFrame(selection_rows).to_csv(folder/'circuit_rankings.csv', index=False)
        curves = pd.DataFrame(curve_rows)
        curves.to_csv(folder/'faithfulness_curves.csv', index=False)
        summary_rows = []
        if len(curves):
            for (tid, src, sub), g in curves.groupby(['task_id', 'ranking', 'subset']):
                g = g.sort_values('proportion')
                # Areas over circuit size k in [0, 1]; the curves carry their exact size-0 point.
                k = g.proportion.to_numpy(float)
                def col(name):
                    return g[name].to_numpy(float)
                def area(name):
                    return trapezoid(col(name), k)
                def at5(name):
                    return float(np.interp(0.05, k, col(name)))
                summary_rows.append(dict(
                    task_id=tid, ranking=src, subset=sub,
                    CPR=area('faithfulness'), CMD=trapezoid(np.abs(1-col('faithfulness')), k),
                    CPR_random=area('faithfulness_random'), CMD_random=trapezoid(np.abs(1-col('faithfulness_random')), k),
                    integrated_completeness=area('completeness'),
                    integrated_retention=area('retention'), integrated_rescue=area('rescue'),
                    faithfulness_at_5pct=at5('faithfulness'), completeness_at_5pct=at5('completeness'),
                    retention_at_5pct=at5('retention'), rescue_at_5pct=at5('rescue'),
                    base_gain=float(g.base_gain.iloc[0]), full_gap=float(g.full_gap.iloc[0]),
                    faithfulness_reliable=bool(g.faithfulness_reliable.all()),
                    rescue_reliable=bool(g.rescue_reliable.all()), reliable=bool(g.reliable.all())))
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(folder/'circuit_summary.csv', index=False)
        pd.DataFrame(status_rows).to_csv(folder/'circuit_status.csv', index=False)
        if len(summary):
            print('\nCIRCUIT FAITHFULNESS (mean over reliable tasks)')
            print(summary[summary.reliable].groupby(['ranking', 'subset'])[
                ['CPR', 'CMD', 'CPR_random', 'integrated_completeness', 'retention_at_5pct',
                 'rescue_at_5pct']].mean().round(3).to_string())
        return {'circuit_status': 'ok', 'circuit_tasks': len(prepared), 'circuit_components': N,
                'circuit_sizes': [0] + sizes, 'circuit_rankings': sorted(set(curves.ranking)) if len(curves) else [],
                'circuit_folder': str(folder)}

    # ===================== v7: PROBE DECONFOUNDING =====================
    def probe_deconfounding(attempt_rows):
        """Linear probes on saved residual streams, with
        (i) a control task (Hewitt and Liang 2019: labels assigned at random per input-token type, same class
            balance), giving selectivity = real - control at the same fixed probe C;
        (ii) a LOCAL surface baseline (current/previous token identity, their bigram, causal position, token
            formatting) whose C is chosen by an inner GroupKFold inside each outer training fold, giving the
            probe's gain over surface cues;
        (iii) a matched evaluation restricted to input-token types seen with both labels in the outer training
            fold (decided from training labels only).
        next_token_in_code is a deterministic function of the generated prefix (``` parity), so its prefix-rule
        accuracy (1.0) is reported as a ceiling, never folded into the baseline. All folds are grouped by task."""
        import keyword
        from scipy import sparse
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import GroupKFold
        from sklearn.feature_extraction import FeatureHasher
        folder = OUT/'probes'; folder.mkdir(exist_ok=True)
        parts = []
        probe_rows = sorted(attempt_rows.to_dict('records'),
                            key=lambda r: SUBSET_RANK.get(str(r['task_id']), len(SUBSET_RANK)))
        if PROBE_TASK_LIMIT > 0:
            probe_rows = probe_rows[:PROBE_TASK_LIMIT]   # stratified subset (all three difficulty levels)
        for row in probe_rows:
            pf, tf = row.get('mi_probe_acts_file'), row.get('mi_tokens_file')
            if not isinstance(pf, str) or not Path(pf).is_file() or not isinstance(tf, str) or not Path(tf).is_file():
                continue
            z = np.load(pf); tok = pd.read_csv(tf).sort_values('prediction_index')
            if (len(tok) != len(z['prediction_index'])
                    or not np.array_equal(tok['prediction_index'].to_numpy(), z['prediction_index'])
                    or not np.array_equal(tok['target_token_id'].to_numpy(), z['next_token_ids'])):
                log_event(f'Probe data skipped for task {row.get("task_id")}: token table and activations disagree',
                          'MI_ERROR')
                continue
            texts = tok['token_text'].fillna('').astype(str).tolist()
            parts.append(dict(task=str(row['task_id']), z={k: z[k] for k in z.files}, texts=texts,
                              seg=segment_labels(texts), entropy=tok['entropy_nats'].to_numpy(float)))
        if len(parts) < 2:
            return {'probe_status': 'too_few_tasks'}
        layers = [int(x) for x in parts[0]['z']['layers']]
        groups = np.concatenate([[p['task']]*len(p['texts']) for p in parts])
        cur = np.concatenate([p['z']['input_token_ids'] for p in parts]).astype(int)
        prev = np.concatenate([p['z']['prev_input_token_ids'] for p in parts]).astype(int)
        seg = np.concatenate([p['seg'] for p in parts]); ent = np.concatenate([p['entropy'] for p in parts])
        nxt_text = sum((p['texts'] for p in parts), [])
        pos = np.concatenate([np.arange(len(p['texts'])) for p in parts])
        # Fence parity of the generated prefix only (never the target token or anything after it).
        def prefix_states(texts):
            prefix, states = '', []
            for t in texts:
                states.append(int(prefix.count('```') % 2 == 1))
                prefix += t
            return states
        prefix_code = np.concatenate([prefix_states(p['texts']) for p in parts])
        # Fixed entropy cutoff (PROBE_ENTROPY_CUTOFF), not a quantile estimated on evaluation tasks.
        labels = {'next_token_in_code': ((seg == 'code').astype(int), seg != 'fence'),
                  'high_entropy': ((ent > PROBE_ENTROPY_CUTOFF).astype(int), np.isfinite(ent)),
                  'next_token_python_keyword': (np.array([keyword.iskeyword(t.strip()) for t in nxt_text], int),
                                                np.ones(len(ent), bool))}
        decode_cache = {}
        def tok_text(i):
            if i not in decode_cache:
                decode_cache[i] = tokenizer.decode([int(i)], skip_special_tokens=False)
            return decode_cache[i]
        def surface_dict(j):
            # Local cues only. The prefix's fence state is left out on purpose: for next_token_in_code it IS the
            # label, which would make the baseline perfect by construction (see prefix_fence_rule_acc).
            t = tok_text(cur[j])
            return {f'cur={cur[j]}': 1, f'prev={prev[j]}': 1, f'bigram={prev[j]}_{cur[j]}': 1,
                    f'pos_bucket={int(np.log2(1+pos[j]))}': 1, 'log_pos': float(np.log1p(pos[j])),
                    'has_backtick': int('`' in t), 'has_newline': int('\n' in t),
                    'lead_spaces': min(16, len(t)-len(t.lstrip(' '))),
                    'is_alpha': int(t.strip().isalpha()), 'is_digit': int(t.strip().isdigit()),
                    'is_punct': int(bool(t.strip()) and not any(ch.isalnum() for ch in t)), 'char_len': min(16, len(t))}
        surface = FeatureHasher(n_features=PROBE_HASH_FEATURES, input_type='dict', alternate_sign=False) \
            .transform(surface_dict(j) for j in range(len(cur))).tocsr()
        n_groups = len(set(groups)); folds = min(PROBE_MAX_FOLDS, n_groups)
        def design(tr, te, dense, sparse_X):
            """Training and test matrices; dense inputs are standardised on the training rows only."""
            parts_tr, parts_te = [], []
            if dense is not None:
                sc = StandardScaler().fit(dense[tr])
                parts_tr.append(sc.transform(dense[tr])); parts_te.append(sc.transform(dense[te]))
            if sparse_X is not None:
                parts_tr.append(sparse_X[tr]); parts_te.append(sparse_X[te])
            if len(parts_tr) == 1:
                return parts_tr[0], parts_te[0]
            return (sparse.hstack([sparse.csr_matrix(parts_tr[0]), parts_tr[1]]).tocsr(),
                    sparse.hstack([sparse.csr_matrix(parts_te[0]), parts_te[1]]).tocsr())
        def fit_predict(tr, te, y, dense, sparse_X, C):
            if len(np.unique(y[tr])) < 2:
                return np.full(len(te), y[tr][0], dtype=int)
            Xtr, Xte = design(tr, te, dense, sparse_X)
            return LogisticRegression(C=C, max_iter=3000).fit(Xtr, y[tr]).predict(Xte)
        def choose_C(tr, y, dense, sparse_X):
            """C with the best inner-CV accuracy on the outer training rows (inner folds grouped by task);
            ties go to the smaller C. Held-out tasks never enter this choice."""
            inner = min(PROBE_INNER_FOLDS, len(set(groups[tr])))
            if inner < 2:
                return PROBE_C
            best, best_acc = None, -np.inf
            for C in sorted(PROBE_SURFACE_C_GRID):
                hits = 0
                for itr, ite in GroupKFold(n_splits=inner).split(tr, y[tr], groups[tr]):
                    hits += int((fit_predict(tr[itr], tr[ite], y, dense, sparse_X, C) == y[tr[ite]]).sum())
                if hits/len(tr) > best_acc + 1e-12:
                    best, best_acc = C, hits/len(tr)
            return best
        def oof_predict(y, keep, dense=None, sparse_X=None, C=PROBE_C, tune=False, matched=False):
            """Out-of-fold predictions with task-grouped folds; returns (predictions, labels, C per fold).
            matched: train and test only on input-token types seen with both labels in the outer training fold.
            tune: choose C per outer fold with choose_C (nested)."""
            idx = np.where(keep)[0]; pred = np.full(len(idx), -1, dtype=int); chosen = []
            actual_folds = min(folds, len(set(groups[idx])))
            if actual_folds < 2:
                return np.array([], dtype=int), np.array([], dtype=int), chosen
            for tr_i, te_i in GroupKFold(n_splits=actual_folds).split(idx, y[idx], groups[idx]):
                tr, te = idx[tr_i], idx[te_i]
                if matched:
                    shared = np.intersect1d(cur[tr][y[tr] == 0], cur[tr][y[tr] == 1])
                    tr_ok, te_ok = np.isin(cur[tr], shared), np.isin(cur[te], shared)
                    tr, te, te_i = tr[tr_ok], te[te_ok], te_i[te_ok]
                    if not len(tr) or not len(te):
                        continue
                c = choose_C(tr, y, dense, sparse_X) if tune and len(np.unique(y[tr])) > 1 else C
                chosen.append(c)
                pred[te_i] = fit_predict(tr, te, y, dense, sparse_X, c)
            valid = pred >= 0
            return pred[valid], y[idx][valid], chosen
        def scores(p, y):
            if not len(y) or len(np.unique(y)) < 2:
                return np.nan, np.nan
            acc = float((p == y).mean())
            bal = float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))
            return acc, bal
        rows = []
        rng = np.random.default_rng(SEED)
        # Label-level work first (controls, surface baselines); then one layer's activations at a time.
        prepared = {}
        for name, (y, keep) in labels.items():
            yk = y[keep]
            if len(np.unique(yk)) < 2 or min(np.bincount(yk)) < 10:
                rows.append(dict(label=name, status='too_few_positives')); continue
            prior = float(yk.mean())
            # Control task: each input-token type gets one random label, drawn with the real label's base rate.
            types = np.unique(cur); controls = []
            for _ in range(PROBE_CONTROL_REPEATS):
                ctrl_map = dict(zip(types, (rng.random(len(types)) < prior).astype(int)))
                controls.append(np.array([ctrl_map[t] for t in cur]))
            sp, sy, s_Cs = oof_predict(y, keep, sparse_X=surface, tune=True)
            msp, msy, ms_Cs = oof_predict(y, keep, sparse_X=surface, tune=True, matched=True)
            prepared[name] = dict(y=y, keep=keep, prior=prior, controls=controls, surface=scores(sp, sy),
                                  surface_Cs=s_Cs, matched_surface=scores(msp, msy), matched_surface_Cs=ms_Cs,
                                  rule=float((prefix_code[keep] == y[keep]).mean()) if name == 'next_token_in_code'
                                  else np.nan)
            log_event(f'PROBES surface baseline label={name} acc={prepared[name]["surface"][0]:.3f} C={s_Cs}')
        for layer in layers:
            R = np.concatenate([p['z'][f'layer_{layer:02d}'] for p in parts]).astype(np.float32)
            for name, L in prepared.items():
                y, keep = L['y'], L['keep']
                r_acc, r_bal = scores(*oof_predict(y, keep, dense=R)[:2])
                ctrl = np.array([scores(*oof_predict(yc, keep, dense=R)[:2]) for yc in L['controls']]).reshape(-1, 2)
                ctrl = ctrl[np.isfinite(ctrl).all(axis=1)]
                c_acc, c_bal = ctrl.mean(axis=0) if len(ctrl) else (np.nan, np.nan)
                mp, my, _ = oof_predict(y, keep, dense=R, matched=True)
                mr_acc, mr_bal = scores(mp, my)
                b_acc, b_bal = scores(*oof_predict(y, keep, dense=R, sparse_X=surface)[:2])
                s_acc, s_bal = L['surface']; ms_acc, ms_bal = L['matched_surface']
                rows.append(dict(
                    label=name, layer=layer, n=int(keep.sum()), tasks=len(set(groups[keep])),
                    folds=min(folds, len(set(groups[keep]))), positive_rate=L['prior'],
                    majority_acc=max(L['prior'], 1-L['prior']), probe_C=PROBE_C,
                    probe_acc=r_acc, probe_bal_acc=r_bal, control_acc=c_acc, control_bal_acc=c_bal,
                    selectivity=r_acc-c_acc, selectivity_bal=r_bal-c_bal,
                    control_repeats_valid=len(ctrl), control_acc_sd=float(ctrl[:, 0].std()) if len(ctrl) else np.nan,
                    surface_features='local', surface_acc=s_acc, surface_bal_acc=s_bal,
                    surface_C_per_fold=json.dumps(L['surface_Cs']),
                    gain_over_surface=r_acc-s_acc, gain_over_surface_bal=r_bal-s_bal,
                    probe_plus_surface_acc=b_acc, probe_plus_surface_bal_acc=b_bal,
                    increment_over_surface=b_acc-s_acc,
                    matched_n=len(my), matched_task_probe_acc=mr_acc, matched_task_probe_bal_acc=mr_bal,
                    matched_surface_acc=ms_acc, matched_surface_bal_acc=ms_bal,
                    matched_surface_C_per_fold=json.dumps(L['matched_surface_Cs']),
                    matched_gain_over_surface=mr_acc-ms_acc,
                    prefix_fence_rule_acc=L['rule'], label_is_prefix_defined=(name == 'next_token_in_code'),
                    status='ok'))
            del R
            log_event(f'PROBES layer={layer} done')
        out = pd.DataFrame(rows)
        if len(out):
            order = {n: i for i, n in enumerate(labels)}
            out = (out.assign(_o=out.label.map(order)).sort_values(['_o', 'layer'], kind='mergesort', na_position='first')
                   .drop(columns='_o'))
        out.to_csv(folder/'probe_results.csv', index=False)
        if 'probe_acc' in out:
            print('\nPROBE DECONFOUNDING')
            print(out[['label', 'layer', 'probe_acc', 'control_acc', 'selectivity', 'surface_acc',
                       'gain_over_surface', 'matched_gain_over_surface']].round(3).to_string(index=False))
        return {'probe_status': 'ok', 'probe_tasks': n_groups, 'probe_layers': layers, 'probe_folder': str(folder)}

    # ===================== v7: SPARSE AUTOENCODERS, PW-MCC, DAME =====================
    def train_topk_sae(X, seed):
        """TopK SAE (Gao et al. 2024): f = TopK(ReLU(W_enc (x - b_dec) + b_enc)), x_hat = W_dec f + b_dec,
        unit-norm decoder rows. Deterministic for a fixed seed, device, thread count and library version."""
        dev = torch.device('cuda' if SAE_DEVICE == 'cuda' and torch.cuda.is_available() else 'cpu')
        if dev.type == 'cpu':
            torch.set_num_threads(SAE_THREADS)
        g = torch.Generator(device='cpu').manual_seed(seed)
        n, d = X.shape; m = SAE_EXPANSION * d; k = min(SAE_K, m)
        W_dec = torch.randn(m, d, generator=g); W_dec /= W_dec.norm(dim=1, keepdim=True)
        W_enc = W_dec.t().clone(); b_enc = torch.zeros(m); b_dec = X.mean(0).clone()
        W_enc, b_enc, W_dec, b_dec = [p.to(dev).requires_grad_() for p in (W_enc, b_enc, W_dec, b_dec)]
        opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=SAE_LR)
        Xd = X.to(dev)
        def encode(x):
            vals, inds = torch.topk((x - b_dec) @ W_enc + b_enc, k, dim=-1)
            return torch.relu(vals), inds
        def decode(vals, inds):  # sparse decode: only the k selected decoder rows per token
            return (vals.unsqueeze(-1) * W_dec[inds]).sum(1) + b_dec
        for step in range(SAE_STEPS):
            idx = torch.randint(0, n, (min(SAE_BATCH, n),), generator=g).to(dev)
            x = Xd[idx]; xh = decode(*encode(x))
            loss = ((xh - x)**2).sum(-1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            with torch.no_grad():
                W_dec /= W_dec.norm(dim=1, keepdim=True)
        from scipy import sparse
        sse = sst = 0.0; vals_all, inds_all = [], []
        with torch.no_grad():
            mu = Xd.mean(0)
            for i in range(0, n, 2048):
                x = Xd[i:i+2048]; vals, inds = encode(x); xh = decode(vals, inds)
                sse += float(((x - xh)**2).sum()); sst += float(((x - mu)**2).sum())
                vals_all.append(vals.cpu().numpy()); inds_all.append(inds.cpu().numpy())
        vals_all, inds_all = np.concatenate(vals_all), np.concatenate(inds_all)
        # Sparse code (tokens x features), k non-zeros per token at most.
        F = sparse.csr_matrix((vals_all.ravel(), inds_all.ravel(), np.arange(0, n*k+1, k)), shape=(n, m))
        F.eliminate_zeros()
        active = F.getnnz(axis=0)
        return dict(W_enc=W_enc.detach().cpu(), b_enc=b_enc.detach().cpu(), W_dec=W_dec.detach().cpu(),
                    b_dec=b_dec.detach().cpu(), F=F, fvu=sse/sst, l0=float(F.getnnz(axis=1).mean()),
                    dead_fraction=float((active == 0).mean()), k=k, m=m)

    def pw_mcc(W_a, W_b):
        """Pairwise dictionary mean correlation coefficient (Song et al.): |cosine| between unit-norm decoder
        rows of two dictionaries, one-to-one Hungarian matching, mean over the min(m_a, m_b) matched pairs."""
        from scipy.optimize import linear_sum_assignment
        A = np.asarray(W_a, np.float32); B = np.asarray(W_b, np.float32)
        A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-12; B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-12
        Cm = np.abs(A @ B.T)
        r, c = linear_sum_assignment(Cm, maximize=True)
        return float(Cm[r, c].mean())

    def sae_analysis(attempt_rows):
        """Train TopK SAEs (one per seed) on the residual stream at SAE_LAYER, report reconstruction, PW-MCC
        across seeds, and DAME dominance quartiles (plus LLM-judged monosemanticity if DAME_JUDGE_MODEL is set).
        Decoders are saved so 'compare' mode can compute PW-MCC across GPU platforms."""
        folder = OUT/'sae'; folder.mkdir(exist_ok=True)
        n_layers = len(decoder_layers())
        layer = min(n_layers-1, max(0, int(round(SAE_LAYER_FRACTION*(n_layers-1)))))
        Xs, where, seqs = [], [], {}
        for row in attempt_rows.to_dict('records'):
            pf = row.get('mi_probe_acts_file')
            if not isinstance(pf, str) or not Path(pf).is_file():
                continue
            z = np.load(pf)
            if f'layer_{layer:02d}' not in z.files:
                continue
            Xs.append(z[f'layer_{layer:02d}'].astype(np.float32))
            tid = str(row['task_id']); seqs[tid] = list(map(int, row['prompt_token_ids'])) + list(map(int, row['generated_token_ids']))
            where += [(tid, int(p)) for p in z['predictor_position']]
        if not Xs:
            return {'sae_status': 'no_activations'}
        X = np.concatenate(Xs)
        if len(X) < SAE_MIN_TOKENS:
            return {'sae_status': 'insufficient_tokens', 'sae_tokens': len(X),
                    'sae_min_tokens': SAE_MIN_TOKENS}
        scale = float(np.linalg.norm(X, axis=1).mean() / np.sqrt(X.shape[1]))  # E||x|| = sqrt(d) after scaling
        Xt = torch.from_numpy(X / scale)
        saes, rows = {}, []
        for seed in SAE_SEEDS:
            s = train_topk_sae(Xt, seed); saes[seed] = s
            np.savez_compressed(folder/f'sae_layer{layer:02d}_seed{seed}.npz', W_dec=s['W_dec'].numpy(),
                                W_enc=s['W_enc'].numpy(), b_enc=s['b_enc'].numpy(), b_dec=s['b_dec'].numpy(),
                                input_scale=scale, layer=layer, seed=seed, k=s['k'], m=s['m'])
            rows.append(dict(layer=layer, seed=seed, tokens=len(X), d_model=X.shape[1], m=s['m'], k=s['k'],
                             steps=SAE_STEPS, fvu=s['fvu'], l0=s['l0'], dead_fraction=s['dead_fraction']))
            log_event(f'SAE seed={seed} layer={layer} FVU={s["fvu"]:.4f} L0={s["l0"]:.1f} dead={s["dead_fraction"]:.3f}')
        pd.DataFrame(rows).to_csv(folder/'sae_summary.csv', index=False)
        mcc_rows = [dict(layer=layer, seed_a=a, seed_b=b, pw_mcc=pw_mcc(saes[a]['W_dec'], saes[b]['W_dec']))
                    for i, a in enumerate(SAE_SEEDS) for b in SAE_SEEDS[i+1:]]
        pd.DataFrame(mcc_rows).to_csv(folder/'pwmcc_within_platform.csv', index=False)
        dame = dame_evaluation(saes[SAE_SEEDS[0]]['F'], where, seqs, folder, layer)
        return {'sae_status': 'ok', 'sae_layer': layer, 'sae_tokens': len(X),
                'pwmcc_within_platform': mcc_rows, **dame}

    def dame_evaluation(F, where, seqs, folder, layer):
        """DAME (Zhang and Wang): dominance rho_i(x) = |f_i(x)| / sum_j |f_j(x)|, averaged over all tokens;
        features with >= DAME_MIN_FIRINGS firings split into dominance quartiles (Q1 most dominant); a fixed
        number sampled per quartile. Monosemanticity = perfect-ranking accuracy of an LLM judge that orders one
        example from each activation tertile (A > B > C) using only an explanation written from the top examples."""
        from scipy import sparse
        def sparse_row_scale(M, s):
            return (sparse.diags(s) @ M).tocsr()
        F = F.tocsr(); n_tok = F.shape[0]
        row_sum = np.asarray(abs(F).sum(axis=1)).ravel() + 1e-12
        rho = sparse_row_scale(abs(F), 1.0/row_sum)              # rho_i(x) = |f_i(x)| / sum_j |f_j(x)|
        dominance = np.asarray(rho.sum(axis=0)).ravel() / n_tok  # mean over all token positions
        firings = F.getnnz(axis=0)
        Fc = F.tocsc()
        eligible = np.where(firings >= DAME_MIN_FIRINGS)[0]
        feat = pd.DataFrame({'feature': np.arange(F.shape[1]), 'mean_dominance': dominance, 'firings': firings})
        if len(eligible) < 4:
            feat.to_csv(folder/'dame_features.csv', index=False)
            return {'dame_status': 'too_few_active_features'}
        order = eligible[np.argsort(-dominance[eligible], kind='mergesort')]
        rng = np.random.default_rng(SEED)
        sampled = []
        for q, chunk in enumerate(np.array_split(order, 4), 1):
            pick = rng.choice(chunk, min(DAME_FEATURES_PER_QUARTILE, len(chunk)), replace=False)
            sampled += [(int(f), q) for f in pick]
        feat['quartile'] = np.nan
        for f, q in sampled:
            feat.loc[feat.feature == f, 'quartile'] = q
        feat.to_csv(folder/'dame_features.csv', index=False)
        def context(i):
            tid, p = where[i]; s = seqs[tid]
            left = tokenizer.decode(s[max(0, p-DAME_CONTEXT_TOKENS):p], skip_special_tokens=True)
            mid = tokenizer.decode([s[p]], skip_special_tokens=True)
            right = tokenizer.decode(s[p+1:p+1+3], skip_special_tokens=True)
            return (left + '«' + mid + '»' + right).replace('\n', '⏎ ')
        packets = []
        for f, q in sampled:
            col = Fc.getcol(f); idx = col.indices; act = col.data
            idx = idx[np.argsort(-act, kind='mergesort')]
            explain, rest = idx[:DAME_EXPLAIN_EXAMPLES], idx[DAME_EXPLAIN_EXAMPLES:]
            if len(rest) < 3:
                continue
            bins = np.array_split(rest, 3)  # A: highest activations, B, C: lowest
            questions = []
            for qi in range(DAME_QUESTIONS):
                items = [('A', int(rng.choice(bins[0]))), ('B', int(rng.choice(bins[1]))), ('C', int(rng.choice(bins[2])))]
                perm = rng.permutation(3)
                shown = [items[j] for j in perm]
                questions.append(dict(snippets=[context(i) for _, i in shown],
                                      true_order=[1+int(np.where(perm == j)[0][0]) for j in range(3)]))
            packets.append(dict(feature=f, quartile=q, mean_dominance=float(dominance[f]), firings=int(firings[f]),
                                explain_examples=[context(i) for i in explain], questions=questions))
        with (folder/'dame_packets.jsonl').open('w', encoding='utf-8') as fh:
            for pk in packets:
                fh.write(json.dumps(pk, ensure_ascii=False) + '\n')
        result = {'dame_protocol': 'adapted_token_level_dominance_not_paper_exact', 'dame_status': 'packets_written', 'dame_features_sampled': len(packets), 'dame_layer': layer}
        if DAME_JUDGE_MODEL and packets:
            result.update(dame_judge(packets, folder))
        return result

    def dame_judge(packets, folder):
        """Explainer and judge = the same local instruct LLM (DAME_JUDGE_MODEL). The main model is moved to
        the CPU first so both fit on smaller GPUs; it is not used on the GPU afterwards."""
        global model
        model.to('cpu')
        if device == 'cuda':
            torch.cuda.empty_cache()
        jt = AutoTokenizer.from_pretrained(DAME_JUDGE_MODEL)
        try:
            jm = AutoModelForCausalLM.from_pretrained(DAME_JUDGE_MODEL, dtype=dtype)
        except TypeError:  # older transformers
            jm = AutoModelForCausalLM.from_pretrained(DAME_JUDGE_MODEL, torch_dtype=dtype)
        jm = jm.to(device).eval()
        def ask(text, max_new):
            msgs = [{'role': 'user', 'content': text}]
            batch = jt.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt', return_dict=True).to(device)
            with torch.inference_mode():
                out = jm.generate(**batch, max_new_tokens=max_new, do_sample=False, pad_token_id=jt.eos_token_id)
            return jt.decode(out[0, batch['input_ids'].shape[-1]:], skip_special_tokens=True).strip()
        rows = []
        for pk in packets:
            examples = '\n'.join(f'{i+1}. {e}' for i, e in enumerate(pk['explain_examples']))
            explanation = ask('Below are text snippets where one feature of a language model activates; the token in '
                              '«» is where it fires. Write ONE sentence of at most 15 words saying what the feature '
                              'detects.\n\n' + examples, 40).split('\n')[0]
            perfect, pairwise = [], []
            for q in pk['questions']:
                snippets = '\n'.join(f'Snippet {i+1}: {s}' for i, s in enumerate(q['snippets']))
                answer = ask(f'A language-model feature is described as: "{explanation}"\nRank the three snippets from '
                             'highest to lowest expected activation of this feature. Answer only with the three '
                             f'snippet numbers separated by ">", for example 2>1>3.\n\n{snippets}', 12)
                got = [int(ch) for ch in re.findall(r'[123]', answer)][:3]
                true = q['true_order']  # true_order[j] = shown position of the j-th highest bin
                perfect.append(float(got == true))
                pairwise.append(float(np.mean([(got.index(true[a]) < got.index(true[b])) if len(set(got)) == 3 else 0
                                               for a in range(3) for b in range(a+1, 3)])))
            rows.append(dict(feature=pk['feature'], quartile=pk['quartile'], mean_dominance=pk['mean_dominance'],
                             firings=pk['firings'], explanation=explanation,
                             dame_perfect_ranking_pct=100*float(np.mean(perfect)),
                             pairwise_accuracy_pct=100*float(np.mean(pairwise))))
        scores = pd.DataFrame(rows); scores.to_csv(folder/'dame_scores.csv', index=False)
        del jm
        if device == 'cuda':
            torch.cuda.empty_cache()
        by_q = scores.groupby('quartile').dame_perfect_ranking_pct.mean().to_dict()
        print('\nDAME perfect-ranking accuracy by dominance quartile:', {int(k): round(v, 1) for k, v in by_q.items()})
        return {'dame_status': 'adapted_token_level_judged', 'dame_judge_model': DAME_JUDGE_MODEL,
                'dame_by_quartile': {int(k): float(v) for k, v in by_q.items()},
                'dame_overall': float(scores.dame_perfect_ranking_pct.mean())}

    def run_v7_analyses(attempt_rows):
        """Circuit faithfulness first, then probe deconfounding, then SAEs. Each step fails independently."""
        status = {}
        if model is None or not ENABLE_MI:
            return {'v7_status': 'skipped_no_model_or_mi_disabled'}
        steps = [('circuit', MI_CIRCUIT, circuit_faithfulness), ('probes', MI_PROBES, probe_deconfounding),
                 ('sae', MI_SAE, sae_analysis)]
        for name, enabled, fn in steps:
            if not enabled:
                status[f'{name}_status'] = 'disabled'; continue
            stage=OUT/f'resume_v7_{name}.json'
            if RESUME and stage.is_file():
                status.update(json.loads(stage.read_text())); continue
            try:
                result=fn(attempt_rows) or {}
                status.update(result)
                if RESUME: atomic_json(result,stage)
            except Exception as exc:
                status[f'{name}_status'] = f'{type(exc).__name__}: {exc}'
                log_event(f'v7 {name} analysis failed: {exc}', 'MI_ERROR')
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        (OUT/'v7_analysis_status.json').write_text(json.dumps(status, indent=2, default=str), encoding='utf-8')
        return status

    # ==================== COMPONENT ENERGY (independent of original generation meter) ====================
    def component_energy_profile(row, task_index):
        """Measure *isolated module calls* using real inputs captured from a fixed-token forward.
        No-cache prefill/replay microbenchmarks are NOT per-token cached-decode energy.
        Nested rows (whole block vs attention/MLP/projections) must NEVER be summed together.
        NVML measures whole-device energy; no per-head energy is claimed for fused attention.
        """
        if not CE_ENABLED or device != 'cuda':
            return {'component_energy_status': 'disabled_or_non_cuda'}
        if CE_TASK_LIMIT > 0 and task_index >= CE_TASK_LIMIT:
            return {'component_energy_status': 'outside_task_limit'}
        ce_t0 = time.perf_counter()
        def over_budget():
            return CE_TASK_BUDGET_SECONDS > 0 and time.perf_counter() - ce_t0 > CE_TASK_BUDGET_SECONDS
        p, g = row.get('prompt_token_ids'), row.get('generated_token_ids')
        if not isinstance(p, (list, tuple, np.ndarray)) or not isinstance(g, (list, tuple, np.ndarray)):
            return {'component_energy_status': 'missing_token_ids'}
        p, g = list(map(int, p)), list(map(int, g))
        if not p or not g:
            return {'component_energy_status': 'empty_token_ids'}
        layers = decoder_layers()
        indices = list(range(len(layers))) if CE_LAYERS == 'all' else (
            sorted({0, len(layers)//2, len(layers)-1}) if CE_LAYERS == 'sample' else
            sorted({int(x.strip()) for x in CE_LAYERS.split(',')}))
        if not indices or min(indices) < 0 or max(indices) >= len(layers):
            raise ValueError('COMPONENT_ENERGY_LAYERS must be all, sample, or valid zero-based layer indices')
        ident = dict(energy_schema='component_energy_v1', run_id=RUN_ID, model=MODEL_ID,
                     gpu_name=torch.cuda.get_device_name(0), task_id=str(row['task_id']), repetition=row['repetition'],
                     attempt=row['attempt'], code_sha256=row['code_sha256'],
                     dtype=str(dtype), attn_implementation=str(getattr(model.config, '_attn_implementation', None)),
                     torch_version=torch.__version__, cuda_version=torch.version.cuda,
                     transformers_version=transformers.__version__,
                     model_revision=getattr(model.config,'_commit_hash',None))
        folder = OUT / 'component_energy' / CE_PROFILE_ID
        folder.mkdir(parents=True, exist_ok=True)
        key = f"{row['repetition']}_{row['attempt']}_{hashlib.sha256(str(row['task_id']).encode()).hexdigest()[:16]}"
        raw, summary, intervention = [], [], []
        # Device counter in millijoules; never silently replace with TDP or time-proportional energy.
        h = gpu_handle()
        def counter():
            function = getattr(pynvml, 'nvmlDeviceGetTotalEnergyConsumption', None)
            value = nv_safe(function, h) if function is not None else None
            return float(value)/1000.0 if value is not None else None
        def clock():
            x = nv_safe(pynvml.nvmlDeviceGetClockInfo, h, pynvml.NVML_CLOCK_GRAPHICS)
            return float(x) if x is not None else np.nan
        def temperature():
            x = nv_safe(pynvml.nvmlDeviceGetTemperature,h,pynvml.NVML_TEMPERATURE_GPU)
            return float(x) if x is not None else np.nan
        def idle_sample():
            sync()
            e0=counter(); t0=time.perf_counter()
            time.sleep(CE_MIN_SECONDS)
            e1=counter(); elapsed=time.perf_counter()-t0
            return (e1-e0)/elapsed if e0 is not None and e1 is not None and e1>=e0 else np.nan
        def measure(fn, repeat, meta, idle_w):
            # Warm each exact component; use synchronized batches sized for ~30 ms.
            with torch.inference_mode():
                for _ in range(3):
                    fn()
                sync()
                t0=time.perf_counter()
                for _ in range(3):
                    fn()
                sync()
                one=max((time.perf_counter()-t0)/3, 1e-6)
                chunk=max(1, min(128, int(.03/one)))
                c0=clock(); temp0=temperature()
                e0=counter(); last=e0; changes=0; count=0; reset=False; t0=time.perf_counter()
                if e0 is None:
                    return {**meta, 'repeat':repeat, 'status':'nvml_counter_unavailable'}
                while True:
                    for _ in range(chunk):
                        fn()
                    sync()
                    count += chunk
                    now=counter()
                    if now is None or (last is not None and now < last):
                        reset=True; break
                    changes += int(now > last)
                    last=now
                    elapsed=time.perf_counter()-t0
                    if elapsed >= CE_MIN_SECONDS and changes >= 3:
                        break
                    if elapsed >= CE_MAX_SECONDS:
                        break
                elapsed=time.perf_counter()-t0
                e1=last
                valid=not reset and changes>=3 and e1 is not None and e1>e0 and elapsed>=CE_MIN_SECONDS
                energy=e1-e0 if e1 is not None and not reset else np.nan
                net=energy-idle_w*elapsed if valid and np.isfinite(idle_w) else np.nan
                # Negative net values are retained as a diagnostic, not clipped into a fake saving.
                return {**meta, 'repeat':repeat, 'status':'ok' if valid else 'counter_unresolved_or_reset',
                        'calls':count, 'duration_s':elapsed, 'counter_updates_observed':changes,
                        'raw_counter_delta_j':energy, 'energy_j':energy if valid else np.nan,
                        'energy_per_call_j':energy/count if valid else np.nan,
                        'energy_per_input_token_j':energy/count/meta['sequence_tokens'] if valid else np.nan,
                        'idle_reference_w':idle_w, 'energy_above_idle_per_call_j':net/count if valid else np.nan,
                        'wall_ms_per_call':1000*elapsed/count, 'clock_start_mhz':c0,'clock_end_mhz':clock(),
                        'temperature_start_c':temp0,'temperature_end_c':temperature(),
                        'meter_scope':'whole_device_counter_repeated_isolated_workload'}
        def summarize(records, meta):
            r=[x for x in records if x['status']=='ok']
            vals=np.array([x['energy_per_call_j'] for x in r], dtype=float)
            return {**meta,'status':'ok' if len(r)==CE_REPEATS else ('partial' if r else 'unresolved'),
                    'valid_repeats':len(r),'requested_repeats':CE_REPEATS,
                    'median_energy_per_call_j':float(np.median(vals)) if len(vals) else np.nan,
                    'min_energy_per_call_j':float(np.min(vals)) if len(vals) else np.nan,
                    'max_energy_per_call_j':float(np.max(vals)) if len(vals) else np.nan,
                    'energy_cv':float(np.std(vals,ddof=1)/np.mean(vals)) if len(vals)>1 and np.mean(vals)>0 else np.nan,
                    'median_energy_per_input_token_j':float(np.median(vals))/meta['sequence_tokens'] if len(vals) else np.nan,
                    'median_wall_ms_per_call':float(np.median([x['wall_ms_per_call'] for x in r])) if r else np.nan}
        def checkpoint():
            for name, data in [('raw',raw), ('summary',summary), ('layer_bypass',intervention)]:
                if data:
                    pd.DataFrame(data).to_csv(folder/f'{key}_{name}.csv',index=False)
        try:
            if counter() is None:
                return {'component_energy_status':'nvml_total_energy_counter_unavailable',
                        'component_energy_profile_dir':str(folder)}
            for phase in CE_PHASES:
                # Do not truncate or change the saved context: explicitly skip oversized sequences.
                seq=p if phase=='prefill' else p+g
                meta0={**ident,'phase':phase,'sequence_tokens':len(seq),
                       'sequence_sha256':hashlib.sha256(np.asarray(seq,dtype='<i8').tobytes()).hexdigest(),
                       'use_cache':False,'scope':'fixed_input_no_cache_microbenchmark'}
                if len(seq)>CE_MAX_TOKENS:
                    summary.append({**meta0,'status':'sequence_over_limit'}); checkpoint(); continue
                ids=torch.tensor([seq], dtype=torch.long, device=device)
                mask=torch.ones_like(ids)
                def full():
                    return model(input_ids=ids, attention_mask=mask, use_cache=False)
                # One forward gathers actual positional / keyword arguments. No GPU tensor cloning,
                # transfers or hooks in the repeated measurements. Cache is disabled.
                targets=[]
                def add(li, label, module, group):
                    if isinstance(module,torch.nn.Module) and all(module is not x[2] for x in targets):
                        targets.append((li,label,module,group))
                for li in indices:
                    layer=layers[li]; add(li,'decoder_layer',layer,'inclusive_layer')
                    try:
                        attn=attn_of(layer); add(li,'attention',attn,'layer_submodule')
                        if CE_PROJECTIONS:
                            for name in ('q_proj','k_proj','v_proj','o_proj','qkv_proj','c_attn','c_proj'):
                                add(li,'attention.'+name,getattr(attn,name,None),'nested_projection')
                    except AttributeError:
                        pass
                    try:
                        mlp=mlp_of(layer); add(li,'mlp',mlp,'layer_submodule')
                        if CE_PROJECTIONS:
                            for name in ('gate_proj','up_proj','down_proj','fc1','fc2','c_fc','c_proj'):
                                add(li,'mlp.'+name,getattr(mlp,name,None),'nested_projection')
                    except AttributeError:
                        pass
                    for name in ('input_layernorm','post_attention_layernorm','pre_feedforward_layernorm',
                                 'post_feedforward_layernorm','ln_1','ln_2','attention_norm','ffn_norm'):
                        add(li,name,getattr(layer,name,None),'layer_submodule')
                add(-1,'token_embedding',model.get_input_embeddings(),'model_level')
                add(-1,'final_norm',final_norm(),'model_level')
                add(-1,'lm_head',model.get_output_embeddings(),'model_level')
                captured={}; formats={}; handles=[]
                def pre(k):
                    def hook(mod,args,kwargs):
                        # Store exact arguments; no in-place modification is performed.
                        captured[k]=(args,dict(kwargs))
                    return hook
                def post(k):
                    def hook(mod,args,out):
                        if isinstance(out,torch.Tensor):
                            formats[k]='tensor'
                        elif isinstance(out,tuple) and out and isinstance(out[0],torch.Tensor) and all(v is None for v in out[1:]):
                            formats[k]=('tuple',len(out))
                        else:
                            formats[k]='unsupported'
                    return hook
                with torch.inference_mode():
                    try:
                        for li,label,mod,group in targets:
                            k=(li,label)
                            handles.append(mod.register_forward_pre_hook(pre(k),with_kwargs=True))
                            if label=='decoder_layer':
                                handles.append(mod.register_forward_hook(post(k)))
                        output=full()
                        base_lp=target_logprobs(output.logits,len(p)-1,g) if phase=='replay' else None
                        del output; sync()
                    finally:
                        for handle in handles: handle.remove()
                idle_w=idle_sample()
                # Reverse order on alternating tasks to reduce fixed temperature/order bias.
                if task_index%2: targets.reverse()
                log_event(f'COMPONENT ENERGY task={row["task_id"]} phase={phase} tokens={len(seq)} '
                          f'components={len(targets)} repeats={CE_REPEATS}')
                for ci,(li,label,mod,group) in enumerate(targets,1):
                    meta={**meta0,'layer':li,'component':label,'accounting_group':group}
                    if over_budget():
                        summary.append({**meta,'status':'time_budget_exceeded'}); continue
                    if ci % CE_PROGRESS_EVERY == 0 or ci == len(targets):
                        log_event(f'  component {ci}/{len(targets)} phase={phase} '
                                  f'elapsed={time.perf_counter()-ce_t0:.0f}s')
                    args_kwargs=captured.get((li,label))
                    if args_kwargs is None:
                        summary.append({**meta,'status':'not_called'}); continue
                    args,kwargs=args_kwargs
                    if any(kwargs.get(k) is not None for k in ('past_key_value','past_key_values','layer_past')):
                        summary.append({**meta,'status':'mutable_cache_argument_not_supported'}); continue
                    runs=[]
                    try:
                        for r in range(CE_REPEATS):
                            runs.append(measure(lambda: mod(*args,**kwargs),r+1,meta,idle_w))
                    except Exception as exc:
                        runs.append({**meta,'status':'error:'+str(exc),'repeat':len(runs)+1})
                        if torch.cuda.is_available(): torch.cuda.empty_cache()
                    raw.extend(runs); summary.append(summarize(runs,meta)); checkpoint()
                # True compute bypass: replace forward, not an output hook that still computes the layer.
                # Matched full replay baseline and bypass are measured in alternating order.
                # This assesses fixed-token predictions, not free-generation Pass@1.
                if CE_BYPASS and phase=='replay':
                    for li in indices:
                        layer=layers[li]; fmt=formats.get((li,'decoder_layer'))
                        pairmeta={**meta0,'layer':li,'component':'decoder_layer',
                                  'accounting_group':'paired_full_forward_intervention'}
                        if fmt=='unsupported' or fmt is None:
                            intervention.append({**pairmeta,'status':'unsupported_layer_output_format'}); continue
                        if over_budget():
                            intervention.append({**pairmeta,'status':'time_budget_exceeded'}); continue
                        log_event(f'  layer bypass layer={li} elapsed={time.perf_counter()-ce_t0:.0f}s')
                        original=layer.forward; had_local='forward' in layer.__dict__
                        def bypass(*args,**kwargs):
                            x=args[0] if args else kwargs.get('hidden_states')
                            if not isinstance(x,torch.Tensor): raise TypeError('No hidden-state tensor for bypass')
                            return x if fmt=='tensor' else (x,)+(None,)*(fmt[1]-1)
                        @contextlib.contextmanager
                        def bypassed():
                            layer.forward=bypass
                            try: yield
                            finally:
                                if had_local: layer.forward=original
                                else: del layer.forward
                        deltas=[]
                        try:
                            with torch.inference_mode(), bypassed():
                                alt=full(); lp=target_logprobs(alt.logits,len(p)-1,g); del alt
                            if not np.isfinite(lp).all() or not np.isfinite(base_lp).all():
                                raise ValueError('Nonfinite target log-probabilities')
                            delta=float(np.mean(lp-base_lp)); importance=float(np.mean(np.abs(lp-base_lp)))
                            for r in range(CE_REPEATS):
                                pair={}
                                for cond in (('baseline','bypass') if r%2==0 else ('bypass','baseline')):
                                    m={**pairmeta,'condition':cond}
                                    if cond=='bypass':
                                        with bypassed(): value=measure(full,r+1,m,idle_w)
                                    else: value=measure(full,r+1,m,idle_w)
                                    raw.append(value); pair[cond]=value
                                if all(x['status']=='ok' for x in pair.values()):
                                    b=pair['baseline']['energy_per_call_j']; a=pair['bypass']['energy_per_call_j']
                                    deltas.append((b,a,b-a))
                            br=np.asarray(deltas,dtype=float)
                            saved=float(np.median(br[:,2])) if len(br) else np.nan
                            iso=next((v.get('median_energy_per_call_j',np.nan) for v in summary
                                      if v.get('phase')==phase and v.get('layer')==li
                                      and v.get('component')=='decoder_layer' and v.get('status')=='ok'),np.nan)
                            intervention.append({**pairmeta,'status':'ok' if len(br)==CE_REPEATS else 'partial_or_unresolved',
                                'isolated_layer_median_energy_j':iso,
                                'mechanistic_energy_efficiency_nats_per_j':importance/iso if np.isfinite(iso) and iso>0 else np.nan,
                                'valid_pairs':len(br),'mean_delta_target_logprob_nats':delta,
                                'mean_abs_delta_target_logprob_nats':importance,
                                'baseline_median_j':float(np.median(br[:,0])) if len(br) else np.nan,
                                'bypass_median_j':float(np.median(br[:,1])) if len(br) else np.nan,
                                'median_energy_saved_j':saved,
                                'mean_abs_logprob_effect_per_j_saved':importance/saved if np.isfinite(saved) and saved>0 else np.nan,
                                'scope':'actual_layer_compute_bypass_fixed_token_replay_no_cache_not_pass_at_1'})
                        except Exception as exc:
                            intervention.append({**pairmeta,'status':'error:'+str(exc)})
                        checkpoint()
                captured.clear(); del ids,mask
                sync()
            checkpoint()
        finally:
            pynvml.nvmlShutdown()
        n_ok=sum(r.get('status')=='ok' for r in summary)
        return {'component_energy_status':'ok' if n_ok and n_ok==len(summary) else ('partial' if n_ok else 'unresolved'),
                'component_energy_profile_dir':str(folder),'component_energy_valid_components':n_ok,
                'component_energy_total_rows':len(summary),
                'component_energy_summary_file':str(folder/f'{key}_summary.csv'),
                'component_energy_raw_file':str(folder/f'{key}_raw.csv') if raw else None,
                'component_energy_bypass_file':str(folder/f'{key}_layer_bypass.csv') if intervention else None}


    def add_diagnostics(attempt_rows):
        lookup = {str(t['task_id']): t for t in tasks.to_dict('records')}
        reference_cache = {}
        rows = []
        prior = saved_records(OUT/'diagnostics_checkpoint.jsonl') if RESUME else []
        validate_saved_attempts(prior)
        saved = {str(x['task_id']):x for x in prior}
        expected = {str(x['task_id']):x for x in attempt_rows.to_dict('records')}
        for tid, old in saved.items():
            if tid not in expected or any(old.get(k)!=expected[tid].get(k) for k in ('code_sha256','prompt_token_ids','generated_token_ids')):
                raise ValueError(f'Diagnostics checkpoint mismatch: {tid}')
            for k,v in old.items():
                if k.endswith('_file') and isinstance(v,str) and not Path(v).is_file():
                    raise FileNotFoundError(f'Checkpoint artifact missing: {v}')
        # Preserve all saved rows even when resuming a non-prefix checkpoint.
        completed=dict(saved)
        print(f'RESUME DIAGNOSTICS: {len(saved)}/{len(attempt_rows)} saved',flush=True)
        # In import mode, old runs without exact IDs still support Radon.
        can_replay = ENABLE_UNCERTAINTY and {'prompt_token_ids', 'generated_token_ids'}.issubset(attempt_rows.columns)
        if can_replay and model is None:
            load_model()
        if MODE == 'replay' and 'telemetry_model_revision' in attempt_rows:
            old = set(attempt_rows['telemetry_model_revision'].dropna().astype(str))
            current = getattr(model.config,'_commit_hash',None)
            if old and (current is None or old != {str(current)}):
                raise ValueError(f'Replay model revision mismatch: original={old}, loaded={current}. Set MODEL_REVISION to original SHA.')
        total_rows = len(attempt_rows); diag_t0 = time.perf_counter()
        for position, row in enumerate(attempt_rows.to_dict('records')):
            tid = str(row['task_id'])
            # Limits (ablations, component energy) use the stratified rank, not the position in the sorted list.
            task_index = SUBSET_RANK.get(tid, position)
            if tid in saved:
                rows.append(saved[tid]); continue
            log_event(f'DIAGNOSTICS START [{position+1}/{total_rows}] task={tid} subset_rank={task_index} '
                      f'elapsed={(time.perf_counter()-diag_t0)/60:.1f} min')
            if tid not in reference_cache:
                reference_cache[tid] = structure_metrics(str(lookup[tid]['canonical_solution']), 'reference')
                if not lookup[tid]['reference_available']:
                    reference_cache[tid] = {k: ('missing_reference' if k.endswith('_status') else np.nan) for k in reference_cache[tid]}
            row.update(reference_cache[tid])
            row.update(structure_metrics(str(row['code']), 'generated'))
            for metric, label in [('loc','loc'), ('cyclomatic_complexity_mean','cc')]:
                a, b = row[f'generated_{metric}'], row[f'reference_{metric}']
                row[f'generated_reference_{label}_ratio'] = a/b if pd.notna(a) and pd.notna(b) and b>0 else np.nan
            row.update({f: np.nan for f in UE_FIELDS})
            row['uncertainty_tokens'] = 0
            row['uncertainty_status'] = 'disabled' if not ENABLE_UNCERTAINTY else 'exact_token_ids_missing'
            if can_replay:
                try:
                    row.update(uncertainty_metrics(row.get('prompt_token_ids'), row.get('generated_token_ids')))
                except Exception as exc:
                    row['uncertainty_status'] = f'{type(exc).__name__}: {exc}'
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    print(f'Uncertainty unavailable for {tid}: {row["uncertainty_status"]}')
            row['mi_status']='disabled'
            if ENABLE_MI and can_replay:
                try:
                    row.update(mi_replay(row,task_index))
                except ModelStateError:
                    raise
                except Exception as exc:
                    row['mi_status']=f'{type(exc).__name__}: {exc}'
                    log_event(f'MI replay failed for {tid}: {exc}','MI_ERROR')
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
            if CE_ENABLED and can_replay:
                try:
                    row.update(component_energy_profile(row,task_index))
                except Exception as exc:
                    row['component_energy_status']=f'{type(exc).__name__}: {exc}'
                    log_event(f'Component energy failed for {tid}: {exc}','MI_ERROR')
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
            else:
                row['component_energy_status']='disabled_or_missing_token_ids'
            log_event(f'DIAGNOSTICS task={tid} Radon={row["generated_radon_status"]} '
                      f'uncertainty={row["uncertainty_status"]}', row['complexity_level'])
            rows.append(row)
            # Checkpoint separately; preserve original measurements if interrupted (one appended line per task).
            completed[tid]=row
            append_jsonl(row, OUT/'diagnostics_checkpoint.jsonl')
        return pd.DataFrame(rows)


    if MODE == 'regrade':
        required_diagnostics = set(DIAGNOSTIC_FIELDS + ['generated_radon_status', 'reference_radon_status', 'uncertainty_status', 'uncertainty_tokens'])
        if not required_diagnostics.issubset(attempts.columns):
            for col in required_diagnostics - set(attempts.columns):
                attempts[col] = np.nan
        # Optional: re-select code from the SAVED raw model output (no regeneration).
        if os.environ.get('REEXTRACT_CODE') == '1':
            if 'raw_response' not in attempts.columns:
                raise ValueError('REEXTRACT_CODE=1 needs raw_response in all_attempts.jsonl')
            names = dict(zip(tasks['task_id'].astype(str), tasks['name']))
            old_sha = attempts['code_sha256'].copy()
            picked = [select_code(r, names.get(str(t))) for r, t in zip(attempts['raw_response'], attempts['task_id'])]
            attempts['code'] = [c for c, _ in picked]
            attempts['code_extraction'] = [m for _, m in picked]
            attempts['code_extraction_policy'] = CODE_EXTRACTION
            attempts['code_sha256'] = attempts['code'].map(code_hash)
            attempts['syntax_valid'] = attempts['code'].map(_compiles)
            changed = attempts['code_sha256'] != old_sha
            # Structure metrics of the generated code must follow the newly selected code.
            for idx in attempts.index[changed]:
                for k, v in structure_metrics(str(attempts.at[idx, 'code']), 'generated').items():
                    attempts.at[idx, k] = v
                ref = attempts.at[idx, 'reference_loc'] if 'reference_loc' in attempts else np.nan
                gen = attempts.at[idx, 'generated_loc']
                attempts.at[idx, 'generated_reference_loc_ratio'] = gen/ref if pd.notna(gen) and pd.notna(ref) and ref > 0 else np.nan
            print(f'REEXTRACT_CODE: code changed for {int(changed.sum())}/{len(attempts)} tasks '
                  f'(policy={CODE_EXTRACTION}); structure metrics recomputed for those tasks.')
        print('Reusing saved diagnostics; no model replay.')
        V7_STATUS = {'v7_status': 'skipped_in_regrade_mode'}
    else:
        attempts = add_diagnostics(attempts)
        if CE_ENABLED:
            ce_folder=OUT/'component_energy'/CE_PROFILE_ID
            for suffix, filename in [('summary','component_energy_all.csv'),('raw','component_energy_raw_all.csv'),
                                     ('layer_bypass','component_energy_bypass_all.csv')]:
                field={'summary':'component_energy_summary_file','raw':'component_energy_raw_file','layer_bypass':'component_energy_bypass_file'}[suffix]
                sources=sorted({Path(x) for x in attempts.get(field,[]) if isinstance(x,str) and Path(x).is_file()})
                if sources:
                    ce_folder.mkdir(parents=True, exist_ok=True)
                    pd.concat([pd.read_csv(x) for x in sources],ignore_index=True).to_csv(ce_folder/filename,index=False)
        # v7: circuit faithfulness -> probe deconfounding -> SAEs (teacher-forced, after all energy measurement).
        V7_STATUS = run_v7_analyses(attempts)
        # Circuit metrics reside in a long-format sidecar; also expose per-task held-out
        # all-token metrics in the main table, without averaging over in-sample rankings.
        attempts['circuit_status'] = 'not_measured'
        cs = OUT/'circuits'/'circuit_summary.csv'
        st = OUT/'circuits'/'circuit_status.csv'
        if V7_STATUS.get('circuit_status') == 'ok':
            if st.is_file():
                try:
                    status_table = pd.read_csv(st, dtype={'task_id': str})
                    if {'task_id','circuit_status'}.issubset(status_table.columns):
                        status_map = status_table.drop_duplicates('task_id').set_index('task_id')['circuit_status']
                        attempts['circuit_status'] = attempts.task_id.astype(str).map(status_map).fillna('not_measured')
                except pd.errors.EmptyDataError:
                    pass
            if cs.is_file():
                try:
                    ct = pd.read_csv(cs, dtype={'task_id':str})
                    if {'ranking','subset','task_id'}.issubset(ct.columns):
                        held = ct.loc[(ct.ranking == 'leave_one_task_out') & (ct.subset == 'all')].drop_duplicates('task_id').set_index('task_id')
                        for col in ['CPR','CMD','CPR_random','integrated_completeness','integrated_retention','integrated_rescue',
                                    'faithfulness_at_5pct','retention_at_5pct','rescue_at_5pct','reliable']:
                            if col in held:
                                attempts['circuit_heldout_'+col] = attempts.task_id.astype(str).map(held[col])
                except pd.errors.EmptyDataError:
                    pass
    attempts.to_csv(OUT / 'all_attempts.csv', index=False)
    save_level_records(attempts, 'all_attempts.csv')
    atomic_frame(attempts, OUT/'all_attempts.jsonl', jsonl=True)

    # Local APPS test grading; runs AFTER all generation, never used for retries.
    local_official = None if MODE == 'replay' else grade_official_locally(attempts)
    if local_official is not None:
        executed_keys=set(zip(local_official.loc[local_official['raw_failure_location'].eq('official_test'),'task_id'],
                              local_official.loc[local_official['raw_failure_location'].eq('official_test'),'code_sha256']))
        attempts['code_executed_locally']=[(str(t),str(h)) in executed_keys for t,h in zip(attempts.task_id,attempts.code_sha256)]
        # Say WHY each ungraded task could not be scored (benchmark/platform vs. grader).
        ungraded = local_official[local_official['official_pass'].isna()].copy()
        ungraded['ungraded_category'] = np.where(ungraded['failure_location'].eq('reference'),
            'task_invalid_on_this_platform (reference solution fails)', 'grader_or_platform_error_on_candidate')
        ungraded_cols = ['task_id','complexity_level','topic','problem_type','ungraded_category',
                         'error_type','failure_location','reference_tests_pass']
        ungraded.reindex(columns=ungraded_cols).to_csv(OUT/'ungraded_tasks.csv', index=False)
        if len(ungraded):
            print(f'\nUNGRADED TASKS ({len(ungraded)}) -> {(OUT/"ungraded_tasks.csv").resolve()}')
            print(ungraded.reindex(columns=ungraded_cols).to_string(index=False))
        official = local_official[['task_id', 'code_sha256', 'official_pass']
                                  + (['inprocess_pass'] if 'inprocess_pass' in local_official else [])].copy()
    elif MODE=='replay':
        official = replay_grades
    else:
        raise RuntimeError('Mandatory APPS grading did not produce results.')
    official['official_pass'] = official['official_pass'].map(parse_pass)
    if 'inprocess_pass' in official:
        official['inprocess_pass'] = official['inprocess_pass'].map(parse_pass)
    attempts = attempts.merge(official, on=['task_id', 'code_sha256'], how='left', validate='many_to_one')
    # Keep unknown outcomes missing; report coverage and possible-score bounds.
    if MODE!='replay':
        known_count=int(attempts['official_pass'].notna().sum())
        GRADER_STATUS=('completed' if known_count==len(attempts) else
                       'completed_partial_coverage' if known_count>0 else 'failed_no_known_grades')
        (OUT/'grader_status.json').write_text(json.dumps({
            'mode':MODE,'grade_mode':GRADE_MODE,'status':GRADER_STATUS,'ready':GRADE_READY,
            'known_grades':known_count,'total_tasks':len(attempts),
            'unknown_grades':len(attempts)-known_count,'log_dir':str(LOG_DIR.resolve())
        },indent=2),encoding='utf-8')
        if not known_count:
            raise RuntimeError('No known correctness grades. Raw attempts and diagnostics saved; evaluation incomplete.')
    attempts['correctness_unknown'] = attempts['official_pass'].isna()
    attempts['pass_at_1'] = attempts['official_pass'].map(lambda x: np.nan if parse_pass(x) is None else int(parse_pass(x)))
    # Per-task correctness percentage: 100 for PASS, 0 for FAIL, NaN for UNKNOWN.
    attempts['pass_at_1_percent_task'] = 100.0 * attempts['pass_at_1']
    attempts['scoring_policy'] = PASS_AT_1_POLICY
    attempts['grader_status']=GRADER_STATUS
    # Preserve the original grading diagnostics, adding the binary scoring decision.
    if OFFICIAL_RESULTS_CSV.is_file():
        grading_log = pd.read_csv(OFFICIAL_RESULTS_CSV)
        grading_log['task_id'] = grading_log['task_id'].astype(str)
        grading_log = grading_log.drop(columns=['pass_at_1', 'pass_at_1_percent_task', 'correctness_unknown', 'scoring_policy'], errors='ignore')
        scoring = attempts[['task_id', 'code_sha256', 'pass_at_1', 'pass_at_1_percent_task', 'correctness_unknown', 'scoring_policy']]
        grading_log = grading_log.merge(scoring, on=['task_id', 'code_sha256'], how='inner', validate='one_to_one')
        atomic_frame(grading_log, OFFICIAL_RESULTS_CSV)
        save_level_records(grading_log, 'official_test_results.csv')
    if not official.empty:
        used = set(zip(attempts['task_id'], attempts['code_sha256']))
        stale = sum((t, h) not in used for t, h in zip(official['task_id'], official['code_sha256']))
        print(f'Official results matched: {int(attempts["official_pass"].notna().sum())} attempts; '
              f'{stale} official rows refer to code not produced in this run.')
    attempts.to_csv(OUT / 'all_attempts.csv', index=False)
    save_level_records(attempts, 'all_attempts.csv')
    atomic_frame(attempts, OUT/'all_attempts.jsonl', jsonl=True)


    # ===================== SESSION TOTALS ==========================
    def paired_total(g, e_col, t_col):
        """Sum energy and duration only if EVERY attempt has a valid pair."""
        e = pd.to_numeric(g[e_col], errors='coerce') if e_col in g else pd.Series(np.nan, index=g.index)
        t = pd.to_numeric(g[t_col], errors='coerce') if t_col in g else pd.Series(np.nan, index=g.index)
        ok = e.notna() & e.ge(0) & t.gt(0)
        return (float(e.sum()), float(t.sum())) if len(g) and ok.all() else (np.nan, np.nan)


    session_rows = []
    for (task_id, rep), g in attempts.groupby(['task_id', 'repetition'], sort=False):
        g = g.sort_values('attempt')
        first, final = g.iloc[0], g.iloc[-1]
        s = {
            'schema_version': first.get('schema_version', SCHEMA_VERSION), 'run_id': RUN_ID,
            'model': MODEL_ID, 'task_id': task_id, 'repetition': rep,
            'native_difficulty':first.get('native_difficulty'), 'reference_available':first.get('reference_available'),
            'complexity': first['complexity'], 'complexity_level': first['complexity_level'], 'topic': first['topic'], 'problem_type': first['problem_type'],
            'benchmark_status': benchmark_status, 'prompt_format': PROMPT_FORMAT,
            'attempts': len(g), 'corrections': len(g) - 1,
            'final_code_sha256': final['code_sha256'],
            'any_truncated': bool(g['truncated'].any()),
            'first_public_pass': first['public_pass'],
            'final_public_pass': final['public_pass'],
            'first_pass': parse_pass(first['official_pass']),
            'final_pass': parse_pass(final['official_pass']),
            'official_pass': parse_pass(final['official_pass']),
            'inprocess_pass': parse_pass(final.get('inprocess_pass')),
            'correctness_unknown': bool(final['correctness_unknown']),
            'pass_at_1': final['pass_at_1'],
            'pass_at_1_percent_task': final['pass_at_1_percent_task'],
            'scoring_policy': PASS_AT_1_POLICY,
            'grader_status':GRADER_STATUS,
        }
        for field in DIAGNOSTIC_FIELDS + ['generated_radon_status', 'reference_radon_status', 'uncertainty_status', 'uncertainty_tokens']:
            s[field] = first[field]
        for key in first.index:
            if key.startswith(('component_energy_', 'circuit_', 'mi_', 'prefill_', 'decode_', 'total_telemetry_', 'gpu_','token_timing','telemetry_','forward_count','model_','kv_','idle_')):
                s[key]=first[key]
        s['input_tokens'] = first['input_tokens']
        s['generated_tokens'] = first['generated_tokens']
        s['correctness_evaluated'] = not s['correctness_unknown']
        s['total_inference_only_wh'], s['total_inference_duration_s'] = paired_total(
            g, 'inference_only_energy_wh', 'inference_only_duration_s')
        s['total_workflow_wh'], s['total_workflow_duration_s'] = paired_total(
            g, 'workflow_energy_wh', 'workflow_duration_s')
        for c in ('cpu', 'gpu', 'ram'):
            s[f'total_{c}_energy_wh'], _ = paired_total(g, f'workflow_{c}_energy_wh', 'workflow_duration_s')
        s['inference_only_avg_power_w'] = power_from_wh(s['total_inference_only_wh'], s['total_inference_duration_s'])
        s['workflow_avg_power_w'] = power_from_wh(s['total_workflow_wh'], s['total_workflow_duration_s'])
        for c in ('cpu', 'gpu', 'ram'):
            s[f'{c}_avg_power_w'] = power_from_wh(s[f'total_{c}_energy_wh'], s['total_workflow_duration_s'])
        s.update(impact(s['total_workflow_wh']))
        s['public_test_energy_wh'] = np.nan  # test-execution energy is not monitored
        s['energy_boundary'] = 'generation_attempt_only; official_testing_energy_excluded'
        session_rows.append(s)

    sessions = pd.DataFrame(session_rows)
    sessions.to_csv(OUT / 'session_results.csv', index=False)
    prediction_cols=['run_id','task_id','complexity','complexity_level','topic','problem_type',
                     'model','model_revision','code_sha256','official_pass','correctness_unknown',
                     'pass_at_1','pass_at_1_percent_task','syntax_valid','truncated','input_tokens','generated_tokens',
                     'generation_s','mean_token_probability','mean_token_entropy','perplexity','gpu_telemetry_status',
                     'telemetry_tokens_match','mi_status','mi_ablation_status','code_extraction']
    predictions=attempts.reindex(columns=prediction_cols)
    predictions.to_csv(OUT/'task_predictions.csv',index=False)

    save_level_records(sessions, 'session_results.csv')
    # ===================== SUMMARY / METADATA ======================
    def summarize(group, level, complexity=None):
        verified = group['final_pass']
        evaluated = group['correctness_evaluated'].astype(bool)
        n = len(group)
        correct = int(verified.eq(True).sum())
        known = int(evaluated.sum())
        a = attempts[attempts['task_id'].isin(group['task_id'])]
        total = group['total_workflow_wh'].sum(min_count=n)
        infer = group['total_inference_only_wh'].sum(min_count=n)
        graded = group[evaluated]
        # Three standard ways to treat ungraded tasks; the policy picks the headline.
        strict_pct = 100*correct/n if n and known == n else np.nan
        exclude_pct = 100*correct/known if known else np.nan
        as_fail_pct = 100*correct/n if n else np.nan
        # The same graded tasks scored by the original in-process APPS harness (when it was also run).
        if 'inprocess_pass' in group and known and group.loc[evaluated, 'inprocess_pass'].notna().any():
            inproc_pct = 100*int(group.loc[evaluated, 'inprocess_pass'].map(parse_pass).eq(True).sum())/known
        else:
            inproc_pct = np.nan
        headline = {'strict': strict_pct, 'exclude_ungraded': exclude_pct,
                    'unknown_as_failure': as_fail_pct}[PASS_AT_1_POLICY]
        # Energy per correct solution uses the SAME task set as the headline Pass@1.
        energy_tasks = graded if PASS_AT_1_POLICY == 'exclude_ungraded' else group
        energy_ok = pd.notna(headline) and correct > 0
        e_total = energy_tasks['total_workflow_wh'].sum(min_count=len(energy_tasks)) if len(energy_tasks) else np.nan
        e_infer = energy_tasks['total_inference_only_wh'].sum(min_count=len(energy_tasks)) if len(energy_tasks) else np.nan
        result = {'model': MODEL_ID, 'run_id': RUN_ID, 'complexity_level': level,
                  'complexity': complexity, 'task_trials': n, 'officially_evaluated_solutions': known,
                  'verified_final_solutions': correct, 'tasks_with_unknown_correctness': n-known,
                  'pass_at_1': headline/100 if pd.notna(headline) else np.nan,
                  'pass_at_1_percent': headline,
                  'accuracy_percent': headline,
                  'pass_at_1_strict_percent': strict_pct,
                  'pass_at_1_exclude_ungraded_percent': exclude_pct,
                  'pass_at_1_unknown_as_failure_percent': as_fail_pct,
                  'pass_at_1_original_apps_harness_percent': inproc_pct,
                  'pass_at_1_denominator': (known if PASS_AT_1_POLICY == 'exclude_ungraded' else n),
                  'evaluated_only_accuracy_percent': 100*correct/known if known else np.nan,
                  'failed_solutions': known-correct,
                  'known_failed_solutions': known-correct,
                  'scored_solutions': known,
                  'all_tasks_officially_evaluated': known == n,
                  'evaluation_coverage_percent': 100*known/n if n else np.nan,
                  'scoring_policy': PASS_AT_1_POLICY,
                  'maximum_attempts': MAX_ATTEMPTS, 'mean_attempts': group['attempts'].mean(),
                  'benchmark_status': benchmark_status, 'prompt_format': PROMPT_FORMAT,
                  'pass_at_1_evaluated': bool(n > 0 and pd.notna(headline)),
                  'pass_at_1_lower_bound_percent': 100*correct/n if n else np.nan,
                  'pass_at_1_upper_bound_percent': 100*(correct+n-known)/n if n else np.nan,
                  'total_workflow_energy_wh': total, 'total_inference_only_energy_wh': infer,
                  'mean_generation_workflow_energy_wh': group['total_workflow_wh'].mean(),
                  'mean_independent_inference_only_energy_wh': group['total_inference_only_wh'].mean(),
                  'energy_per_verified_correct_solution_wh': e_total/correct if energy_ok else np.nan,
                  'inference_energy_per_correct_solution_wh': e_infer/correct if energy_ok else np.nan,
                  'truncated_attempts': int(a['truncated'].sum()),
                  'token_count_mismatches': int((~a['token_counts_match'].astype(bool)).sum()),
                  'mean_input_tokens': pd.to_numeric(a['input_tokens']).mean(),
                  'mean_generated_tokens': pd.to_numeric(a['generated_tokens']).mean()}
        for c in ['total_cpu_energy_wh','total_gpu_energy_wh','total_ram_energy_wh','total_workflow_duration_s','total_inference_duration_s','carbon_gco2e','offsite_water_l','onsite_water_l','combined_water_l']:
            result[c] = group[c].sum(min_count=n)
        result['workflow_avg_power_w'] = power_from_wh(total,result['total_workflow_duration_s'])
        result['inference_only_avg_power_w'] = power_from_wh(infer,result['total_inference_duration_s'])
        for field in DIAGNOSTIC_FIELDS:
            vals = pd.to_numeric(group[field], errors='coerce')
            result[f'avg_{field}'] = vals.mean()
            result[f'valid_n_{field}'] = int(vals.notna().sum())
        result['radon_valid_tasks'] = int(group['generated_radon_status'].eq('ok').sum())
        result['uncertainty_valid_tasks'] = int(group['uncertainty_status'].eq('ok').sum())
        return result

    summary = summarize(sessions, 'Overall')
    level_rows = [summarize(g, LEVELS[int(k)], int(k)) for k,g in sessions.groupby('complexity')]
    summary['macro_pass_at_1_percent'] = (float(np.mean([r['pass_at_1_percent'] for r in level_rows])) if len(level_rows)==3 and all(r['pass_at_1_evaluated'] for r in level_rows) else np.nan)
    summary_table = pd.DataFrame(level_rows+[summary])
    summary_table['accuracy_percent'] = summary_table['pass_at_1_percent']
    # Write the aggregate Pass@1 INTO the task-level CSV files too.
    # Headline follows PASS_AT_1_POLICY; NaN (strict policy only) means UNAVAILABLE, never zero.
    run_pass_pct = summary['pass_at_1_percent']
    level_pass_pct = {r['complexity_level']: r['pass_at_1_percent'] for r in level_rows}
    for frame in (sessions, predictions, attempts):
        frame['run_pass_at_1_percent'] = run_pass_pct
        frame['complexity_pass_at_1_percent'] = frame['complexity_level'].map(level_pass_pct)
        frame['run_pass_at_1_evaluated'] = bool(summary['pass_at_1_evaluated'])
        frame['run_evaluation_coverage_percent'] = summary['evaluation_coverage_percent']
    sessions.to_csv(OUT / 'session_results.csv', index=False)
    predictions.to_csv(OUT / 'task_predictions.csv', index=False)
    attempts.to_csv(OUT / 'all_attempts.csv', index=False)
    atomic_frame(attempts, OUT/'all_attempts.jsonl', jsonl=True)
    save_level_records(sessions, 'session_results.csv')
    save_level_records(attempts, 'all_attempts.csv')

    accuracy_columns = ['model', 'run_id', 'complexity_level', 'task_trials', 'officially_evaluated_solutions', 'verified_final_solutions', 'tasks_with_unknown_correctness', 'failed_solutions', 'known_failed_solutions', 'scored_solutions', 'accuracy_percent', 'pass_at_1_denominator', 'pass_at_1_strict_percent', 'pass_at_1_exclude_ungraded_percent', 'pass_at_1_unknown_as_failure_percent', 'pass_at_1_original_apps_harness_percent', 'pass_at_1_evaluated', 'all_tasks_officially_evaluated', 'evaluation_coverage_percent', 'evaluated_only_accuracy_percent','pass_at_1_lower_bound_percent','pass_at_1_upper_bound_percent','scoring_policy']
    accuracy_table = summary_table[accuracy_columns].copy()
    accuracy_table.to_csv(OUT / 'accuracy_summary.csv', index=False)
    accuracy_table.to_csv(LOG_DIR / 'accuracy_summary.csv', index=False)
    for row in level_rows + [summary]:
        known = row['officially_evaluated_solutions']
        correct = row['verified_final_solutions']
        rate = (f"{row['pass_at_1_percent']:.2f}% [{PASS_AT_1_POLICY}, {correct}/{row['pass_at_1_denominator']}]"
                if row['pass_at_1_evaluated'] else 'UNAVAILABLE (strict policy, incomplete grading)')
        log_event(f"FINAL ACCURACY (Pass@1): {rate} ({correct}/{row['task_trials']} scored; "
                  f"{row['tasks_with_unknown_correctness']} unknown; {known} officially evaluated)", row['complexity_level'])
    summary_table.to_csv(OUT / 'model_summary.csv', index=False)
    pd.DataFrame(level_rows).to_csv(OUT / 'complexity_summary.csv', index=False)
    verified_correct = summary['verified_final_solutions']
    n_evaluated = summary['officially_evaluated_solutions']
    all_evaluated = summary['all_tasks_officially_evaluated']
    cpu_w = pd.to_numeric(attempts.get('workflow_cpu_reported_power_w',pd.Series(dtype=float)), errors='coerce').dropna()
    cpu_power_cv = float(cpu_w.std()/cpu_w.mean()) if len(cpu_w)>1 and cpu_w.mean()>0 else np.nan

    gpu_name = torch.cuda.get_device_name(0) if device == 'cuda' else None
    evaluator_revision=None
    if (EVALUATOR_DIR.parent/'.git').exists():
        try: evaluator_revision=subprocess.check_output(['git','-C',str(EVALUATOR_DIR.parent),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.SubprocessError): pass
    metadata = {
        'schema_version': SCHEMA_VERSION, 'run_id': RUN_ID,
        'model': MODEL_ID, 'requested_model_revision': MODEL_REVISION, 'resolved_model_revision': getattr(model.config, '_commit_hash', None) if model is not None else None, 'benchmark_status': benchmark_status, 'benchmark_source': benchmark_source,
        'diagnostics': {'radon_version': importlib.metadata.version('radon'),
                        'lm_polygraph_version': importlib.metadata.version('lm-polygraph'),
                        'uncertainty_enabled': ENABLE_UNCERTAINTY,
                        'estimator': 'MeanTokenEntropy', 'entropy_units': 'nats',
                        'replay': 'raw logits, exact workflow token IDs, EOS included if generated',
                        'energy_excluded': True,
                        'sampling': 'first N tasks per difficulty by numeric problem_id (near-balanced); '
                                    'expensive analyses on the SUBSET_RANK prefix (task_subset_order.csv)'},
        'dataset_complexity_distribution': actual_distribution,
        'selected_complexity_distribution': {int(k): int(v) for k, v in tasks.groupby('complexity').size().items()},
        'logging_directory': str(LOG_DIR.resolve()),
        'dataset_sha256': DATASET_SHA256, 'dataset_id': DATASET_ID, 'dataset_revision': DATASET_REVISION, 'dataset_split': 'test', 'complexity_levels': COMPLEXITY_LEVELS, 'max_tasks_total': MAX_TASKS,
        'grader': GRADER_DESCRIPTION, 'grader_stdin_runner': GRADING_STDIN_RUNNER,
        'grader_process_grace_seconds': GRADING_PROCESS_GRACE_SECONDS,
        'grader_also_original_inprocess_harness': GRADING_ALSO_INPROCESS,
        'prompt_format': PROMPT_FORMAT,
        'repetitions': REPETITIONS, 'max_attempts': MAX_ATTEMPTS, 'evaluation_type': 'one-pass-Pass@1',
        'pass_at_1_policy': PASS_AT_1_POLICY,
        'max_new_tokens': MAX_NEW_TOKENS, 'decoding': 'greedy (do_sample=False)', 'seed': SEED,
        'generated_code_executed_locally': ENABLE_LOCAL_OFFICIAL_TESTS,
        'local_test_timeout': GRADING_TIMEOUT_SECONDS,
        'grading_process_timeout': GRADING_PROCESS_TIMEOUT_SECONDS,
        'reference_tests_validated_when_available': VALIDATE_REFERENCE_TESTS,
        'grader_runtime_backend':('subprocess_per_case_stdin_file_apps_compare (standard input); '
                                  'types.ModuleType_compat_main_guard (call-based)' if GRADING_STDIN_RUNNER == 'process'
                                  else 'types.ModuleType_compat_main_guard'),
        'grader_main_guard_compatibility':True,
        'generated_code_sanitized': SANITIZE_GENERATED_CODE,
        'evaluator_git_revision': evaluator_revision,
        'results_matched_by': 'task_id + code_sha256',
        'official_tests_for_retry': False, 'external_testing_energy_included': False,
        'model_loading_and_warmup_excluded': True, 'warmup_runs': WARMUP_RUNS,
        'codecarbon_settings': {'tracking_mode': 'machine', 'measure_power_secs': MEASURE_POWER_SECS,
                                'pue': 1.0, 'one_csv_per_measurement': True},
        'codecarbon_hardware': hardware_info,
        'cpu_reported_power_cv': cpu_power_cv,
        'impact_factors': {'grid_carbon_g_per_kwh': GRID_CARBON_G_PER_KWH,
                           'grid_water_l_per_kwh': GRID_WATER_L_PER_KWH,
                           'onsite_wue_l_per_kwh_it': ONSITE_WUE_L_PER_KWH_IT, 'pue': PUE,
                           'region': REGION, 'source': FACTOR_SOURCE},
        'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                     'cuda': torch.version.cuda, 'transformers': transformers.__version__,
                     'codecarbon': codecarbon.__version__, 'pandas': pd.__version__},
        'device': device, 'gpu_name': gpu_name, 'dtype': str(dtype), 'platform': platform.platform(),
    }
    if IMPORT_RESULTS_ONLY and (BACKUP_DIR / 'metadata.json').is_file():
        previous = json.loads((BACKUP_DIR / 'metadata.json').read_text(encoding='utf-8'))
        if previous.get('run_id') == RUN_ID:
            previous.update({'official_results_imported_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                             'official_results_file': str(OFFICIAL_RESULTS_CSV.resolve()),
                             'cpu_reported_power_cv': cpu_power_cv, 'diagnostics': metadata['diagnostics']})
            metadata = previous
    if local_official is not None:
        metadata['grader'] = GRADER_DESCRIPTION
        metadata['grader_stdin_runner'] = GRADING_STDIN_RUNNER
        metadata['grader_process_grace_seconds'] = GRADING_PROCESS_GRACE_SECONDS
        metadata['grader_also_original_inprocess_harness'] = GRADING_ALSO_INPROCESS
        metadata['local_test_timeout'] = GRADING_TIMEOUT_SECONDS
        metadata['grading_process_timeout'] = GRADING_PROCESS_TIMEOUT_SECONDS
    metadata['mechanistic_interpretability']={'enabled':ENABLE_MI,'save_tensors':MI_SAVE_TENSORS,
        'max_sampled_positions':MI_MAX_POSITIONS,'attention_enabled':MI_CAPTURE_ATTENTION,
        'ablation_enabled':MI_ENABLE_ABLATION,'replay_separate_from_energy':True,'replay_gpu':gpu_name,'replay_dtype':str(dtype),
        'replay_model_revision':getattr(model.config,'_commit_hash',None) if model is not None else None,
        'token_timing_scope':'CUDA forward duration; not a direct measurement of token energy',
        'causal_scope':'Optional single-head zero ablation; no claim of full circuit discovery',
        'detail_task_limit':MI_DETAIL_TASK_LIMIT, 'ablation_task_limit':MI_ABLATION_TASK_LIMIT,
        'detail_scope':'all tasks: *_tokens.csv, *_layers_mean.csv, *_heads_mean.csv; detail subset (SUBSET_RANK < '
                       'detail_task_limit, or all when 0): *_layers.csv.gz, *_heads.csv.gz, *_vectors.npz, *_probe_acts.npz',
        'subset_order':'balanced: levels taken in turn (1,2,3,...), seeded shuffle within level; task_subset_order.csv',
        'checkpoints':'append-only all_attempts.jsonl and diagnostics_checkpoint.jsonl; torn last line repaired on resume'}
    metadata['component_energy']={'enabled':CE_ENABLED,'schema':'component_energy_v1',
        'profile_id':CE_PROFILE_ID,'task_limit':CE_TASK_LIMIT,'layers':CE_LAYERS,
        'phases':list(CE_PHASES),'repeats':CE_REPEATS,'min_seconds':CE_MIN_SECONDS,
        'max_seconds':CE_MAX_SECONDS,'max_tokens':CE_MAX_TOKENS,'projections':CE_PROJECTIONS,
        'actual_layer_bypass':CE_BYPASS,
        'task_budget_seconds':CE_TASK_BUDGET_SECONDS,
        'task_selection':'stratified SUBSET_RANK prefix (task_subset_order.csv), not the first N sorted tasks',
        'probe_task_limit':PROBE_TASK_LIMIT, 'circuit_task_limit':CIRCUIT_TASK_LIMIT,
        'reference_cache_shared':REFERENCE_CACHE_SHARED,
        'scope':'repeated isolated component calls on captured fixed inputs; no-cache; separate from generation',
        'meter':'NVML whole-device total energy counter; unresolved windows remain missing',
        'head_energy':'not measured; fused attention is profiled at module level',
        'accounting':'inclusive layers and nested module energies are NOT additive',
        'layer_bypass':'actual forward replacement, fixed-token teacher-forced energy and logprob effect; not pass@1',
        'cached_decode_component_energy':False}
    metadata['grader_status']=GRADER_STATUS
    metadata['grader_timeout_mechanism']=TIMEOUT_MECHANISM
    metadata['grader_platform']=platform.platform()
    metadata['grade_mode']=GRADE_MODE
    metadata['grader_setup_error']=GRADER_SETUP_ERROR
    metadata['task_sample_source']=str(manifest_source) if manifest_source is not None else 'first_n_per_difficulty_by_problem_id'
    metadata['candidate_timeout_scored_as']='failure (TimeoutError)'
    metadata['idle_baseline']=dict(IDLE_BASELINE) if IDLE_BASELINE else None
    metadata['energy_methods']=['nvml_total_energy_counter','nvmlDeviceGetSamples_power_held_back_attribution',
                                'nvmlDeviceGetPowerUsage_trapezoid','codecarbon']
    if not IMPORT_RESULTS_ONLY:
        metadata['max_new_tokens']=MAX_NEW_TOKENS
    metadata['mechanistic_interpretability'].update({'logit_lens':'final norm + LM head on each residual_output',
        'layer_skip_ablation':MI_LAYER_ABLATION,'attention_replay_backend':'eager (replay only)',
        'attention_float32_fallback':MI_ATTENTION_FP32_FALLBACK,
        'attention_precision_column':'mi_attention_precision: model dtype, or float32_fallback when fp16 weights were non-finite',
        'kv_cache_columns':'analytic, standard/GQA attention'})
    if generation_info and MODE == 'collect':
        metadata['generation'] = generation_info
        metadata['decoding'] = 'greedy (do_sample=False)' + (', GREEDY_STRICT' if GREEDY_STRICT else
                                                              ', model generation_config logits processors apply')
    metadata.setdefault('numerics', {})[MODE] = numerics_info()
    metadata['v7_analyses']={
        'status': V7_STATUS,
        'circuit': {'enabled': MI_CIRCUIT, 'task_limit': CIRCUIT_TASK_LIMIT, 'corruption': CIRCUIT_CORRUPTION,
                    'components': CIRCUIT_COMPONENTS, 'ranking': f'single-component activation patching, {CIRCUIT_RANK} effect',
                    'proportions': CIRCUIT_PROPORTIONS, 'metric': 'mean teacher-forced log-prob of generated tokens (all; code only)',
                    'faithfulness': '(m(C)-m(empty))/(m(full)-m(empty)), complement corrupted (MIB)',
                    'CPR_CMD': 'trapezoid area over circuit proportion in [0,1], exact size-0 point included',
                    'retention': 'dP(circuit_only)/dP(clean), dP(x)=m(x)-m(corrupt); NaN when dP(clean) < min_gap (arXiv 2607.19954)',
                    'rescue': 'dP(circuit_only)-dP(none) = m(circuit_only)-m(none), nats (arXiv 2607.19954)',
                    'circuit_only': 'corrupted run, circuit restored from the clean run',
                    'none': 'clean run, circuit corrupted (column m_complement)',
                    'reference_scores': CIRCUIT_REFERENCE_SCORES, 'random_repeats': CIRCUIT_RANDOM_REPEATS,
                    'random_circuits': 'drawn once per task and size, shared by all rankings',
                    'granularity': 'node-level heads/MLPs, MIB-inspired (not edge-level MIB benchmark)',
                    'cache_device': CIRCUIT_CACHE_DEVICE, 'low_vram_mode': LOW_VRAM,
                    'oom_handling': 'a task that runs out of GPU memory is skipped and listed in circuits/circuit_status.csv',
                    'min_gap_nats': CIRCUIT_MIN_GAP},
        'probes': {'enabled': MI_PROBES, 'layer_fractions': PROBE_LAYER_FRACTIONS, 'C': PROBE_C,
                   'cv': 'GroupKFold by task', 'control_task': 'random label per input-token type (Hewitt & Liang 2019)',
                   'surface_baseline': 'local: hashed current/previous token identity, bigram, causal position, token formatting; '
                                       'no prefix fence state',
                   'surface_C': f'nested: inner GroupKFold ({PROBE_INNER_FOLDS}) over {PROBE_SURFACE_C_GRID} within each outer training fold',
                   'label_scope': 'Fence-based only; unfenced Python is not identified as code by this label.',
                   'prefix_rule': 'next_token_in_code equals the ``` parity of the generated prefix; reported as prefix_fence_rule_acc',
                   'matched_control': 'token ambiguity identified in training folds only',
                   'control_repeats': PROBE_CONTROL_REPEATS,
                   'entropy_cutoff_nats': PROBE_ENTROPY_CUTOFF},
        'sae': {'enabled': MI_SAE, 'layer_fraction': SAE_LAYER_FRACTION, 'expansion': SAE_EXPANSION, 'k': SAE_K,
                'steps': SAE_STEPS, 'batch': SAE_BATCH, 'lr': SAE_LR, 'seeds': SAE_SEEDS, 'device': SAE_DEVICE,
                'threads': SAE_THREADS, 'pw_mcc': 'Hungarian matching of |cosine| between decoder rows',
                'dame_judge_model': DAME_JUDGE_MODEL, 'dame_min_firings': DAME_MIN_FIRINGS,
                'dame_features_per_quartile': DAME_FEATURES_PER_QUARTILE,
                'min_tokens': SAE_MIN_TOKENS, 'dame_protocol': 'adapted token-level; not exact paper reproduction'}}
    if MODE == 'regrade' and (BACKUP_DIR/'metadata.json').is_file():
        saved_meta = json.loads((BACKUP_DIR/'metadata.json').read_text(encoding='utf-8'))
        for field in ('component_energy', 'v7_analyses', 'mechanistic_interpretability', 'mi_analysis_schema'):
            if field in saved_meta:
                metadata[field] = saved_meta[field]
            else:
                metadata.pop(field, None)
    metadata['task_manifest_sha256']=hashlib.sha256((OUT/'task_manifest.csv').read_bytes()).hexdigest()
    if model_info: metadata['model_architecture_provenance']=model_info
    metadata['pass_at_1_policy'] = PASS_AT_1_POLICY
    metadata['code_extraction_policy'] = CODE_EXTRACTION
    metadata['logging_directory'] = str(LOG_DIR.resolve())
    metadata['gpu_folder'] = GPU_FOLDER
    metadata['trust_remote_code'] = TRUST_REMOTE_CODE
    if MODE != 'regrade':
        metadata['mi_analysis_schema'] = SCHEMA_VERSION
    (OUT / 'metadata.json').write_text(json.dumps(metadata, indent=2, default=str), encoding='utf-8')

    print('\nACCURACY BY COMPLEXITY AND OVERALL')
    display(accuracy_table.round(2))
    print('Logs:', LOG_DIR.resolve())
    print('\nMODEL SUMMARY')
    display(summary_table.round(5))
    print('\nSESSION RESULTS')
    display(sessions.head().round(5))
    print('Output:', OUT.resolve())
    print('ONE-PASS: one solution per task, no retries. Prompt format:', PROMPT_FORMAT)
    if len(sessions):
        def pct(x):
            return f'{x:.2f}%' if pd.notna(x) else 'unavailable'
        if summary['pass_at_1_evaluated']:
            print(f'APPS Pass@1 = {pct(summary["pass_at_1_percent"])} '
                  f'({verified_correct}/{summary["pass_at_1_denominator"]}; policy={PASS_AT_1_POLICY})')
        else:
            print(f'APPS Pass@1 = UNAVAILABLE under strict policy: {n_evaluated}/{len(sessions)} graded.')
        print(f'  Grading coverage: {n_evaluated}/{len(sessions)} tasks ({pct(summary["evaluation_coverage_percent"])})')
        print(f'  exclude_ungraded   : {pct(summary["pass_at_1_exclude_ungraded_percent"])} ({verified_correct}/{n_evaluated})')
        print(f'  unknown_as_failure : {pct(summary["pass_at_1_unknown_as_failure_percent"])} ({verified_correct}/{len(sessions)})')
        print(f'  strict             : {pct(summary["pass_at_1_strict_percent"])}')
        if pd.notna(summary.get('pass_at_1_original_apps_harness_percent', np.nan)):
            print(f'  original in-process APPS harness, same graded tasks: '
                  f'{pct(summary["pass_at_1_original_apps_harness_percent"])}')
        if not all_evaluated:
            print('  See ungraded_tasks.csv for why each ungraded task could not be scored.')
    if RESUME:
        atomic_json({"run_id":RUN_ID,"model":MODEL_ID,"tasks":len(tasks)}, OUT/"collect_complete.json")
