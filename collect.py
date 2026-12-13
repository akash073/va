# -*- coding: utf-8 -*-
"""Inference-only telemetry for available saved verification models.
Based on the supplied YOLO telemetry collector (same 83 columns).
Paste into a Jupyter cell or open the supplied notebook. Load only trusted checkpoints.
MNIST-trained ten-class ResNet-50 variants; official MNIST test split only.
Models run sequentially in the same notebook kernel; RSS may retain allocations.
"""
import os
# os.environ["MODEL_ROOT"] = "saved_verification_models_mnist"
# os.environ["DATASETS"] = "MNIST"
# os.environ["NUM_TEST_SAMPLES"] = "100"
# os.environ["CPU_THREADS"] = "1"
# os.environ["WARMUP_RUNS"] = "5"
# os.environ["OUTPUT_ROOT"] = "test_results_notebook"

import hashlib, os, platform, socket, sys, time, json, random, gc
from pathlib import Path
from functools import partial
import pandas as pd
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torchvision import datasets, transforms
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

NUM_TEST_SAMPLES = int(os.getenv("NUM_TEST_SAMPLES", "10"))
WARMUP_RUNS = int(os.getenv("WARMUP_RUNS", "5"))
SEED = int(os.getenv("SEED", "42"))
CPU_THREADS = int(os.getenv("CPU_THREADS", "1"))
DATA_ROOT = Path(os.getenv("DATA_ROOT", "./data"))
IMAGENET_ROOT = Path(os.getenv("IMAGENET_ROOT", str(DATA_ROOT / "imagenet")))
MODEL_ROOT = Path(os.getenv("MODEL_ROOT", "saved_verification_models_mnist"))
DATASETS = [x.strip() for x in os.getenv("DATASETS", "MNIST").split(",") if x.strip()]
OUTPUT_ROOT = Path(os.getenv("OUTPUT_ROOT", str(Path.cwd() / "test_results")))
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
# Quantized torchvision models require CPU; keep every variant on CPU for comparison.
DEVICE = torch.device("cpu")
MODEL_NAMES = ["genuine_resnet50_mnist", "N1_modified_resnet50", "N2_reduced_resnet50",
               "N3_int8_dynamic", "N3_int8_full", "N4_pruned50",
               "N5_res160", "N6_random_w", "N7_padded_mimic"]
DATASET_CLASSES = {"MNIST": datasets.MNIST, "CIFAR10": datasets.CIFAR10,
                   "FashionMNIST": datasets.FashionMNIST, "KMNIST": datasets.KMNIST,
                   "CIFAR100": datasets.CIFAR100}
if NUM_TEST_SAMPLES <= 0 or CPU_THREADS <= 0 or WARMUP_RUNS < 0:
    raise ValueError("Invalid sample, thread or warm-up count")
if set(DATASETS) - {"MNIST"}:
    raise ValueError(f"Unsupported datasets: {DATASETS}")

# ============================================================
# 3. OPTIONAL PACKAGES
# ============================================================

try:
    from codecarbon import EmissionsTracker
    import codecarbon

    CODECARBON_AVAILABLE = True
    CODECARBON_VERSION = (
        codecarbon.__version__
    )

except Exception:
    EmissionsTracker = None
    CODECARBON_AVAILABLE = False
    CODECARBON_VERSION = "unavailable"

    print(
        "CodeCarbon not available. "
        "Energy fields will be blank in final CSVs."
    )


try:
    import pynvml

    pynvml.nvmlInit()

    NVML_AVAILABLE = True

    NVML_HANDLE = (
        pynvml
        .nvmlDeviceGetHandleByIndex(0)
        if torch.cuda.is_available()
        else None
    )

except Exception:
    NVML_AVAILABLE = False
    NVML_HANDLE = None

    print(
        "pynvml not available."
    )


try:
    import cpuinfo

    _CPU_INFO = (
        cpuinfo.get_cpu_info()
    )

    CPU_MODEL_NAME = (
        _CPU_INFO.get(
            "brand_raw",
            "Unknown",
        )
    )

    CPU_ARCH = (
        _CPU_INFO.get(
            "arch",
            platform.machine(),
        )
    )

except Exception:
    CPU_MODEL_NAME = (
        platform.processor()
        or "Unknown"
    )

    CPU_ARCH = (
        platform.machine()
    )


CPU_TDP_W = None


# ============================================================
# 4. SYSTEM INFORMATION
# ============================================================

TORCH_VERSION = torch.__version__
PYTHON_VERSION = (
    sys.version.split()[0]
)

OS_NAME = platform.system()
OS_VERSION = platform.version()

OS_ARCHITECTURE = (
    platform.machine()
)

SYSTEM_RAM_TOTAL_GB = round(
    psutil
    .virtual_memory()
    .total
    / (1024 ** 3),
    2,
)

CPU_CORE_COUNT = (
    psutil.cpu_count(
        logical=False
    )
)

CPU_THREAD_COUNT = (
    psutil.cpu_count(
        logical=True
    )
)


def get_os_full_name():

    system = (
        platform.system()
    )

    architecture = (
        platform.machine()
    )

    if system == "Windows":

        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                (
                    r"SOFTWARE\Microsoft"
                    r"\Windows NT"
                    r"\CurrentVersion"
                ),
            )

            product_name = (
                winreg.QueryValueEx(
                    key,
                    "ProductName",
                )[0]
            )

            display_version = (
                winreg.QueryValueEx(
                    key,
                    "DisplayVersion",
                )[0]
            )

            current_build = (
                winreg.QueryValueEx(
                    key,
                    "CurrentBuild",
                )[0]
            )

            return (
                f"{product_name} "
                f"{display_version} "
                f"Build {current_build} "
                f"{architecture}"
            )

        except Exception:

            return (
                f"Windows "
                f"{platform.release()} "
                f"{architecture}"
            )

    if system == "Linux":

        info = {}

        try:

            with open(
                "/etc/os-release",
                "r",
                encoding="utf-8",
            ) as f:

                for line in f:

                    if "=" in line:

                        key, value = (
                            line
                            .strip()
                            .split("=", 1)
                        )

                        info[key] = (
                            value.strip('"')
                        )

        except Exception:
            pass

        pretty_name = (
            info.get(
                "PRETTY_NAME"
            )
        )

        if pretty_name:

            return (
                f"{pretty_name} "
                f"{architecture}"
            )

        return (
            f"Linux "
            f"{platform.release()} "
            f"{architecture}"
        )

    if system == "Darwin":

        return (
            f"macOS "
            f"{platform.mac_ver()[0]} "
            f"{architecture}"
        )

    return (
        f"{system} "
        f"{platform.release()} "
        f"{architecture}"
    )


OS_FULL_NAME = (
    get_os_full_name()
)


# ============================================================
# 5. DEVICE ID
# ============================================================

def make_stable_device_id():

    raw = (
        f"{socket.gethostname()}-"
        f"{platform.system()}-"
        f"{platform.machine()}-"
        f"{CPU_MODEL_NAME}"
    )

    return hashlib.sha256(
        raw.encode(
            "utf-8"
        )
    ).hexdigest()


DEVICE_UUID = (
    make_stable_device_id()
)

DEVICE_SHORT = (
    DEVICE_UUID[:8]
)

DEVICE_LOG_DIR = (
    OUTPUT_ROOT
    / DEVICE_SHORT
)

DEVICE_LOG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def get_hostname():

    return (
        socket.gethostname()
    )


# ============================================================
# 6. GPU STATIC INFORMATION
# ============================================================

def get_cuda_driver_version():

    if not NVML_AVAILABLE:
        return None

    try:

        value = (
            pynvml
            .nvmlSystemGetDriverVersion()
        )

        if isinstance(
            value,
            bytes,
        ):
            return value.decode(
                "utf-8"
            )

        return value

    except Exception:
        return None


CUDA_DRIVER_VERSION = (
    get_cuda_driver_version()
)


def get_gpu_static():

    result = {
        "gpu_driver_version":
            CUDA_DRIVER_VERSION,

        "gpu_compute_capability":
            None,

        "gpu_power_limit_w":
            None,

        "gpu_memory_total_mb":
            None,
    }

    if torch.cuda.is_available():

        try:

            props = (
                torch.cuda
                .get_device_properties(0)
            )

            result[
                "gpu_compute_capability"
            ] = (
                f"{props.major}."
                f"{props.minor}"
            )

        except Exception:
            pass

    if (
        not NVML_AVAILABLE
        or NVML_HANDLE is None
    ):
        return result

    try:

        power_limit = (
            pynvml
            .nvmlDeviceGetPowerManagementLimit(
                NVML_HANDLE
            )
        )

        memory = (
            pynvml
            .nvmlDeviceGetMemoryInfo(
                NVML_HANDLE
            )
        )

        result[
            "gpu_power_limit_w"
        ] = round(
            power_limit / 1000.0,
            2,
        )

        result[
            "gpu_memory_total_mb"
        ] = round(
            memory.total
            / (1024 ** 2),
            2,
        )

    except Exception:
        pass

    return result


GPU_STATIC = (
    get_gpu_static()
)


def get_gpu_core_thread():

    if not torch.cuda.is_available():

        return (
            None,
            None,
        )

    try:

        props = (
            torch.cuda
            .get_device_properties(0)
        )

        sm_count = (
            props.multi_processor_count
        )

        cores_per_sm = {
            2: 32,
            3: 192,
            5: 128,
            6: 64,
            7: 64,
            8: 128,
            9: 128,
        }.get(
            props.major,
            64,
        )

        gpu_core_count = (
            sm_count
            * cores_per_sm
        )

        gpu_thread_count = (
            sm_count
            * props
            .max_threads_per_multi_processor
        )

        return (
            gpu_core_count,
            gpu_thread_count,
        )

    except Exception:

        return (
            None,
            None,
        )


(
    GPU_CORE_COUNT,
    GPU_THREAD_COUNT,
) = get_gpu_core_thread()


# ============================================================
# 7. RUNTIME HARDWARE HELPERS
# ============================================================

def get_gpu_name():

    try:

        if torch.cuda.is_available():

            return (
                torch.cuda
                .get_device_name(0)
            )

        return "No GPU"

    except Exception:

        return "Unknown"


def get_cpu_usage():

    try:

        return (
            psutil.cpu_percent(
                interval=None
            )
        )

    except Exception:

        return None


def get_cpu_freq():

    try:

        freq = (
            psutil.cpu_freq()
        )

        return (
            round(
                freq.current,
                2,
            )
            if freq
            else None
        )

    except Exception:

        return None


def get_memory_footprint_mb():

    try:

        return round(
            psutil
            .Process(
                os.getpid()
            )
            .memory_info()
            .rss
            / (1024 ** 2),
            4,
        )

    except Exception:

        return None


def get_cpu_temp():

    try:

        temps = (
            psutil
            .sensors_temperatures()
        )

        if not temps:

            return None

        for key in (
            "coretemp",
            "k10temp",
            "cpu_thermal",
            "acpitz",
        ):

            if key in temps:

                values = [
                    item.current
                    for item
                    in temps[key]
                    if (
                        item.current
                        is not None
                        and item.current > 0
                    )
                ]

                if values:

                    return round(
                        sum(values)
                        / len(values),
                        1,
                    )

    except Exception:
        pass

    return None


def get_cpu_power_draw_w():

    return None


def get_cpu_cores_used():

    try:

        return sum(
            1
            for value
            in psutil.cpu_percent(
                percpu=True
            )
            if value > 1.0
        )

    except Exception:

        return None


def get_gpu_metrics():

    result = {
        "gpu_power_draw_w":
            None,

        "gpu_utilization_pct":
            None,

        "gpu_temp_c":
            None,

        "gpu_memory_used_mb":
            None,

        "gpu_sm_clock_mhz":
            None,

        "gpu_memory_clock_mhz":
            None,
    }

    if (
        not NVML_AVAILABLE
        or NVML_HANDLE is None
    ):

        return result

    try:

        power = (
            pynvml
            .nvmlDeviceGetPowerUsage(
                NVML_HANDLE
            )
        )

        utilization = (
            pynvml
            .nvmlDeviceGetUtilizationRates(
                NVML_HANDLE
            )
        )

        temperature = (
            pynvml
            .nvmlDeviceGetTemperature(
                NVML_HANDLE,
                pynvml.NVML_TEMPERATURE_GPU,
            )
        )

        memory = (
            pynvml
            .nvmlDeviceGetMemoryInfo(
                NVML_HANDLE
            )
        )

        sm_clock = (
            pynvml
            .nvmlDeviceGetClockInfo(
                NVML_HANDLE,
                pynvml.NVML_CLOCK_SM,
            )
        )

        memory_clock = (
            pynvml
            .nvmlDeviceGetClockInfo(
                NVML_HANDLE,
                pynvml.NVML_CLOCK_MEM,
            )
        )

        return {
            "gpu_power_draw_w":
                round(
                    power / 1000.0,
                    2,
                ),

            "gpu_utilization_pct":
                utilization.gpu,

            "gpu_temp_c":
                temperature,

            "gpu_memory_used_mb":
                round(
                    memory.used
                    / (1024 ** 2),
                    2,
                ),

            "gpu_sm_clock_mhz":
                sm_clock,

            "gpu_memory_clock_mhz":
                memory_clock,
        }

    except Exception:

        return result


# ============================================================
# 8. EXACT REFERENCE COLUMN ORDER
# ============================================================

REFERENCE_COLUMNS = [
    "timestamp",
    "unique_device_id",
    "device_short_id",
    "pc_name",
    "collection_mode",
    "sample_index",
    "sample_id",
    "true_label",
    "prediction",
    "correct",
    "dataset",
    "model_type",
    "parameters",
    "model_flops",
    "checkpoint_path",
    "confidence_score",
    "logit_margin",
    "entropy",
    "execution_time_sec",
    "cpu_energy_kwh",
    "gpu_energy_kwh",
    "ram_energy_kwh",
    "total_energy_kwh",
    "total_emissions_kg",
    "carbon_intensity_kgco2_kwh",
    "codecarbon_version",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "tokens_per_second",
    "joules_per_token",
    "energy_per_token_kwh",
    "watts_estimated",
    "gpu_energy_pct_of_total",
    "cpu_energy_pct_of_total",
    "cpu_model",
    "cpu_architecture",
    "cpu_core_count",
    "cpu_thread_count",
    "cpu_core",
    "cpu_thread",
    "cpu_tdp_w",
    "cpu_usage_pct",
    "cpu_clock_mhz",
    "cpu_temp_c",
    "cpu_power_draw_w",
    "cpu_cores_used",
    "gpu_model",
    "gpu_core",
    "gpu_thread",
    "gpu_driver_version",
    "gpu_compute_capability",
    "gpu_power_limit_w",
    "gpu_memory_total_mb",
    "gpu_power_draw_w",
    "gpu_utilization_pct",
    "gpu_temp_c",
    "gpu_memory_used_mb",
    "gpu_sm_clock_mhz",
    "gpu_memory_clock_mhz",
    "cuda_driver_version",
    "cuda_available",
    "device_type",
    "ram_usage_pct",
    "memory_footprint_mb",
    "system_ram_total_gb",
    "os_name",
    "os_version",
    "os_architecture",
    "os_full_name",
    "python_version",
    "torch_version",
    "model_accuracy",
    "model_precision_weighted",
    "model_recall_weighted",
    "model_f1_weighted",
    "quantum_computing",
    "model_under_attack",
    "source_qubits",
    "n_qubits",
    "fidelity",
    "pennylane_device",
    "pennylane_version",
]


# ============================================================
# 9. PREDICTION QUALITY
# ============================================================

def get_prediction_quality(
    logits,
):

    probs = (
        F.softmax(
            logits.float(),
            dim=-1,
        )
        .squeeze()
    )

    confidence = float(
        probs.max().item()
    )

    top2 = (
        torch.topk(
            logits.float().squeeze(),
            k=2,
        )
        .values
    )

    margin = float(
        (
            top2[0]
            - top2[1]
        ).item()
    )

    entropy = float(
        -(
            probs
            * torch.log(
                probs + 1e-12
            )
        )
        .sum()
        .item()
    )

    return (
        round(
            confidence,
            6,
        ),

        round(
            margin,
            6,
        ),

        round(
            entropy,
            6,
        ),
    )


# ============================================================
# 10. ENERGY TRACKING
# ============================================================

def extract_energy_data(
    tracker,
    emissions_value,
):

    final_data = getattr(
        tracker,
        "final_emissions_data",
        None,
    )

    cpu_energy = (
        getattr(
            final_data,
            "cpu_energy",
            0,
        )
        if final_data
        else 0
    )

    gpu_energy = (
        getattr(
            final_data,
            "gpu_energy",
            0,
        )
        if final_data
        else 0
    )

    ram_energy = (
        getattr(
            final_data,
            "ram_energy",
            0,
        )
        if final_data
        else 0
    )

    total_energy = (
        getattr(
            final_data,
            "energy_consumed",
            0,
        )
        if final_data
        else 0
    )

    carbon_intensity = None

    if (
        emissions_value
        and total_energy
        and total_energy > 0
    ):

        carbon_intensity = (
            emissions_value
            / total_energy
        )

    return (
        float(cpu_energy or 0),
        float(gpu_energy or 0),
        float(ram_energy or 0),
        float(total_energy or 0),
        carbon_intensity,
    )


def run_with_energy_tracking(
    inference_fn,
    *args,
    project_name,
    codecarbon_filename,
    **kwargs,
):

    energy_dir = (
        OUTPUT_ROOT
        / "codecarbon" / DEVICE_SHORT
    )

    energy_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if CODECARBON_AVAILABLE:

        tracker = (
            EmissionsTracker(
                project_name=
                    project_name,

                output_dir=
                    str(
                        energy_dir
                    ),

                output_file=
                    codecarbon_filename,

                log_level=
                    "error",

                save_to_file=
                    True,
            )
        )

        tracker.start()

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        t0 = (
            time.perf_counter()
        )

        result = (
            inference_fn(
                *args,
                **kwargs,
            )
        )

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        exec_time = (
            time.perf_counter()
            - t0
        )

        emissions_value = (
            tracker.stop()
        )

        (
            cpu_energy,
            gpu_energy,
            ram_energy,
            total_energy,
            carbon_intensity,
        ) = extract_energy_data(
            tracker,
            emissions_value,
        )

    else:

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        t0 = (
            time.perf_counter()
        )

        result = (
            inference_fn(
                *args,
                **kwargs,
            )
        )

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        exec_time = (
            time.perf_counter()
            - t0
        )

        cpu_energy = 0.0
        gpu_energy = 0.0
        ram_energy = 0.0
        total_energy = 0.0
        emissions_value = 0.0
        carbon_intensity = None

    gpu_metrics = (
        get_gpu_metrics()
    )

    return (
        result,
        exec_time,
        cpu_energy,
        gpu_energy,
        ram_energy,
        total_energy,
        emissions_value,
        carbon_intensity,
        gpu_metrics,
    )


# ============================================================
# 11. EXACT TELEMETRY ROW
# ============================================================

def build_row(
    *,
    model_name,
    prediction,
    exec_time,
    parameters,
    true_label,
    sample_index,
    logits,
    cpu_energy,
    gpu_energy,
    ram_energy,
    total_energy,
    emissions_value,
    carbon_intensity,
    gpu_metrics,
    model_flops,
    dataset_name,
    checkpoint_path,
    input_tokens,
):

    (
        confidence_score,
        logit_margin,
        entropy,
    ) = get_prediction_quality(
        logits
    )

    total_energy = (
        total_energy
        or 0.0
    )

    cpu_energy = (
        cpu_energy
        or 0.0
    )

    gpu_energy = (
        gpu_energy
        or 0.0
    )

    ram_energy = (
        ram_energy
        or 0.0
    )

    # Proxy token count equals image pixel/channel count, not LLM tokens.
    output_tokens = 1

    total_tokens = (
        input_tokens
        + output_tokens
    )

    joules_per_token = 0.0
    energy_per_token_kwh = 0.0
    watts_estimated = 0.0
    gpu_energy_pct = 0.0
    cpu_energy_pct = 0.0

    if (
        total_energy > 0
        and total_tokens > 0
    ):

        energy_per_token_kwh = round(
            total_energy
            / total_tokens,
            12,
        )

        joules_per_token = round(
            (
                total_energy
                * 3_600_000
            )
            / total_tokens,
            6,
        )

        if exec_time > 0:

            watts_estimated = round(
                (
                    total_energy
                    * 3_600_000
                )
                / exec_time,
                4,
            )

        gpu_energy_pct = round(
            (
                gpu_energy
                / total_energy
            )
            * 100,
            2,
        )

        cpu_energy_pct = round(
            (
                cpu_energy
                / total_energy
            )
            * 100,
            2,
        )

    correct = (
        int(prediction)
        == int(true_label)
    )

    gpu_metrics = (
        gpu_metrics
        or {}
    )

    row = {
        # --- Identity ---
        "timestamp":
            time.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

        "unique_device_id":
            DEVICE_UUID,

        "device_short_id":
            DEVICE_SHORT,

        "pc_name":
            get_hostname(),

        "collection_mode":
            "automated_edge",

        # --- Sample ---
        "sample_index":
            sample_index,

        "sample_id":
            sample_index,

        "true_label":
            int(true_label),

        "prediction":
            int(prediction),

        "correct":
            correct,

        # --- Model identity ---
        "dataset":
            dataset_name,

        "model_type":
            model_name,

        "parameters":
            parameters,

        "model_flops":
            model_flops,

        "checkpoint_path":
            str(
                checkpoint_path
            ),

        # --- Prediction quality ---
        "confidence_score":
            confidence_score,

        "logit_margin":
            logit_margin,

        "entropy":
            entropy,

        # --- Timing ---
        "execution_time_sec":
            round(
                exec_time,
                10,
            ),

        # --- CodeCarbon energy ---
        "cpu_energy_kwh":
            cpu_energy,

        "gpu_energy_kwh":
            gpu_energy,

        "ram_energy_kwh":
            ram_energy,

        "total_energy_kwh":
            total_energy,

        "total_emissions_kg":
            emissions_value,

        "carbon_intensity_kgco2_kwh":
            carbon_intensity,

        "codecarbon_version":
            CODECARBON_VERSION,

        # --- Efficiency derived ---
        "input_tokens":
            input_tokens,

        "output_tokens":
            output_tokens,

        "total_tokens":
            total_tokens,

        "tokens_per_second":
            (
                round(
                    total_tokens
                    / exec_time,
                    4,
                )
                if exec_time > 0
                else None
            ),

        "joules_per_token":
            joules_per_token,

        "energy_per_token_kwh":
            energy_per_token_kwh,

        "watts_estimated":
            watts_estimated,

        "gpu_energy_pct_of_total":
            gpu_energy_pct,

        "cpu_energy_pct_of_total":
            cpu_energy_pct,

        # --- CPU hardware ---
        "cpu_model":
            CPU_MODEL_NAME,

        "cpu_architecture":
            CPU_ARCH,

        "cpu_core_count":
            CPU_CORE_COUNT,

        "cpu_thread_count":
            CPU_THREAD_COUNT,

        "cpu_core":
            CPU_CORE_COUNT,

        "cpu_thread":
            CPU_THREAD_COUNT,

        "cpu_tdp_w":
            CPU_TDP_W,

        "cpu_usage_pct":
            get_cpu_usage(),

        "cpu_clock_mhz":
            get_cpu_freq(),

        "cpu_temp_c":
            get_cpu_temp(),

        "cpu_power_draw_w":
            get_cpu_power_draw_w(),

        "cpu_cores_used":
            get_cpu_cores_used(),

        # --- GPU hardware ---
        "gpu_model":
            get_gpu_name(),

        "gpu_core":
            GPU_CORE_COUNT,

        "gpu_thread":
            GPU_THREAD_COUNT,

        "gpu_driver_version":
            GPU_STATIC[
                "gpu_driver_version"
            ],

        "gpu_compute_capability":
            GPU_STATIC[
                "gpu_compute_capability"
            ],

        "gpu_power_limit_w":
            GPU_STATIC[
                "gpu_power_limit_w"
            ],

        "gpu_memory_total_mb":
            GPU_STATIC[
                "gpu_memory_total_mb"
            ],

        "gpu_power_draw_w":
            gpu_metrics.get(
                "gpu_power_draw_w"
            ),

        "gpu_utilization_pct":
            gpu_metrics.get(
                "gpu_utilization_pct"
            ),

        "gpu_temp_c":
            gpu_metrics.get(
                "gpu_temp_c"
            ),

        "gpu_memory_used_mb":
            gpu_metrics.get(
                "gpu_memory_used_mb"
            ),

        "gpu_sm_clock_mhz":
            gpu_metrics.get(
                "gpu_sm_clock_mhz"
            ),

        "gpu_memory_clock_mhz":
            gpu_metrics.get(
                "gpu_memory_clock_mhz"
            ),

        "cuda_driver_version":
            CUDA_DRIVER_VERSION,

        "cuda_available":
            torch.cuda.is_available(),

        "device_type":
            str(
                DEVICE
            ),

        # --- RAM / memory ---
        "ram_usage_pct":
            psutil
            .virtual_memory()
            .percent,

        "memory_footprint_mb":
            get_memory_footprint_mb(),

        "system_ram_total_gb":
            SYSTEM_RAM_TOTAL_GB,

        # --- Environment ---
        "os_name":
            OS_NAME,

        "os_version":
            OS_VERSION,

        "os_architecture":
            OS_ARCHITECTURE,

        "os_full_name":
            OS_FULL_NAME,

        "python_version":
            PYTHON_VERSION,

        "torch_version":
            TORCH_VERSION,

        # --- Final model metrics ---
        "model_accuracy":
            None,

        "model_precision_weighted":
            None,

        "model_recall_weighted":
            None,

        "model_f1_weighted":
            None,

        # --- Context ---
        "quantum_computing":
            False,

        "model_under_attack":
            0,

        # --- Quantum-only placeholders ---
        "source_qubits":
            None,

        "n_qubits":
            None,

        "fidelity":
            None,

        "pennylane_device":
            None,

        "pennylane_version":
            None,
    }

    # Hard assertion: exact schema/order.
    assert (
        list(row.keys())
        == REFERENCE_COLUMNS
    ), (
        "Telemetry schema does not "
        "match reference columns."
    )

    return row


# ============================================================
# Saved model reconstruction (no pretrained downloads, no fit)
# ============================================================
def make_resnet(blocks=(3, 4, 6, 3)):
    model = tvm.resnet50(weights=None, num_classes=10).eval()
    for i, count in enumerate(blocks, 1):
        name = f"layer{i}"
        setattr(model, name, nn.Sequential(*list(getattr(model, name).children())[:count]))
    return model


class PaddedMimic(nn.Module):
    def __init__(self, target_latency_s, extra_mb):
        super().__init__()
        self.inner = make_resnet((2, 3, 5, 2))
        self.register_buffer("ballast", torch.ones(int(extra_mb * 262144), dtype=torch.float32), persistent=False)
        self.target = float(target_latency_s)

    def forward(self, x):
        start = time.perf_counter()
        output = self.inner(x)
        time.sleep(max(0.0, self.target - (time.perf_counter() - start)))
        return output


def checkpoint_file(name):
    path = MODEL_ROOT / f"{name}.pth"
    if name == "genuine_resnet50_mnist" and not path.exists():
        path = MODEL_ROOT / "genuine_resnet50.pth"
    return path


def load_saved_model(name):
    path = checkpoint_file(name)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    allowed_names = {name}
    if name == "genuine_resnet50_mnist":
        allowed_names.add("genuine_resnet50")
    if checkpoint.get("model_name") not in allowed_names:
        raise ValueError(f"Wrong checkpoint identity: {path}")
    resolution = int(checkpoint["input_resolution"])
    if resolution != (160 if name == "N5_res160" else 224):
        raise ValueError(f"Unexpected resolution: {resolution}")
    cfg = checkpoint.get("configuration", {})
    state = checkpoint["model_state_dict"]
    if name == "N1_modified_resnet50":
        model = make_resnet((3, 4, 6, 2))
    elif name == "N2_reduced_resnet50":
        model = make_resnet((2, 3, 5, 2))
    elif name == "N7_padded_mimic":
        model = PaddedMimic(cfg["target_latency_s"], cfg["extra_mb"])
    elif name == "N3_int8_full":
        from torchvision.models.quantization import resnet50 as qresnet50
        backend = cfg.get("quantization_backend", "fbgemm")
        if backend not in torch.backends.quantized.supported_engines:
            raise RuntimeError(f"Unsupported saved quantization backend: {backend}")
        torch.backends.quantized.engine = backend
        model = qresnet50(weights=None, quantize=False, num_classes=10).eval()
        model.fuse_model()
        model.qconfig = torch.ao.quantization.get_default_qconfig(backend)
        torch.ao.quantization.prepare(model, inplace=True)
        # No calibration or training here: packed weights and scales are restored below.
        torch.ao.quantization.convert(model, inplace=True)
    else:
        model = make_resnet()
        if name == "N3_int8_dynamic":
            backend = cfg.get("quantization_backend", torch.backends.quantized.engine)
            if backend not in torch.backends.quantized.supported_engines or backend == "none":
                raise RuntimeError(f"Unsupported quantization backend: {backend}")
            torch.backends.quantized.engine = backend
            model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    model.load_state_dict(state, strict=True)
    # Count conceptual weights, including packed quantized weights.
    parameters = sum(p.numel() for p in model.parameters())
    if name.startswith("N3"):
        for module in model.modules():
            if isinstance(module, (torch.ao.nn.quantized.Conv2d, torch.ao.nn.quantized.Linear)):
                parameters += module.weight().numel()
                bias = module.bias()
                if bias is not None:
                    parameters += bias.numel()
    del state, checkpoint
    gc.collect()
    return model.cpu().eval(), resolution, parameters, path


def load_dataset(name):
    if name == "ImageNet":
        # Official validation set, devkit and torchvision metadata required.
        return datasets.ImageNet(str(IMAGENET_ROOT), split="val", transform=None)
    return DATASET_CLASSES[name](root=str(DATA_ROOT), train=False, download=True, transform=None)


def make_transform(resolution):
    # Common ImageNet normalization; identical preprocessing across variants except N5 size.
    return transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


@torch.inference_mode()
def forward_model(model, x):
    logits = model(x)
    if logits.shape != (1, 10):
        raise ValueError(f"Expected 10 MNIST logits, got {tuple(logits.shape)}")
    return int(logits.argmax(dim=1).item()), logits


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_csv(df, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temp, index=False)
    temp.replace(path)


def finalize(rows, path, dataset_name):
    df = pd.DataFrame(rows).reindex(columns=REFERENCE_COLUMNS)
    df = df.sort_values("sample_index").reset_index(drop=True)
    metric_cols = ["model_accuracy", "model_precision_weighted", "model_recall_weighted", "model_f1_weighted"]
    if dataset_name == "MNIST":
        true = df.true_label.astype(int)
        pred = df.prediction.astype(int)
        metrics = [accuracy_score(true, pred),
                   precision_score(true, pred, average="weighted", zero_division=0),
                   recall_score(true, pred, average="weighted", zero_division=0),
                   f1_score(true, pred, average="weighted", zero_division=0)]
        for col, val in zip(metric_cols, metrics):
            df[col] = val
    else:
        # Dataset-native true_label is retained, but comparing to ImageNet indices is invalid.
        df["correct"] = None
        for col in metric_cols:
            df[col] = None
    atomic_csv(df, path)
    print(f"Saved {len(df)} rows x {len(df.columns)} columns: {path.resolve()}")
    return df


def worker(name, dataset_name):
    torch.manual_seed(SEED)
    random.seed(SEED)
    dataset = load_dataset(dataset_name)
    limit = min(NUM_TEST_SAMPLES, len(dataset))
    if not limit:
        raise ValueError("Empty dataset")
    checkpoint_path = checkpoint_file(name)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    output_path = DEVICE_LOG_DIR / f"{name}_{dataset_name.lower()}_test_telemetry.csv"
    manifest_path = output_path.with_suffix(".json")
    manifest = {"checkpoint_sha256": file_sha256(checkpoint_path), "dataset": dataset_name,
                "model": name, "cpu_threads": CPU_THREADS, "interop_threads": torch.get_num_interop_threads(), "warmups": WARMUP_RUNS,
                "seed": SEED, "torch_version": str(torch.__version__), "device_id": DEVICE_UUID,
                "schema_version": "mnist_resnet50_notebook_v1", "codecarbon_version": CODECARBON_VERSION,
                "preprocessing": "RGB square resize and ImageNet normalization"}
    rows = []
    if output_path.exists():
        if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f"Existing CSV has different or missing run metadata: {output_path}. Move it before rerunning.")
        old = pd.read_csv(output_path)
        if list(old.columns) != REFERENCE_COLUMNS:
            raise ValueError("Existing CSV schema differs")
        if not old["model_type"].eq(name).all() or not old["dataset"].eq(dataset_name).all():
            raise ValueError("Existing CSV has different model/dataset")
        old = old.drop_duplicates("sample_index", keep="first")
        if (old.sample_index < 0).any() or (old.sample_index >= len(dataset)).any():
            raise ValueError("Existing CSV contains invalid sample indices")
        # Keep already collected rows, even if the requested limit decreases.
        rows = old.to_dict("records")
    completed = {int(r["sample_index"]) for r in rows}
    if all(i in completed for i in range(limit)):
        print(f"[SKIP] {name}/{dataset_name}: requested samples already collected")
        finalize(rows, output_path, dataset_name)
        return
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    model, resolution, parameters, checkpoint_path = load_saved_model(name)
    transform = make_transform(resolution)
    for i in range(WARMUP_RUNS):
        image, _ = dataset[i % limit]
        forward_model(model, transform(image.convert("RGB")).unsqueeze(0))
    gc.collect()
    for i in tqdm(range(limit), desc=f"{name} | {dataset_name}", unit="sample"):
        if i in completed:
            continue
        image, true_label = dataset[i]
        x = transform(image.convert("RGB")).unsqueeze(0)
        # Reset CPU percentage sampling prior to timed inference (system-wide counters).
        psutil.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None, percpu=True)
        ((prediction, logits), elapsed, cpu_e, gpu_e, ram_e, total_e,
         emissions, intensity, gpu_metrics) = run_with_energy_tracking(
            forward_model, model, x,
            project_name=f"{name}_{dataset_name}_test",
            codecarbon_filename=f"codecarbon_{name}_{dataset_name.lower()}.csv")
        row = build_row(model_name=name, prediction=prediction, exec_time=elapsed,
                        parameters=parameters, true_label=int(true_label), sample_index=i,
                        logits=logits, cpu_energy=cpu_e, gpu_energy=gpu_e, ram_energy=ram_e,
                        total_energy=total_e, emissions_value=emissions, carbon_intensity=intensity,
                        gpu_metrics=gpu_metrics, model_flops=None, dataset_name=dataset_name,
                        checkpoint_path=checkpoint_path, input_tokens=int(x.numel()))
        # These are image element counts, not true language-model tokens.
        # Model identity is ground-truth metadata, not an input to a verifier.
        if dataset_name != "MNIST":
            row["correct"] = None
        if not CODECARBON_AVAILABLE:
            for c in ("cpu_energy_kwh", "gpu_energy_kwh", "ram_energy_kwh", "total_energy_kwh",
                      "total_emissions_kg", "carbon_intensity_kgco2_kwh", "joules_per_token",
                      "energy_per_token_kwh", "watts_estimated", "gpu_energy_pct_of_total", "cpu_energy_pct_of_total"):
                row[c] = None
        row["model_under_attack"] = int(name != "genuine_resnet50_mnist")
        rows.append(row)
        completed.add(i)
        # Append each completed sample; finalization atomically backfills metrics.
        pd.DataFrame([row], columns=REFERENCE_COLUMNS).to_csv(output_path, mode="a", header=not output_path.exists(), index=False)
    finalize(rows, output_path, dataset_name)


def discover_available_models():
    """Select supported checkpoint files that actually exist; no training."""
    if not MODEL_ROOT.is_dir():
        raise FileNotFoundError(f"Model directory not found: {MODEL_ROOT.resolve()}")
    available = [name for name in MODEL_NAMES if checkpoint_file(name).is_file()]
    print(f"Model directory: {MODEL_ROOT.resolve()}")
    print(f"Available supported models: {len(available)} / {len(MODEL_NAMES)}")
    for name in available:
        print(f"[FOUND] {checkpoint_file(name).name}")
    known_files = {checkpoint_file(name).resolve() for name in available}
    unknown = [p.name for p in sorted(MODEL_ROOT.glob("*.pth")) if p.resolve() not in known_files]
    if unknown:
        print("Other checkpoints not selected (unsupported names or duplicate genuine alias):", unknown)
    return available


def main():
    available_models = discover_available_models()
    if not available_models:
        print("No supported checkpoints found. No inference performed.")
        return
    torch.set_num_threads(CPU_THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        print(f"Inter-op threads already initialized: {torch.get_num_interop_threads()}")
    print(f"Testing {len(available_models)} saved models; CPU; {len(REFERENCE_COLUMNS)} telemetry columns")
    print("Datasets:", DATASETS, "| samples per model/dataset:", NUM_TEST_SAMPLES)
    print("Output:", DEVICE_LOG_DIR.resolve(), flush=True)
    summaries = []
    failures = []
    for dataset_name in DATASETS:
        for name in available_models:
            print(f"\n{'='*72}\n{name} / {dataset_name}\n{'='*72}", flush=True)
            try:
                worker(name, dataset_name)
            except Exception as exc:
                print(f"FAILED {name}/{dataset_name}: {exc}")
                failures.append({"model": name, "dataset": dataset_name, "error": str(exc)})
                continue
            finally:
                gc.collect()
            path = DEVICE_LOG_DIR / f"{name}_{dataset_name.lower()}_test_telemetry.csv"
            df = pd.read_csv(path)
            summary = {"model": name, "dataset": dataset_name, "samples": len(df),
                       "mean_latency_sec": df.execution_time_sec.mean(),
                       "median_latency_sec": df.execution_time_sec.median(),
                       "mean_memory_footprint_mb": df.memory_footprint_mb.mean(),
                       "mean_total_energy_kwh": df.total_energy_kwh.mean(),
                       "accuracy": df.model_accuracy.iloc[0],
                       "precision_weighted": df.model_precision_weighted.iloc[0],
                       "recall_weighted": df.model_recall_weighted.iloc[0],
                       "f1_weighted": df.model_f1_weighted.iloc[0], "csv": str(path)}
            summaries.append(summary)
    if summaries:
        summary_path = DEVICE_LOG_DIR / "verification_models_summary.csv"
        atomic_csv(pd.DataFrame(summaries), summary_path)
        print(pd.DataFrame(summaries).to_string(index=False))
        print("Summary:", summary_path.resolve())
    if failures:
        atomic_csv(pd.DataFrame(failures), DEVICE_LOG_DIR / "verification_models_failures.csv")
        print("Failed runs:", failures)
        print("Some model tests failed. No training performed.")
    else:
        failure_path = DEVICE_LOG_DIR / "verification_models_failures.csv"
        if failure_path.exists():
            failure_path.unlink()
        print("All available model tests completed. No training performed.")


main()
