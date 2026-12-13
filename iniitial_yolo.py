import time, torch, torch.nn as nn, torchvision.models as tvm
import torch.nn.utils.prune as prune

def genuine():                       # the claimed model
    return tvm.resnet50(weights="IMAGENET1K_V2").eval(), 224

def n1_other_family():
    return tvm.mobilenet_v2(weights="IMAGENET1K_V2").eval(), 224

def n2_smaller():
    return tvm.resnet18(weights="IMAGENET1K_V1").eval(), 224

def n3_int8():                       # dynamic quantization of Linear layers
    m = tvm.resnet50(weights="IMAGENET1K_V2").eval()
    return torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8), 224

def n3_int8_full():                  # full static INT8, convolutions included (bigger telemetry change)
    from torchvision.models.quantization import resnet50 as qresnet50
    return qresnet50(weights="IMAGENET1K_FBGEMM_V1", quantize=True).eval(), 224

def n4_pruned(amount=0.5):
    m = tvm.resnet50(weights="IMAGENET1K_V2").eval()
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d):
            prune.l1_unstructured(mod, "weight", amount=amount)
            prune.remove(mod, "weight")
    return m, 224

def n5_low_res():
    return tvm.resnet50(weights="IMAGENET1K_V2").eval(), 160

def n6_other_weights():
    return tvm.resnet50(weights=None).eval(), 224   # same architecture, random weights

class PaddedMimic(nn.Module):        # N7: cheap model disguised as ResNet-50
    def __init__(self, target_latency_s, extra_mb=80):
        super().__init__()
        self.inner = tvm.resnet18(weights="IMAGENET1K_V1").eval()
        self.ballast = torch.empty(extra_mb * 262144)  # ~extra_mb MB held in memory
        self.target = target_latency_s
    def forward(self, x):
        t0 = time.perf_counter(); y = self.inner(x)
        time.sleep(max(0.0, self.target - (time.perf_counter() - t0)))
        return y

IMPOSTORS = {
    "genuine_resnet50": genuine, "N1_mobilenetv2": n1_other_family,
    "N2_resnet18": n2_smaller, "N3_int8_dynamic": n3_int8, "N3_int8_full": n3_int8_full,
    "N4_pruned50": n4_pruned, "N5_res160": n5_low_res, "N6_random_w": n6_other_weights,
}