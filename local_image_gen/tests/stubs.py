"""Faux torch / PIL pour tester le moteur sans installer les dependances."""

from __future__ import annotations

import sys
import types


class FakeGenerator:
    def __init__(self, device="cpu"):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


def install_fake_torch(cuda_available: bool = False) -> types.ModuleType:
    torch = types.ModuleType("torch")
    torch.float16 = "float16"
    torch.bfloat16 = "bfloat16"
    torch.float32 = "float32"
    torch.Generator = FakeGenerator

    cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        empty_cache=lambda: None,
        is_bf16_supported=lambda: True,
        get_device_properties=lambda i: types.SimpleNamespace(
            name="FakeGPU", total_memory=24 * 1024**3
        ),
    )
    torch.cuda = cuda
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    sys.modules["torch"] = torch
    return torch


class FakePngInfo:
    def __init__(self):
        self.texts = {}

    def add_text(self, key, value):
        self.texts[key] = value


class FakeImage:
    def __init__(self, width=1024, height=1024):
        self.width = width
        self.height = height
        self.saved_to = None
        self.pnginfo = None

    def save(self, path, pnginfo=None):
        self.saved_to = path
        self.pnginfo = pnginfo
        with open(path, "wb") as fh:
            fh.write(b"\x89PNG\r\n")


def install_fake_pil() -> None:
    pil = types.ModuleType("PIL")
    png = types.ModuleType("PIL.PngImagePlugin")
    png.PngInfo = FakePngInfo
    pil.PngImagePlugin = png
    sys.modules["PIL"] = pil
    sys.modules["PIL.PngImagePlugin"] = png


class FakePipe:
    """Pipeline minimal : memorise les kwargs recus et rend une image.

    `__call__` recoit une vraie signature nommee, car le moteur filtre les
    parametres en inspectant celle du pipeline.
    """

    DEFAULT_ACCEPTS = (
        "prompt", "negative_prompt", "width", "height",
        "num_inference_steps", "guidance_scale", "generator",
    )

    def __init__(self, accepts=None, safety_checker="filtre", watermark="wm"):
        self.calls = []
        self.safety_checker = safety_checker
        self.requires_safety_checker = True
        self.watermark = watermark
        self.device = None
        self.enabled = []
        self.adapters = None
        self.loras = []
        self.scheduler = types.SimpleNamespace(config={})
        self._accepts = tuple(accepts) if accepts is not None else self.DEFAULT_ACCEPTS
        self.__call__ = _make_call(self, self._accepts)

    def __call__(self, **kwargs):  # utilise quand on appelle pipe(...)
        return self._invoke(**kwargs)

    def _invoke(self, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(images=[FakeImage()])

    def to(self, device):
        self.device = device
        return self

    def enable_attention_slicing(self):
        self.enabled.append("attention_slicing")

    def enable_vae_slicing(self):
        self.enabled.append("vae_slicing")

    def set_progress_bar_config(self, **kwargs):
        pass

    def unload_lora_weights(self):
        self.loras = []

    def load_lora_weights(self, directory, weight_name=None, adapter_name=None):
        self.loras.append((directory, weight_name, adapter_name))

    def set_adapters(self, names, adapter_weights=None):
        self.adapters = (list(names), list(adapter_weights or []))


def _make_call(pipe, accepts):
    """Cree une fonction dont la signature nomme exactement `accepts`."""
    params = ", ".join(f"{name}=None" for name in accepts)
    src = (
        f"def __call__({params}):\n"
        f"    return _invoke({{{', '.join(repr(n) + ': ' + n for n in accepts)}}})\n"
    )
    scope = {"_invoke": lambda kw: pipe._invoke(**{k: v for k, v in kw.items() if v is not None})}
    exec(src, scope)
    return scope["__call__"]
