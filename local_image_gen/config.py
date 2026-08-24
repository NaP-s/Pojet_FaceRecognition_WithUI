"""Presets modeles, detection materielle et reglages globaux.

Tout est resolu localement : aucun appel reseau n'est fait a l'inference.
Le telechargement des poids se fait une seule fois, explicitement, via
`download_models.py` ou le cache Hugging Face standard.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Emplacements
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("LIG_MODELS_DIR", ROOT / "models"))
LORAS_DIR = Path(os.environ.get("LIG_LORAS_DIR", ROOT / "loras"))
OUTPUT_DIR = Path(os.environ.get("LIG_OUTPUT_DIR", ROOT / "outputs"))


def ensure_dirs() -> None:
    for d in (MODELS_DIR, LORAS_DIR, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def force_offline() -> None:
    """Coupe toute sortie reseau des librairies HF pour la session courante."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["DIFFUSERS_NO_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


# --------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPreset:
    """Description d'un modele utilisable par le moteur."""

    key: str
    repo: str
    family: str  # sd15 | sdxl | sd3 | flux
    label: str
    default_size: tuple[int, int] = (1024, 1024)
    default_steps: int = 28
    default_guidance: float = 6.0
    notes: str = ""


PRESETS: dict[str, ModelPreset] = {
    "sd15": ModelPreset(
        key="sd15",
        repo="stable-diffusion-v1-5/stable-diffusion-v1-5",
        family="sd15",
        label="Stable Diffusion 1.5",
        default_size=(512, 512),
        default_steps=30,
        default_guidance=7.5,
        notes="Leger (~4 Go VRAM). Base de la majorite des fine-tunes communautaires.",
    ),
    "sdxl": ModelPreset(
        key="sdxl",
        repo="stabilityai/stable-diffusion-xl-base-1.0",
        family="sdxl",
        label="SDXL 1.0 base",
        default_size=(1024, 1024),
        default_steps=30,
        default_guidance=6.0,
        notes="~10 Go VRAM en fp16. Bon compromis qualite / ecosysteme LoRA.",
    ),
    "sdxl-turbo": ModelPreset(
        key="sdxl-turbo",
        repo="stabilityai/sdxl-turbo",
        family="sdxl",
        label="SDXL Turbo",
        default_size=(512, 512),
        default_steps=4,
        default_guidance=0.0,
        notes="1 a 4 pas, guidance 0. Ideal pour iterer vite sur un prompt.",
    ),
    "sd35-medium": ModelPreset(
        key="sd35-medium",
        repo="stabilityai/stable-diffusion-3.5-medium",
        family="sd3",
        label="Stable Diffusion 3.5 Medium",
        default_size=(1024, 1024),
        default_steps=28,
        default_guidance=4.5,
        notes="Depot sous licence a accepter une fois sur HF avant telechargement.",
    ),
    "flux-schnell": ModelPreset(
        key="flux-schnell",
        repo="black-forest-labs/FLUX.1-schnell",
        family="flux",
        label="FLUX.1 schnell (Apache 2.0)",
        default_size=(1024, 1024),
        default_steps=4,
        default_guidance=0.0,
        notes="~24 Go VRAM en bf16, moins avec offload CPU. 4 pas suffisent.",
    ),
}

DEFAULT_PRESET = "sdxl"


def resolve_model(spec: str) -> tuple[str, ModelPreset | None]:
    """Traduit une chaine utilisateur en (chemin_ou_repo, preset eventuel).

    Accepte : une cle de preset, un chemin vers un dossier diffusers, un
    fichier .safetensors / .ckpt unique, ou un identifiant de depot HF.
    """
    if spec in PRESETS:
        preset = PRESETS[spec]
        local = MODELS_DIR / spec
        if local.is_dir():
            return str(local), preset
        return preset.repo, preset

    path = Path(spec).expanduser()
    if path.exists():
        return str(path), None

    candidate = MODELS_DIR / spec
    if candidate.exists():
        return str(candidate), None

    return spec, None


def is_single_file(spec: str) -> bool:
    return spec.lower().endswith((".safetensors", ".ckpt"))


# --------------------------------------------------------------------------
# Materiel
# --------------------------------------------------------------------------


@dataclass
class Hardware:
    device: str = "cpu"
    dtype_name: str = "float32"
    vram_gb: float = 0.0
    details: dict = field(default_factory=dict)

    @property
    def is_low_vram(self) -> bool:
        return self.device == "cuda" and 0 < self.vram_gb < 10


def detect_hardware() -> Hardware:
    """Choisit device et dtype sans jamais lever si torch manque."""
    try:
        import torch
    except ImportError:
        return Hardware(details={"error": "torch non installe"})

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / (1024**3)
        bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        return Hardware(
            device="cuda",
            dtype_name="bfloat16" if bf16 else "float16",
            vram_gb=round(vram, 1),
            details={"name": props.name},
        )

    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return Hardware(device="mps", dtype_name="float16", details={"name": "Apple Silicon"})

    return Hardware(device="cpu", dtype_name="float32", details={"name": "CPU"})


def torch_dtype(name: str):
    import torch

    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]
