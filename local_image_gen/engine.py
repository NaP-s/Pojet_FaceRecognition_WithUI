"""Moteur de generation d'images local.

Principes :
  * les poids sont charges depuis le disque, rien ne sort de la machine ;
  * aucun filtre n'est applique, ni sur le prompt ni sur l'image produite
    (safety checker et watermarker sont retires apres chargement) ;
  * les parametres d'appel sont filtres sur la signature reelle du pipeline,
    ce qui permet de servir SD1.5, SDXL, SD3 et FLUX avec le meme code.
"""

from __future__ import annotations

import gc
import inspect
import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import config
from .config import Hardware, ModelPreset

log = logging.getLogger("local_image_gen")

# Ordonnanceurs exposes a l'utilisateur, resolus paresseusement pour ne pas
# imposer l'import de diffusers a ceux qui importent juste le module.
SCHEDULERS: dict[str, str] = {
    "default": "",
    "euler": "EulerDiscreteScheduler",
    "euler_a": "EulerAncestralDiscreteScheduler",
    "dpmpp_2m": "DPMSolverMultistepScheduler",
    "dpmpp_sde": "DPMSolverSDEScheduler",
    "ddim": "DDIMScheduler",
    "unipc": "UniPCMultistepScheduler",
    "lcm": "LCMScheduler",
}

MAX_SEED = 2**31 - 1


class GenerationError(RuntimeError):
    """Erreur fonctionnelle destinee a etre affichee telle quelle."""


@dataclass
class GenerationRequest:
    prompt: str
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    steps: int = 30
    guidance: float = 6.0
    seed: int = -1           # -1 => aleatoire
    batch: int = 1
    scheduler: str = "default"
    clip_skip: int = 0       # 0 => laisse le pipeline decider
    strength: float = 0.6    # img2img uniquement
    init_image: Any = None   # PIL.Image ou None

    def resolved_seeds(self) -> list[int]:
        import random

        if self.seed is None or self.seed < 0:
            base = random.randint(0, MAX_SEED)
        else:
            base = int(self.seed) % (MAX_SEED + 1)
        return [(base + i) % (MAX_SEED + 1) for i in range(max(1, self.batch))]


@dataclass
class GenerationResult:
    images: list = field(default_factory=list)
    paths: list[Path] = field(default_factory=list)
    metadata: list[dict] = field(default_factory=list)
    seconds: float = 0.0


def _snap(value: int, multiple: int = 8, lo: int = 128, hi: int = 2048) -> int:
    value = max(lo, min(hi, int(value)))
    return value - (value % multiple)


def _strip_filters(pipe) -> list[str]:
    """Retire les garde-fous integres au pipeline. Retourne ce qui a saute."""
    removed: list[str] = []

    if getattr(pipe, "safety_checker", None) is not None:
        pipe.safety_checker = None
        removed.append("safety_checker")
    if hasattr(pipe, "requires_safety_checker"):
        pipe.requires_safety_checker = False

    # SDXL embarque un watermarker invisible dans certaines versions.
    for attr in ("watermark", "watermarker"):
        if getattr(pipe, attr, None) is not None:
            setattr(pipe, attr, None)
            removed.append(attr)

    return removed


class ImageGenerator:
    """Charge un pipeline diffusers et produit des images."""

    def __init__(
        self,
        hardware: Hardware | None = None,
        offline: bool = False,
        output_dir: Path | None = None,
    ) -> None:
        if offline:
            config.force_offline()
        config.ensure_dirs()

        self.hardware = hardware or config.detect_hardware()
        self.output_dir = Path(output_dir) if output_dir else config.OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.pipe = None
        self.model_spec: str | None = None
        self.preset: ModelPreset | None = None
        self.loaded_loras: list[str] = []

    # ------------------------------------------------------------------
    # Chargement
    # ------------------------------------------------------------------

    def load(self, model: str = config.DEFAULT_PRESET, force: bool = False) -> str:
        """Charge (ou recharge) un modele. Retourne le chemin effectif."""
        target, preset = config.resolve_model(model)
        if self.pipe is not None and self.model_spec == target and not force:
            return target

        self.unload()

        try:
            import torch
            from diffusers import AutoPipelineForText2Image, StableDiffusionXLPipeline, StableDiffusionPipeline
        except ImportError as exc:  # pragma: no cover - depend de l'install
            raise GenerationError(
                "diffusers/torch ne sont pas installes. "
                "Lancez : pip install -r local_image_gen/requirements.txt"
            ) from exc

        dtype = config.torch_dtype(self.hardware.dtype_name)
        log.info("Chargement de %s (%s, %s)", target, self.hardware.device, self.hardware.dtype_name)

        if config.is_single_file(target):
            family = (preset.family if preset else "sdxl")
            cls = StableDiffusionPipeline if family == "sd15" else StableDiffusionXLPipeline
            pipe = cls.from_single_file(
                target,
                torch_dtype=dtype,
                safety_checker=None,
                use_safetensors=target.endswith(".safetensors"),
            )
        else:
            pipe = self._from_pretrained(AutoPipelineForText2Image, target, dtype)

        removed = _strip_filters(pipe)
        if removed:
            log.info("Filtres desactives : %s", ", ".join(removed))

        self._place_on_device(pipe)

        self.pipe = pipe
        self.model_spec = target
        self.preset = preset
        self.loaded_loras = []
        return target

    def _from_pretrained(self, auto_cls, target: str, dtype):
        """Essaie avec les kwargs de desactivation, retombe sans si refuses."""
        kwargs = dict(torch_dtype=dtype, use_safetensors=True)
        try:
            return auto_cls.from_pretrained(
                target, safety_checker=None, requires_safety_checker=False, **kwargs
            )
        except (TypeError, ValueError) as exc:
            log.debug("Chargement sans kwargs safety (%s)", exc)
            return auto_cls.from_pretrained(target, **kwargs)

    def _place_on_device(self, pipe) -> None:
        """Deplace le pipeline et active les economies memoire utiles."""
        hw = self.hardware

        if hw.device == "cuda" and hw.is_low_vram:
            # Garde les poids en RAM et ne monte sur GPU que le module actif.
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:  # pragma: no cover
                pipe.to("cuda")
        else:
            pipe.to(hw.device)

        for opt in ("enable_attention_slicing", "enable_vae_slicing", "enable_vae_tiling"):
            fn = getattr(pipe, opt, None)
            if callable(fn):
                try:
                    fn()
                except Exception as exc:  # pragma: no cover - best effort
                    log.debug("%s indisponible : %s", opt, exc)

        if hasattr(pipe, "set_progress_bar_config"):
            pipe.set_progress_bar_config(disable=None)

    def unload(self) -> None:
        if self.pipe is None:
            return
        self.pipe = None
        self.model_spec = None
        self.preset = None
        self.loaded_loras = []
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass

    # ------------------------------------------------------------------
    # LoRA
    # ------------------------------------------------------------------

    def apply_loras(self, entries: Sequence[tuple[str, float]]) -> list[str]:
        """Charge des LoRA (chemin, poids). Une liste vide les retire toutes."""
        if self.pipe is None:
            raise GenerationError("Aucun modele charge.")

        if hasattr(self.pipe, "unload_lora_weights"):
            try:
                self.pipe.unload_lora_weights()
            except Exception as exc:  # pragma: no cover
                log.debug("unload_lora_weights : %s", exc)
        self.loaded_loras = []

        names: list[str] = []
        scales: list[float] = []
        for raw_path, scale in entries:
            path = Path(raw_path).expanduser()
            if not path.exists():
                path = config.LORAS_DIR / raw_path
            if not path.exists():
                raise GenerationError(f"LoRA introuvable : {raw_path}")
            adapter = path.stem.replace(".", "_")
            self.pipe.load_lora_weights(str(path.parent), weight_name=path.name, adapter_name=adapter)
            names.append(adapter)
            scales.append(float(scale))

        if names and hasattr(self.pipe, "set_adapters"):
            self.pipe.set_adapters(names, adapter_weights=scales)

        self.loaded_loras = names
        return names

    # ------------------------------------------------------------------
    # Ordonnanceur
    # ------------------------------------------------------------------

    def set_scheduler(self, name: str) -> str:
        if self.pipe is None:
            raise GenerationError("Aucun modele charge.")
        cls_name = SCHEDULERS.get(name, "")
        if not cls_name:
            return "default"
        import diffusers

        cls = getattr(diffusers, cls_name, None)
        if cls is None:
            raise GenerationError(f"Ordonnanceur inconnu : {name}")
        self.pipe.scheduler = cls.from_config(self.pipe.scheduler.config)
        return name

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _supported(self, keys: Iterable[str]) -> set[str]:
        """Intersecte les kwargs voulus avec ceux acceptes par le pipeline."""
        try:
            params = inspect.signature(self.pipe.__call__).parameters
        except (TypeError, ValueError):  # pragma: no cover
            return set(keys)
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return set(keys)
        return {k for k in keys if k in params}

    def generate(self, req: GenerationRequest, save: bool = True) -> GenerationResult:
        if self.pipe is None:
            self.load()
        if not req.prompt.strip():
            raise GenerationError("Le prompt est vide.")

        import time

        import torch

        if req.scheduler and req.scheduler != "default":
            self.set_scheduler(req.scheduler)

        width, height = _snap(req.width), _snap(req.height)
        seeds = req.resolved_seeds()
        started = time.time()

        wanted: dict[str, Any] = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt or None,
            "width": width,
            "height": height,
            "num_inference_steps": max(1, int(req.steps)),
            "guidance_scale": float(req.guidance),
        }
        if req.clip_skip and req.clip_skip > 0:
            wanted["clip_skip"] = int(req.clip_skip)
        if req.init_image is not None:
            wanted["image"] = req.init_image
            wanted["strength"] = float(req.strength)
            wanted.pop("width", None)
            wanted.pop("height", None)

        allowed = self._supported(wanted.keys())
        dropped = sorted(set(wanted) - allowed)
        if dropped:
            log.info("Parametres ignores par ce modele : %s", ", ".join(dropped))
        call_kwargs = {k: v for k, v in wanted.items() if k in allowed and v is not None}

        result = GenerationResult()
        gen_device = "cpu" if self.hardware.device == "mps" else self.hardware.device

        for seed in seeds:
            generator = torch.Generator(device=gen_device).manual_seed(seed)
            out = self.pipe(generator=generator, **call_kwargs)
            image = out.images[0]

            meta = {
                "prompt": req.prompt,
                "negative_prompt": req.negative_prompt,
                "model": self.model_spec,
                "seed": seed,
                "steps": call_kwargs.get("num_inference_steps"),
                "guidance": call_kwargs.get("guidance_scale"),
                "size": f"{image.width}x{image.height}",
                "scheduler": req.scheduler,
                "loras": self.loaded_loras,
                "created": datetime.now().isoformat(timespec="seconds"),
            }
            result.images.append(image)
            result.metadata.append(meta)
            if save:
                result.paths.append(self.save_image(image, meta))

        result.seconds = round(time.time() - started, 2)
        return result

    # ------------------------------------------------------------------
    # Sortie disque
    # ------------------------------------------------------------------

    def save_image(self, image, meta: dict) -> Path:
        """Ecrit le PNG avec ses parametres embarques (rejouable a l'identique)."""
        from PIL import PngImagePlugin

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = self.output_dir / f"{stamp}_{meta.get('seed', 0)}.png"
        i = 1
        while path.exists():
            path = self.output_dir / f"{stamp}_{meta.get('seed', 0)}_{i}.png"
            i += 1

        info = PngImagePlugin.PngInfo()
        info.add_text("parameters", _as_a1111_block(meta))
        info.add_text("local_image_gen", json.dumps(meta, ensure_ascii=False))
        image.save(path, pnginfo=info)
        return path


def _as_a1111_block(meta: dict) -> str:
    """Metadonnees au format lisible par les visionneuses habituelles."""
    lines = [meta.get("prompt", "")]
    if meta.get("negative_prompt"):
        lines.append(f"Negative prompt: {meta['negative_prompt']}")
    lines.append(
        ", ".join(
            [
                f"Steps: {meta.get('steps')}",
                f"CFG scale: {meta.get('guidance')}",
                f"Seed: {meta.get('seed')}",
                f"Size: {meta.get('size')}",
                f"Model: {meta.get('model')}",
            ]
        )
    )
    return "\n".join(lines)


def request_from_dict(data: dict) -> GenerationRequest:
    fields = {f for f in GenerationRequest.__dataclass_fields__}
    return GenerationRequest(**{k: v for k, v in data.items() if k in fields})


def request_to_dict(req: GenerationRequest) -> dict:
    data = asdict(req)
    data.pop("init_image", None)
    return data
