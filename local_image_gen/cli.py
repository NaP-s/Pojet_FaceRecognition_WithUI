"""Interface en ligne de commande.

    python -m local_image_gen.cli "un chat en armure" --model sdxl --steps 30
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import config
from .engine import GenerationError, GenerationRequest, ImageGenerator, SCHEDULERS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="local_image_gen",
        description="Generation d'images en local, sans filtrage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("prompt", nargs="?", help="Description de l'image a produire.")
    p.add_argument("-n", "--negative", default="", help="Prompt negatif.")
    p.add_argument(
        "-m",
        "--model",
        default=config.DEFAULT_PRESET,
        help="Cle de preset, dossier diffusers, fichier .safetensors ou depot HF.",
    )
    p.add_argument("--width", type=int, default=0, help="Largeur (0 = valeur du preset).")
    p.add_argument("--height", type=int, default=0, help="Hauteur (0 = valeur du preset).")
    p.add_argument("--steps", type=int, default=0, help="Pas de debruitage (0 = preset).")
    p.add_argument("--guidance", type=float, default=-1.0, help="CFG scale (-1 = preset).")
    p.add_argument("--seed", type=int, default=-1, help="Graine (-1 = aleatoire).")
    p.add_argument("--batch", type=int, default=1, help="Nombre d'images.")
    p.add_argument("--scheduler", choices=sorted(SCHEDULERS), default="default")
    p.add_argument("--clip-skip", type=int, default=0, help="0 = defaut du modele.")
    p.add_argument("--init", help="Image de depart (active le mode img2img).")
    p.add_argument("--strength", type=float, default=0.6, help="Force img2img (0-1).")
    p.add_argument(
        "--lora",
        action="append",
        default=[],
        metavar="CHEMIN[:POIDS]",
        help="LoRA a appliquer, repetable.",
    )
    p.add_argument("-o", "--out", help="Dossier de sortie.")
    p.add_argument("--offline", action="store_true", help="Interdit tout acces reseau.")
    p.add_argument("--list-models", action="store_true", help="Affiche les presets.")
    p.add_argument("--info", action="store_true", help="Affiche le materiel detecte.")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def parse_lora(spec: str) -> tuple[str, float]:
    """`chemin.safetensors:0.8` -> (chemin, 0.8). Poids par defaut : 1.0."""
    if ":" in spec:
        head, _, tail = spec.rpartition(":")
        try:
            return head, float(tail)
        except ValueError:
            return spec, 1.0
    return spec, 1.0


def print_models() -> None:
    print("Presets disponibles :\n")
    for key, preset in config.PRESETS.items():
        local = (config.MODELS_DIR / key).is_dir()
        mark = "[local]" if local else "[a telecharger]"
        print(f"  {key:<14} {mark:<16} {preset.label}")
        print(f"  {'':<14} {preset.repo}")
        if preset.notes:
            print(f"  {'':<14} {preset.notes}")
        print()
    print("Vous pouvez aussi passer un chemin : --model ./models/mon_checkpoint.safetensors")


def print_info() -> None:
    hw = config.detect_hardware()
    print(f"Device        : {hw.device}")
    print(f"Precision     : {hw.dtype_name}")
    if hw.vram_gb:
        print(f"VRAM          : {hw.vram_gb} Go")
    if hw.details:
        print(f"Details       : {hw.details}")
    print(f"Modeles       : {config.MODELS_DIR}")
    print(f"LoRA          : {config.LORAS_DIR}")
    print(f"Sorties       : {config.OUTPUT_DIR}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    if args.list_models:
        print_models()
        return 0
    if args.info:
        print_info()
        return 0
    if not args.prompt:
        build_parser().print_help()
        return 2

    gen = ImageGenerator(offline=args.offline, output_dir=Path(args.out) if args.out else None)

    try:
        gen.load(args.model)
        preset = gen.preset

        width = args.width or (preset.default_size[0] if preset else 1024)
        height = args.height or (preset.default_size[1] if preset else 1024)
        steps = args.steps or (preset.default_steps if preset else 30)
        guidance = args.guidance if args.guidance >= 0 else (preset.default_guidance if preset else 6.0)

        if args.lora:
            applied = gen.apply_loras([parse_lora(s) for s in args.lora])
            print(f"LoRA actives : {', '.join(applied)}")

        init_image = None
        if args.init:
            from PIL import Image

            init_image = Image.open(args.init).convert("RGB")

        req = GenerationRequest(
            prompt=args.prompt,
            negative_prompt=args.negative,
            width=width,
            height=height,
            steps=steps,
            guidance=guidance,
            seed=args.seed,
            batch=args.batch,
            scheduler=args.scheduler,
            clip_skip=args.clip_skip,
            strength=args.strength,
            init_image=init_image,
        )
        result = gen.generate(req)
    except GenerationError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrompu.", file=sys.stderr)
        return 130

    print(f"\n{len(result.paths)} image(s) en {result.seconds}s :")
    for path, meta in zip(result.paths, result.metadata):
        print(f"  {path}  (seed {meta['seed']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
