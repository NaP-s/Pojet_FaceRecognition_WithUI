"""Telechargement explicite des poids, a faire une seule fois.

    python -m local_image_gen.download_models sdxl

Une fois les poids dans `models/`, tout le reste peut tourner avec --offline.
"""

from __future__ import annotations

import argparse
import sys

from . import config


def download(key: str, revision: str | None = None) -> int:
    preset = config.PRESETS.get(key)
    if preset is None:
        print(f"Preset inconnu : {key}. Presets : {', '.join(config.PRESETS)}", file=sys.stderr)
        return 1

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub manquant : pip install -r local_image_gen/requirements.txt", file=sys.stderr)
        return 1

    config.ensure_dirs()
    target = config.MODELS_DIR / key
    print(f"Telechargement de {preset.repo} vers {target}")
    if preset.notes:
        print(f"Note : {preset.notes}")

    try:
        snapshot_download(
            repo_id=preset.repo,
            revision=revision,
            local_dir=str(target),
            allow_patterns=[
                "*.json", "*.txt", "*.model",
                "*.safetensors", "*.bin",
            ],
            ignore_patterns=["*.onnx", "*.msgpack", "*.h5", "*.pth", "*nonema*"],
        )
    except Exception as exc:
        print(f"Echec : {exc}", file=sys.stderr)
        print(
            "Depot sous licence a accepter ? Connectez-vous avec "
            "`huggingface-cli login` apres avoir accepte les conditions sur le site.",
            file=sys.stderr,
        )
        return 1

    print(f"Termine. Utilisation : --model {key} --offline")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recupere les poids d'un preset.")
    parser.add_argument("model", nargs="*", help="Cles de presets a telecharger.")
    parser.add_argument("--revision", help="Revision / branche du depot.")
    parser.add_argument("--list", action="store_true", help="Liste les presets.")
    args = parser.parse_args(argv)

    if args.list or not args.model:
        for key, preset in config.PRESETS.items():
            local = "[local]" if (config.MODELS_DIR / key).is_dir() else "[distant]"
            print(f"{key:<14} {local:<10} {preset.repo}")
        return 0

    return max(download(key, args.revision) for key in args.model)


if __name__ == "__main__":
    raise SystemExit(main())
