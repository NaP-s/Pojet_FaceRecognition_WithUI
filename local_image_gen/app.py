"""Interface web locale (Gradio).

    python -m local_image_gen.app

Le serveur n'ecoute que sur 127.0.0.1 et ne cree aucun tunnel public.
"""

from __future__ import annotations

import argparse
import logging
import random

from . import config
from .engine import GenerationError, GenerationRequest, ImageGenerator, SCHEDULERS, MAX_SEED

log = logging.getLogger("local_image_gen.app")

CSS = """
.gallery-out { min-height: 420px; }
footer { display: none !important; }
"""


def build_ui(gen: ImageGenerator):
    import gradio as gr

    hw = gen.hardware
    preset_keys = list(config.PRESETS)
    banner = f"Device **{hw.device}** · precision **{hw.dtype_name}**"
    if hw.vram_gb:
        banner += f" · **{hw.vram_gb} Go** VRAM"

    def do_load(model_spec: str, custom_path: str):
        target = custom_path.strip() or model_spec
        try:
            path = gen.load(target)
        except GenerationError as exc:
            return f"Echec : {exc}"
        except Exception as exc:  # pragma: no cover - remonte a l'UI
            return f"Echec : {exc}"
        return f"Charge : `{path}` (aucun filtre actif)"

    def do_generate(
        model_spec,
        custom_path,
        prompt,
        negative,
        width,
        height,
        steps,
        guidance,
        seed,
        batch,
        scheduler,
        clip_skip,
        lora_path,
        lora_scale,
        init_image,
        strength,
        progress=gr.Progress(track_tqdm=True),
    ):
        target = custom_path.strip() or model_spec
        try:
            gen.load(target)
            if lora_path and lora_path.strip():
                gen.apply_loras([(lora_path.strip(), float(lora_scale))])
            elif gen.loaded_loras:
                gen.apply_loras([])

            req = GenerationRequest(
                prompt=prompt,
                negative_prompt=negative,
                width=int(width),
                height=int(height),
                steps=int(steps),
                guidance=float(guidance),
                seed=int(seed),
                batch=int(batch),
                scheduler=scheduler,
                clip_skip=int(clip_skip),
                strength=float(strength),
                init_image=init_image,
            )
            result = gen.generate(req)
        except GenerationError as exc:
            return [], f"Erreur : {exc}"
        except Exception as exc:  # pragma: no cover
            log.exception("Generation impossible")
            return [], f"Erreur : {exc}"

        seeds = ", ".join(str(m["seed"]) for m in result.metadata)
        info = f"{len(result.images)} image(s) en {result.seconds}s · seeds : {seeds}"
        if result.paths:
            info += f"\n\nEnregistre dans `{result.paths[0].parent}`"
        return result.images, info

    def apply_preset(key: str):
        preset = config.PRESETS.get(key)
        if not preset:
            return gr.update(), gr.update(), gr.update(), gr.update()
        w, h = preset.default_size
        return (
            gr.update(value=w),
            gr.update(value=h),
            gr.update(value=preset.default_steps),
            gr.update(value=preset.default_guidance),
        )

    with gr.Blocks(title="Generateur d'images local", css=CSS) as ui:
        gr.Markdown(f"## Generateur d'images local\n{banner} · execution hors ligne, sans filtrage")

        with gr.Row():
            with gr.Column(scale=3):
                prompt = gr.Textbox(label="Prompt", lines=3, placeholder="Ce que vous voulez voir...")
                negative = gr.Textbox(
                    label="Prompt negatif",
                    lines=2,
                    value="lowres, blurry, watermark, text, extra fingers",
                )
                with gr.Row():
                    model_spec = gr.Dropdown(
                        preset_keys, value=config.DEFAULT_PRESET, label="Modele"
                    )
                    custom_path = gr.Textbox(
                        label="ou chemin / depot",
                        placeholder="./models/checkpoint.safetensors",
                    )
                with gr.Row():
                    load_btn = gr.Button("Charger le modele")
                    run_btn = gr.Button("Generer", variant="primary")
                status = gr.Markdown()

            with gr.Column(scale=4):
                gallery = gr.Gallery(label="Resultat", columns=2, height=460, elem_classes="gallery-out")
                info = gr.Markdown()

        with gr.Accordion("Parametres", open=True):
            with gr.Row():
                width = gr.Slider(256, 2048, value=1024, step=64, label="Largeur")
                height = gr.Slider(256, 2048, value=1024, step=64, label="Hauteur")
            with gr.Row():
                steps = gr.Slider(1, 100, value=30, step=1, label="Pas")
                guidance = gr.Slider(0.0, 20.0, value=6.0, step=0.1, label="Guidage (CFG)")
            with gr.Row():
                seed = gr.Number(value=-1, precision=0, label="Graine (-1 = aleatoire)")
                dice = gr.Button("Aleatoire", scale=0)
                batch = gr.Slider(1, 8, value=1, step=1, label="Images")
            with gr.Row():
                scheduler = gr.Dropdown(sorted(SCHEDULERS), value="default", label="Ordonnanceur")
                clip_skip = gr.Slider(0, 4, value=0, step=1, label="CLIP skip (0 = defaut)")

        with gr.Accordion("LoRA et img2img", open=False):
            with gr.Row():
                lora_path = gr.Textbox(label="LoRA (.safetensors)", placeholder="./loras/style.safetensors")
                lora_scale = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Poids LoRA")
            with gr.Row():
                init_image = gr.Image(label="Image de depart", type="pil")
                strength = gr.Slider(0.05, 1.0, value=0.6, step=0.05, label="Force de transformation")

        inputs = [
            model_spec, custom_path, prompt, negative, width, height, steps, guidance,
            seed, batch, scheduler, clip_skip, lora_path, lora_scale, init_image, strength,
        ]

        model_spec.change(apply_preset, model_spec, [width, height, steps, guidance])
        load_btn.click(do_load, [model_spec, custom_path], status)
        dice.click(lambda: random.randint(0, MAX_SEED), None, seed)
        run_btn.click(do_generate, inputs, [gallery, info])
        prompt.submit(do_generate, inputs, [gallery, info])

    return ui


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interface web du generateur local.")
    parser.add_argument("--host", default="127.0.0.1", help="Interface d'ecoute.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--offline", action="store_true", help="Interdit tout acces reseau.")
    parser.add_argument("--preload", help="Charge un modele au demarrage.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    gen = ImageGenerator(offline=args.offline)
    if args.preload:
        gen.load(args.preload)

    ui = build_ui(gen)
    ui.launch(server_name=args.host, server_port=args.port, share=False, inbrowser=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
