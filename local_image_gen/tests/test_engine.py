"""Tests du moteur, executables sans torch ni diffusers installes."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from local_image_gen.tests import stubs  # noqa: E402

stubs.install_fake_torch()
stubs.install_fake_pil()

from local_image_gen import config, engine  # noqa: E402


class SnapTests(unittest.TestCase):
    def test_arrondi_multiple_de_huit(self):
        self.assertEqual(engine._snap(1023), 1016)
        self.assertEqual(engine._snap(1024), 1024)

    def test_bornes(self):
        self.assertEqual(engine._snap(10), 128)
        self.assertEqual(engine._snap(99999), 2048)


class SeedTests(unittest.TestCase):
    def test_graine_fixe_reproductible(self):
        req = engine.GenerationRequest(prompt="x", seed=42, batch=3)
        self.assertEqual(req.resolved_seeds(), [42, 43, 44])

    def test_graine_negative_aleatoire(self):
        req = engine.GenerationRequest(prompt="x", seed=-1, batch=2)
        a, b = req.resolved_seeds(), req.resolved_seeds()
        self.assertEqual(len(a), 2)
        self.assertNotEqual(a, b)

    def test_batch_zero_donne_une_image(self):
        req = engine.GenerationRequest(prompt="x", seed=7, batch=0)
        self.assertEqual(req.resolved_seeds(), [7])


class FilterTests(unittest.TestCase):
    def test_les_garde_fous_sont_retires(self):
        pipe = stubs.FakePipe()
        removed = engine._strip_filters(pipe)
        self.assertIsNone(pipe.safety_checker)
        self.assertIsNone(pipe.watermark)
        self.assertFalse(pipe.requires_safety_checker)
        self.assertIn("safety_checker", removed)
        self.assertIn("watermark", removed)

    def test_idempotent(self):
        pipe = stubs.FakePipe(safety_checker=None, watermark=None)
        self.assertEqual(engine._strip_filters(pipe), [])


class KwargFilterTests(unittest.TestCase):
    def setUp(self):
        self.gen = engine.ImageGenerator(hardware=config.Hardware(device="cpu"))

    def test_parametres_inconnus_ecartes(self):
        # FLUX n'accepte ni negative_prompt ni clip_skip.
        self.gen.pipe = stubs.FakePipe(
            accepts=["prompt", "width", "height", "num_inference_steps", "guidance_scale", "generator"]
        )
        keep = self.gen._supported(["prompt", "negative_prompt", "clip_skip", "width"])
        self.assertEqual(keep, {"prompt", "width"})

    def test_parametres_connus_conserves(self):
        self.gen.pipe = stubs.FakePipe()
        keep = self.gen._supported(["prompt", "negative_prompt"])
        self.assertEqual(keep, {"prompt", "negative_prompt"})


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.gen = engine.ImageGenerator(
            hardware=config.Hardware(device="cpu"), output_dir=Path(self.tmp.name)
        )
        self.pipe = stubs.FakePipe()
        self.gen.pipe = self.pipe
        self.gen.model_spec = "fake/model"

    def tearDown(self):
        self.tmp.cleanup()

    def test_batch_produit_une_image_par_graine(self):
        req = engine.GenerationRequest(prompt="un phare", seed=5, batch=3, steps=12, guidance=7.0)
        result = self.gen.generate(req)

        self.assertEqual(len(result.images), 3)
        self.assertEqual(len(self.pipe.calls), 3)
        self.assertEqual([m["seed"] for m in result.metadata], [5, 6, 7])
        self.assertEqual(self.pipe.calls[0]["num_inference_steps"], 12)
        self.assertEqual(self.pipe.calls[0]["guidance_scale"], 7.0)

    def test_graine_transmise_au_generateur(self):
        self.gen.generate(engine.GenerationRequest(prompt="x", seed=99), save=False)
        self.assertEqual(self.pipe.calls[0]["generator"].seed, 99)

    def test_prompt_vide_refuse(self):
        with self.assertRaises(engine.GenerationError):
            self.gen.generate(engine.GenerationRequest(prompt="   "))

    def test_aucun_filtrage_du_prompt(self):
        # Le prompt est transmis mot pour mot, sans reecriture ni blocage.
        texte = "prompt arbitraire, aucun mot-cle n'est intercepte"
        self.gen.generate(engine.GenerationRequest(prompt=texte), save=False)
        self.assertEqual(self.pipe.calls[0]["prompt"], texte)

    def test_ecriture_disque_avec_metadonnees(self):
        result = self.gen.generate(engine.GenerationRequest(prompt="un phare", seed=1))
        self.assertEqual(len(result.paths), 1)
        self.assertTrue(result.paths[0].exists())
        texts = result.images[0].pnginfo.texts
        self.assertIn("un phare", texts["parameters"])
        self.assertIn("Seed: 1", texts["parameters"])

    def test_noms_de_fichiers_uniques(self):
        result = self.gen.generate(engine.GenerationRequest(prompt="x", seed=3, batch=2))
        self.assertEqual(len({p.name for p in result.paths}), 2)

    def test_dimensions_arrondies(self):
        self.gen.generate(engine.GenerationRequest(prompt="x", width=1023, height=511), save=False)
        self.assertEqual(self.pipe.calls[0]["width"], 1016)
        self.assertEqual(self.pipe.calls[0]["height"], 504)


class ResolveModelTests(unittest.TestCase):
    def test_preset_connu(self):
        target, preset = config.resolve_model("sdxl")
        self.assertIsNotNone(preset)
        self.assertEqual(preset.family, "sdxl")

    def test_depot_hf_inconnu_passe_tel_quel(self):
        target, preset = config.resolve_model("un/depot-perso")
        self.assertEqual(target, "un/depot-perso")
        self.assertIsNone(preset)

    def test_chemin_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            target, preset = config.resolve_model(tmp)
            self.assertEqual(target, tmp)
            self.assertIsNone(preset)

    def test_detection_fichier_unique(self):
        self.assertTrue(config.is_single_file("/a/b/modele.safetensors"))
        self.assertTrue(config.is_single_file("modele.ckpt"))
        self.assertFalse(config.is_single_file("/a/b/dossier"))


class LoraTests(unittest.TestCase):
    def setUp(self):
        self.gen = engine.ImageGenerator(hardware=config.Hardware(device="cpu"))
        self.gen.pipe = stubs.FakePipe()

    def test_chargement_et_poids(self):
        with tempfile.TemporaryDirectory() as tmp:
            lora = Path(tmp) / "style.safetensors"
            lora.write_bytes(b"0")
            names = self.gen.apply_loras([(str(lora), 0.7)])
            self.assertEqual(names, ["style"])
            self.assertEqual(self.gen.pipe.adapters, (["style"], [0.7]))

    def test_lora_absent_signale(self):
        with self.assertRaises(engine.GenerationError):
            self.gen.apply_loras([("introuvable.safetensors", 1.0)])

    def test_liste_vide_retire_tout(self):
        self.assertEqual(self.gen.apply_loras([]), [])
        self.assertEqual(self.gen.loaded_loras, [])


class HardwareTests(unittest.TestCase):
    def test_petite_vram_declenche_offload(self):
        self.assertTrue(config.Hardware(device="cuda", vram_gb=8).is_low_vram)
        self.assertFalse(config.Hardware(device="cuda", vram_gb=24).is_low_vram)
        self.assertFalse(config.Hardware(device="cpu").is_low_vram)

    def test_detection_avec_cuda(self):
        stubs.install_fake_torch(cuda_available=True)
        hw = config.detect_hardware()
        self.assertEqual(hw.device, "cuda")
        self.assertEqual(hw.dtype_name, "bfloat16")
        self.assertEqual(hw.vram_gb, 24.0)
        stubs.install_fake_torch(cuda_available=False)

    def test_repli_cpu(self):
        hw = config.detect_hardware()
        self.assertEqual(hw.device, "cpu")
        self.assertEqual(hw.dtype_name, "float32")


class CliTests(unittest.TestCase):
    def test_analyse_lora(self):
        from local_image_gen.cli import parse_lora

        self.assertEqual(parse_lora("a/b.safetensors:0.8"), ("a/b.safetensors", 0.8))
        self.assertEqual(parse_lora("a/b.safetensors"), ("a/b.safetensors", 1.0))
        self.assertEqual(parse_lora("C:/x/b.safetensors"), ("C:/x/b.safetensors", 1.0))

    def test_arguments_par_defaut(self):
        from local_image_gen.cli import build_parser

        args = build_parser().parse_args(["un chat"])
        self.assertEqual(args.prompt, "un chat")
        self.assertEqual(args.model, config.DEFAULT_PRESET)
        self.assertEqual(args.seed, -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
