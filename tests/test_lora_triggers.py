import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import batch_web_server
import comfy_generation
from lora_triggers import dataset_trigger, library_trigger, sidecar


def captions(*values):
    return [{"caption": value} for value in values]


class LoraTriggerTests(unittest.TestCase):
    def test_dataset_requires_consistent_distinctive_tag(self):
        self.assertEqual(dataset_trigger(captions("AAD01, front view", "aad01，侧面")), "AAD01")
        self.assertEqual(dataset_trigger(captions("w3dg3ev, front view", "w3dg3ev, side view")), "w3dg3ev")
        self.assertEqual(dataset_trigger(captions("AAD01, front view", "JFLL04, back view")), "")
        self.assertEqual(dataset_trigger(captions("a car", "a car")), "")
        self.assertEqual(dataset_trigger(captions("AAD01", None)), "")

    def test_edit_and_explicit_blank_override_metadata_and_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "AAD01-car.safetensors"
            header = json.dumps({"__metadata__": {"ss_trigger_word": "embedded"}}).encode()
            model.write_bytes(len(header).to_bytes(8, "little") + header)
            with patch.object(comfy_generation, "MODEL_DIR", root):
                self.assertEqual(comfy_generation.list_loras()[0]["trigger"], "embedded")
                self.assertEqual(comfy_generation.update_lora_trigger(model.name, "  corrected  "), "corrected")
                self.assertEqual(comfy_generation.list_loras()[0]["trigger"], "corrected")
                self.assertEqual(comfy_generation.update_lora_trigger(model.name, "  "), "")
                self.assertEqual(comfy_generation.list_loras()[0]["trigger"], "")
                with self.assertRaises(ValueError):
                    comfy_generation.update_lora_trigger("..\\outside.safetensors", "wrong")
                with self.assertRaises(ValueError):
                    comfy_generation.update_lora_trigger(model.name, "bad\ntrigger")
            self.assertEqual(library_trigger(model), "")

    def test_export_publishes_weight_trigger_and_cover(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / "loras"
            library.mkdir()
            source = root / "source.safetensors"
            source.write_bytes(b"fixture weights")
            cover = root / "photo.png"
            cover.write_bytes(b"fixture image")
            target = library / "AAD01-car.safetensors"
            task = {"images": [{"caption": "AAD01, front view", "path": str(cover)}]}
            self.assertEqual(batch_web_server.export_lora_assets(source, target, task), "AAD01")
            self.assertEqual(target.read_bytes(), source.read_bytes())
            self.assertEqual(target.with_suffix(".png").read_bytes(), cover.read_bytes())
            with patch.object(comfy_generation, "MODEL_DIR", library):
                model, = comfy_generation.list_loras()
            self.assertEqual(model["trigger"], "AAD01")
            self.assertTrue(model["img"].startswith("/api/thumbnail?path="))
            self.assertFalse(target.with_suffix(".safetensors.part").exists())

    def test_complete_lora_assets_skips_fixed_and_fills_from_output_and_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            proj = root / "proj"
            out_run = proj / "output" / "2026-12-08_run"
            out_run.mkdir(parents=True)
            (out_run / "JAD01-demo.jpg").write_bytes(b"\xff\xd8\xff\xe0demo")
            (out_run / "JAD01-demo.lora.json").write_text('{"trigger": "JAD01"}', encoding="utf-8")

            ds_in = proj / "input" / "xiaomi_car"
            ds_in.mkdir(parents=True)
            (ds_in / "01.png").write_bytes(b"\x89PNG\r\n\x1a\nin_img")
            (ds_in / "01.txt").write_text("EVXM01, front view of a car\n", encoding="utf-8")

            loras = root / "comfy" / "models" / "loras"
            pool_dir = loras / "卡池" / "Flux1"
            fixed_dir = loras / "功能" / "Flux1"
            pool_dir.mkdir(parents=True)
            fixed_dir.mkdir(parents=True)

            m_out = pool_dir / "JAD01-demo.safetensors"
            m_out.write_bytes(b"w1")
            m_in = pool_dir / "xiaomi_car-zimage-base.safetensors"
            header = json.dumps({"__metadata__": {"ss_tag_frequency": json.dumps({"1_tags": {"EVXM01": 12}})}}).encode()
            m_in.write_bytes(len(header).to_bytes(8, "little") + header)
            m_ext = pool_dir / "external_unknown.safetensors"
            m_ext.write_bytes(b"w3")
            m_fixed = fixed_dir / "fast4step.safetensors"
            m_fixed.write_bytes(b"w4")

            with patch.object(comfy_generation, "MODEL_DIR", loras):
                res = comfy_generation.complete_lora_assets(proj, scope="pool")
                self.assertEqual(res["checked"], 3)
                self.assertEqual(res["triggers_added"], 2)
                self.assertEqual(res["covers_added"], 2)
                self.assertEqual(res["still_missing_trigger"], 1)
                self.assertEqual(res["still_missing_cover"], 1)
                self.assertTrue((pool_dir / "JAD01-demo.jpg").is_file())
                self.assertTrue(sidecar(m_out).is_file())
                self.assertEqual(library_trigger(m_in), "EVXM01")
                self.assertTrue((pool_dir / "xiaomi_car-zimage-base.png").is_file())
                self.assertFalse(sidecar(m_fixed).exists())

    def test_update_lora_cover_and_folder_path_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            loras = root / "models" / "loras"
            sub = loras / "卡池" / "Flux1"
            sub.mkdir(parents=True)
            m = sub / "JXM01-car.safetensors"
            m.write_bytes(b"weights")
            m.with_suffix(".jpg").write_bytes(b"\xff\xd8\xff\xe0old")

            png_bytes = b"\x89PNG\r\n\x1a\nnewcover"
            encoded = base64.b64encode(png_bytes).decode("ascii")
            with patch.object(comfy_generation, "MODEL_DIR", loras):
                img_url = comfy_generation.update_lora_cover(r"卡池\Flux1\JXM01-car.safetensors", encoded)
                self.assertIn("JXM01-car.png", img_url)
                self.assertTrue(m.with_suffix(".png").is_file())
                self.assertFalse(m.with_suffix(".jpg").exists())
                listed = comfy_generation.list_loras()
                self.assertTrue(listed[0]["img"].startswith("/api/thumbnail?path="))
                self.assertEqual(comfy_generation.lora_folder_path("卡池", "Flux1"), str(sub))
                self.assertEqual(comfy_generation.lora_folder_path("卡池", "Missing"), str((loras / "卡池").resolve()))
                with self.assertRaises(ValueError):
                    comfy_generation.lora_folder_path("..", "Flux1")

    def test_copy_trained_loras_to_comfy_requires_ready_and_routes_by_model_type(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            out_dir = root / "output"
            out_dir.mkdir()
            src_z = out_dir / "EVXM01-su7-zimage-base.safetensors"
            src_z.write_bytes(b"z-weights")
            src_z.with_suffix(".jpg").write_bytes(b"\xff\xd8\xff\xe0zimg")
            sidecar(src_z).write_text('{"trigger": "EVXM01"}', encoding="utf-8")

            loras = root / "comfy" / "models" / "loras"
            loras.mkdir(parents=True)
            items = [{"file_path": str(src_z), "model_type": "zimage_base"}]

            with patch.object(comfy_generation, "MODEL_DIR", loras), \
                    patch.object(comfy_generation, "computer_status", return_value={"state": "idle"}):
                with self.assertRaises(RuntimeError):
                    comfy_generation.copy_trained_loras_to_comfy(items)
                self.assertFalse((loras / "卡池").exists())

            with patch.object(comfy_generation, "MODEL_DIR", loras), \
                    patch.object(comfy_generation, "computer_status", return_value={"state": "ready"}):
                res = comfy_generation.copy_trained_loras_to_comfy(items)
                self.assertEqual(res["copied"], 1)
                dest_dir = loras / "卡池" / "Zimage"
                self.assertTrue((dest_dir / src_z.name).is_file())
                self.assertTrue((dest_dir / "EVXM01-su7-zimage-base.jpg").is_file())
                self.assertEqual(library_trigger(dest_dir / src_z.name), "EVXM01")
