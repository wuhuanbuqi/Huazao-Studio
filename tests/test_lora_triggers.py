import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import batch_web_server
import comfy_generation
from lora_triggers import dataset_trigger, library_trigger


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
