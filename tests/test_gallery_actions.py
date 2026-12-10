import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import comfy_generation as comfy


class GalleryActionsTest(unittest.TestCase):
    def test_output_images_survive_missing_history_and_can_be_deleted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / 'output' / 'nested' / 'picture.png'
            image.parent.mkdir(parents=True)
            image.write_bytes(b'image')
            with patch.object(comfy, 'COMFY_ROOT', root), patch.object(comfy, 'request', side_effect=OSError('offline')):
                images = comfy.gallery()['images']
                self.assertEqual([item['name'] for item in images], ['picture.png'])
                self.assertFalse(images[0]['has_parameters'])
                comfy.delete_gallery_image(images[0]['url'])
                self.assertFalse(image.exists())

    def test_delete_only_registered_output_image(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / 'output' / 'picture.png'
            image.parent.mkdir()
            image.write_bytes(b'image')
            url = 'http://127.0.0.1:8188/view?filename=picture.png&type=output'
            with patch.object(comfy, 'COMFY_ROOT', root), patch.object(comfy, 'gallery', return_value={'images': [{'url': url}]}):
                with self.assertRaises(ValueError):
                    comfy.delete_gallery_image('http://127.0.0.1:8188/view?filename=other.png&type=output')
                self.assertTrue(image.exists())
                comfy.delete_gallery_image(url)
                self.assertFalse(image.exists())

    def test_reject_path_outside_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / 'outside.png'
            image.write_bytes(b'image')
            url = 'http://127.0.0.1:8188/view?filename=outside.png&subfolder=..&type=output'
            with patch.object(comfy, 'COMFY_ROOT', root), patch.object(comfy, 'gallery', return_value={'images': [{'url': url}]}):
                with self.assertRaises(ValueError):
                    comfy.delete_gallery_image(url)
                self.assertTrue(image.exists())


if __name__ == '__main__':
    unittest.main()
