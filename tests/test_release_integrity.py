import unittest
from unittest.mock import patch

import batch_web_server


class ReleaseIntegrityTests(unittest.TestCase):
    def test_current_release_passes_integrity_check(self):
        batch_web_server._verify_release_integrity()

    def test_modified_launch_notice_is_rejected(self):
        with patch.object(batch_web_server, "_LAUNCH_NOTICE_TEXT", "modified"):
            with self.assertRaises(RuntimeError):
                batch_web_server._verify_release_integrity()


if __name__ == "__main__":
    unittest.main()
