"""Prepared inputs must survive codec differences and reject changed downloads."""

import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import fetch_data


class PreparedInputTests(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(fetch_data.ROOT).resolve()
        self.temporary = tempfile.TemporaryDirectory(prefix="fetch-test-", dir=self.workspace)
        self.directory = Path(self.temporary.name).resolve()
        self.assertTrue(self.directory.is_relative_to(self.workspace))
        self.data_patch = patch.object(fetch_data, "DATA", self.directory)
        self.data_patch.start()
        buffer = io.BytesIO()
        Image.new("RGB", (9, 7), (55, 101, 173)).save(buffer, format="JPEG", quality=83)
        self.original = buffer.getvalue()
        self.digest = hashlib.sha256(self.original).hexdigest()

    def tearDown(self):
        self.data_patch.stop()
        # Confirm the recursive cleanup target remains in this test workspace.
        if not self.directory.resolve().is_relative_to(self.workspace):
            raise RuntimeError("Unexpected temporary-directory cleanup target")
        self.temporary.cleanup()

    def test_downloaded_jpeg_is_preserved_without_reencoding(self):
        for name in fetch_data.PREPARED_HASHES:
            with self.subTest(name=name), patch.object(fetch_data, "download", return_value=self.original) as download:
                fetch_data.restore_prepared(name, self.digest)
                download.assert_called_once_with(fetch_data.PREPARED_BASE + name)
                self.assertEqual((self.directory / name).read_bytes(), self.original)

    def test_changed_download_does_not_overwrite_cached_input(self):
        destination = self.directory / "derek.jpg"
        destination.write_bytes(self.original)
        with patch.object(fetch_data, "download", return_value=self.original + b"changed"):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                fetch_data.restore_prepared("derek.jpg", self.digest)
        self.assertEqual(destination.read_bytes(), self.original)

    def test_changed_download_does_not_create_new_input(self):
        destination = self.directory / "nutmeg.jpg"
        with patch.object(fetch_data, "download", return_value=b"not the expected image"):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                fetch_data.restore_prepared("nutmeg.jpg", self.digest)
        self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
