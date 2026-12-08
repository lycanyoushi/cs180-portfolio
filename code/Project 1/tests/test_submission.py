"""Prevent local, mismatched, or changed reports from becoming final submissions."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from package_submission import pdf_manifest_path, require_public_url, validate_printed_report


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.pdf = Path(self.directory.name) / 'page.pdf'
        # The browser integration check supplies the real PDF. This fixture tests
        # whether packaging binds its input bytes to that check's URL and digest.
        self.pdf.write_bytes(b'%PDF-1.7\nverification fixture\n%%EOF')
        self.url = 'https://cs180-project.netlify.app/'

    def manifest(self, *, url=None, public=True):
        url = url or self.url
        record = dict(schema_version=1, verification_passed=True, public_pdf=public,
                      verified_url=url, loaded_url=url, footer_url=url,
                      pdf_sha256=hashlib.sha256(self.pdf.read_bytes()).hexdigest())
        pdf_manifest_path(self.pdf).write_text(json.dumps(record), encoding='utf-8')
        return record

    def test_verified_public_report_is_accepted(self):
        record = self.manifest()
        self.assertEqual(validate_printed_report(self.pdf, self.url), record)

    def test_local_report_cannot_be_relabelled_final(self):
        local = 'http://127.0.0.1:8001/'
        self.manifest(url=local, public=False)
        validate_printed_report(self.pdf, local, preview=True)
        with self.assertRaises(ValueError):
            validate_printed_report(self.pdf, self.url)

    def test_mismatched_url_and_modified_pdf_are_rejected(self):
        self.manifest()
        with self.assertRaises(ValueError):
            validate_printed_report(self.pdf, 'https://another-project.netlify.app/')
        self.pdf.write_bytes(self.pdf.read_bytes() + b'changed')
        with self.assertRaises(ValueError):
            validate_printed_report(self.pdf, self.url)

    def test_missing_verification_and_local_public_urls_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_printed_report(self.pdf, self.url)
        for url in ('http://localhost:8001/', 'http://192.168.1.5/', 'http://[::1]/',
                    'https://your-site.example/', 'file:///page.html'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                require_public_url(url)


if __name__ == '__main__':
    unittest.main()
