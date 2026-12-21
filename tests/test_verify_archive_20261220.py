"""Ensure the overnight archive retains its full input data and integrity checks."""
import hashlib
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
M = run_path(str(ROOT / "scripts/verify_archive_20261220.py"))


class ArchiveChecks(unittest.TestCase):
    def test_corpus(self):
        # Count historical attempts for integrity only, independently of timing totals.
        self.assertEqual(M["verify"](), (299, 603, 4615))

    def test_changed_or_missing_sample(self):
        # An invalid capture cannot silently disappear or be counted twice.
        with TemporaryDirectory() as d:
            path = Path(d)
            file = path / "sample.csv"
            file.write_bytes(b"ok")
            sums = path / "SHA256SUMS"
            line = hashlib.sha256(b"ok").hexdigest() + "  sample.csv\n"
            sums.write_text(line)
            self.assertEqual(M["check"](sums), 1)
            for broken in (line + line, line.replace("sample", "../sample"), ""):
                sums.write_text(broken)
                with self.assertRaises(ValueError):
                    M["check"](sums)
            sums.write_text(line)
            file.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                M["check"](sums)
            file.unlink()
            with self.assertRaises(ValueError):
                M["check"](sums)
