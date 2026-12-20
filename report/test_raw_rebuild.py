"""Offline fail-closed checks. Uses no credentials, downloads or live orders."""
import gzip
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
import zipfile
import numpy as np

from report.raw_rebuild import source, normalize, ROOT, sha
from v14.stage import inputs


class SourceChecks(unittest.TestCase):
    def test_legacy_missing_date_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"SPY-daily.json.gz"
            raw = b'{"sample": true}'
            file.write_bytes(gzip.compress(raw))
            (Path(tmp)/"SPY-daily.source").write_text("https://example.org/test\n"+sha256(raw).hexdigest())
            self.assertEqual(source(file)[2],"unknown")
            file.write_bytes(gzip.compress(raw+b"x"))
            with self.assertRaisesRegex(ValueError,"source content changed"):
                source(file)

    def test_mismatched_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            target = folder/"private/data/market.npz"
            target.parent.mkdir(parents=True)
            np.savez(target,fx=np.ones(3))
            with self.assertRaisesRegex(ValueError,"missing, duplicate"):
                normalize(folder)
            with zipfile.ZipFile(ROOT/"data/market.npz") as archive, zipfile.ZipFile(target,"w") as test:
                for f in archive.namelist():
                    test.writestr(f,archive.read(f)+(b"x" if f=="fx.npy" else b""))
            with self.assertRaisesRegex(ValueError,"array changed: fx.npy"):
                normalize(folder)
            self.assertFalse((folder/"transcoded").exists())

    def test_archive_encoding_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            target = folder/"private/data/market.npz"
            target.parent.mkdir(parents=True)
            with zipfile.ZipFile(ROOT/"data/market.npz") as archive, zipfile.ZipFile(target,"w") as test:
                for f in reversed(archive.namelist()):
                    test.writestr(f,archive.read(f))
            expected = inputs()["data/market.npz"]
            self.assertNotEqual(sha(target),expected)
            self.assertEqual(normalize(folder)["reencoded_npz"],expected)
            with self.assertRaises(FileExistsError):
                normalize(folder)


if __name__=="__main__":
    unittest.main()
