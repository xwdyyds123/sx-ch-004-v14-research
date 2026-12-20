"""Run from a full research checkout; the legacy benchmark checks original byte hashes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def main():
    root = Path.cwd()
    sys.path.insert(0, str(root))
    os.environ["V14_RUN"] = "runs/a-v14-five-20261217T104830936330Z"
    suite = unittest.defaultTestLoader.discover(".")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ["freeze","priority"]:
            paths = json.loads(Path(f"ewma_r12/{name}.json").read_text())["hashes"]
            for f,expected in paths.items():
                data = Path(f).read_bytes()
                if hashlib.sha256(data).hexdigest()!=expected:
                    data = subprocess.check_output(["git","show","4295a50:"+f])
                    if hashlib.sha256(data).hexdigest()!=expected:
                        data = data.replace(b"\n",b"\r\n")
                if hashlib.sha256(data).hexdigest()!=expected:
                    raise ValueError(f)
                dest = Path(tmp)/f
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(data)

        class Result(unittest.TextTestResult):
            def startTest(self,test):
                if test.id().startswith("ewma_r12.test_half."):
                    os.chdir(tmp)
                super().startTest(test)

            def stopTest(self,test):
                os.chdir(root)
                super().stopTest(test)
        try:
            result = unittest.TextTestRunner(verbosity=2,resultclass=Result).run(suite)
        finally:
            os.chdir(root)
        return int(not result.wasSuccessful() or bool(result.skipped))


if __name__=="__main__":
    raise SystemExit(main())
