"""Create a clean Docker context and private input tree without including data in the image."""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def sources():
    yield from map(Path, ("factors.csv", "A-priority.json", "v14/inputs.json", "V14.Dockerfile", "v1-requirements.txt"))
    yield from sorted(Path().glob("*.py"))
    for package in ("v2", "v3", "v4", "v5", "v6", "v8", "v14", "ewma_r12"):
        yield from sorted(Path(package).glob("*.py"))


def inputs():
    return json.loads(Path("v14/inputs.json").read_text())


def copy(file, dest):
    target = dest / file
    target.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(file, target)


def stage(out):
    out.mkdir(parents=True)
    for f, digest in inputs().items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest() != digest:
            raise ValueError(f)
        copy(f, out/"private")
    for f in sources():
        copy(f, out/"build"/"src")
    for f in ("V14.Dockerfile", "v1-requirements.txt"):
        copy(f, out/"build")
    wheels = Path(".deps/wheels")
    if wheels.is_dir():
        shutil.copytree(wheels, out/"build"/wheels)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
