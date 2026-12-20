"""Assemble a self-contained offline input set. Never copy the frozen market.npz."""
import csv
import gzip
import json
from hashlib import sha256
from pathlib import Path
import shutil
import sys
import zipfile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assemble import ETF_SYMBOLS
from fetch_etf import RAW, cached
from v14.stage import inputs

EVIDENCE = RAW / "evidence"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def source(path):
    sidecar = Path(str(path)+".source")
    if path.suffix==".gz":
        sidecar = path.with_suffix("").with_suffix(".source")
    if sidecar.exists():
        url, digest, *extra = sidecar.read_text(encoding="utf8").splitlines()
        acquired = extra[0] if extra else "unknown"
    else:
        sidecar = Path(str(path)+".meta")
        meta = json.loads(sidecar.read_text(encoding="utf8"))
        url, digest, acquired = meta["url"], meta["sha256"], meta["acquired"]
    raw = path.read_bytes()
    decoded = gzip.decompress(raw) if path.suffix==".gz" else raw
    if sha256(decoded).hexdigest()!=digest:
        raise ValueError("source content changed "+str(path))
    return sidecar, url, acquired, digest


def files():
    required = {ROOT/f for f in inputs() if f.startswith("raw/") and not f.endswith((".meta",".source"))}
    for folder, patterns in [(RAW,["mark-*.zip","gap-*.json","minute-*.json","USDT-USD-*.json"]),
                             (EVIDENCE,["*.zip","warm-btc-*.json","payments-*.json","usdt-usd-venue.json"])]:
        for pattern in patterns:
            required.update(folder.glob(pattern))
    for path in sorted(required):
        yield path,path.relative_to(ROOT)
    for ticker in ETF_SYMBOLS:
        private = RAW/(ticker+"-daily.json.gz")
        yield (private if private.is_file() else cached(ticker)),private.relative_to(ROOT)


def stage(out):
    out.mkdir(parents=True)
    private = out/"private"
    (private/"data").mkdir(parents=True)
    entries, manifest = [], {}
    frozen = inputs()
    def add(file, dest):
        key = dest.as_posix()
        if key in manifest:
            raise ValueError("duplicate input "+key)
        dest = private/dest
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(file,dest)
        manifest[key] = sha(dest)
    for path, rel in files():
        sidecar, url, when, digest = source(path)
        add(path,rel)
        add(sidecar,rel.with_name(sidecar.name))
        checksum = ""
        if path.suffix==".zip":
            check = Path(str(path)+".CHECKSUM")
            side, check_url, _, _ = source(check)
            value, label = check.read_text().split()
            if value!=digest or label.lstrip("*")!=urlsplit(url).path.split("/")[-1] or check_url!=url+".CHECKSUM":
                raise ValueError("publisher checksum mismatch "+str(rel))
            add(check,rel.with_name(check.name))
            add(side,rel.with_name(side.name))
            checksum = value
        entries.append(dict(file=rel.as_posix(),host=urlsplit(url).hostname,url=url,
                            acquired_utc=when,original_sha256=digest,file_sha256=manifest[rel.as_posix()],
                            sidecar=rel.with_name(sidecar.name).as_posix(),publisher_sha256=checksum,
                            imported_from_sibling=not path.is_relative_to(ROOT),
                            scope="funding_audit" if path.name.startswith("payments-") else
                                  "review" if rel.as_posix() in frozen else "assembly"))
    for name,digest in frozen.items():
        if name=="data/market.npz":
            continue
        if not name.startswith("raw/"):
            add(ROOT/name,Path(name))
        if manifest[name]!=digest:
            raise ValueError("frozen dependency changed "+name)
    with (out/"sources.csv").open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=entries[0])
        writer.writeheader()
        writer.writerows(entries)
    (out/"input_hashes.json").write_text(json.dumps(manifest,indent=2))
    print(len(entries),"sources,",len(manifest),"files before assembly")


def normalize(out):
    from market import Market
    src = out/"private/data/market.npz"
    original = json.loads((ROOT/"report/frozen_arrays.json").read_text())
    with zipfile.ZipFile(src) as packet:
        if sorted(packet.namelist()) != sorted(original):
            raise ValueError("missing, duplicate or extra arrays")
        for name, expected in original.items():
            if sha256(packet.read(name)).hexdigest()!=expected:
                raise ValueError("array changed: "+name)
    target = out/"transcoded/market.npz"
    target.parent.mkdir()
    Market.load(src).save(target)
    if sha(target)!=inputs()["data/market.npz"]:
        raise ValueError("use frozen Windows Python 3.14.2 with zlib-ng 2.2.4 for byte-stable zip encoding")
    result = dict(linux_npz=sha(src), reencoded_npz=sha(target), verified_arrays=original)
    (out/"array_check.json").write_text(json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--normalize",action="store_true")
    args = parser.parse_args()
    if args.normalize:
        normalize(args.out)
    else:
        stage(args.out)
