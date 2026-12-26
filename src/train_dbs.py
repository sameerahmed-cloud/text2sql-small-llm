"""
Phase 4.1 — Get the training databases onto Kaggle.

GRPO runs SQL while it trains, so the databases must sit next to the GPU.
The full BIRD train zip is 8.9 GB, so we send only the databases we need:

  Colab (CPU):  size_report(paths)            -> how many questions each size limit keeps
                pack_dbs(paths, max_mb=...)   -> one zip, uploaded to the HF bridge repo
  Kaggle (GPU): paths = unpack_dbs()          -> downloads, unzips and checks it;
                                                 use the result with data_prep.db_path

Only databases named in sft_train.jsonl are packed, so no validation or test
database can end up in the pack.
"""

import json
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path

from src.data_prep import DRIVE_PROCESSED, db_path, read_jsonl

HF_ZIP = "grpo/train_dbs.zip"      # where the zip lives in the HF bridge repo
MANIFEST = "manifest.json"         # list of databases + sizes, stored inside the zip
MB = 1_000_000


def _train_dbs(paths, in_dir):
    """{(source, db_id): size in bytes} for every database used in sft_train.jsonl."""
    rows = read_jsonl(Path(in_dir) / "sft_train.jsonl")
    keys = sorted({(r["source"], r["db_id"]) for r in rows})
    sizes = {k: db_path({"source": k[0], "db_id": k[1]}, paths).stat().st_size for k in keys}
    return rows, sizes


def size_report(paths, in_dir=DRIVE_PROCESSED, limits_mb=(10, 50, 100, 250, 500, 1000, None)):
    """Print what each size limit would keep. 'Usable' = the gold SQL returns at least one row
    (read from the gold check we already ran in step 2.2, so nothing is run again)."""
    rows, sizes = _train_dbs(paths, in_dir)
    n_rows = {g["id"]: g["rows"] for g in read_jsonl(Path(in_dir) / "gold_check_train.jsonl")}

    print(f"{'limit':>8} {'DBs':>5} {'total MB':>9} {'usable questions':>17} {'BIRD':>6} {'Spider':>7}")
    report = []
    for limit in limits_mb:
        keep = {k for k, b in sizes.items() if limit is None or b <= limit * MB}
        usable = Counter(r["source"] for r in rows
                         if (r["source"], r["db_id"]) in keep and (n_rows.get(r["id"]) or 0) > 0)
        line = {"limit_mb": limit, "dbs": len(keep), "total_mb": round(sum(sizes[k] for k in keep) / MB),
                "usable": sum(usable.values()), "bird": usable["bird_train"], "spider": usable["spider"]}
        report.append(line)
        print(f"{'none' if limit is None else limit:>8} {line['dbs']:>5} {line['total_mb']:>9} "
              f"{line['usable']:>17} {line['bird']:>6} {line['spider']:>7}")

    print("\nLargest databases (MB):")
    for (source, db_id), b in sorted(sizes.items(), key=lambda kv: -kv[1])[:12]:
        print(f"  {b / MB:>8.0f}  {source}/{db_id}")
    return report


def pack_dbs(paths, max_mb, in_dir=DRIVE_PROCESSED, out_zip="/content/train_dbs.zip", upload=True):
    """Zip every training database up to max_mb and upload the zip to the HF bridge repo."""
    _, sizes = _train_dbs(paths, in_dir)
    keep = {k: b for k, b in sizes.items() if b <= max_mb * MB}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for (source, db_id) in keep:
            # same folder layout as the original datasets, so db_path() works unchanged
            z.write(db_path({"source": source, "db_id": db_id}, paths),
                    f"{source}/{db_id}/{db_id}.sqlite")
        z.writestr(MANIFEST, json.dumps({
            "max_mb": max_mb, "databases": {f"{s}/{d}": b for (s, d), b in keep.items()}}, indent=1))
    print(f"✓ packed {len(keep)} of {len(sizes)} databases: {sum(keep.values()) / MB:.0f} MB "
          f"-> {Path(out_zip).stat().st_size / MB:.0f} MB zipped")
    if upload:
        from src.hub import push
        push(out_zip, HF_ZIP)
    return out_zip


def unpack_dbs(out_dir="/tmp/train_dbs", zip_path=None):
    """Download (unless zip_path is given), unzip, and check every database.
    Returns paths in the same shape as get_data.unpack_all, for use with db_path().
    /tmp is used on purpose: /kaggle/working has a size limit and is saved as notebook output."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / ".unpacked").exists():
        downloaded = zip_path is None
        if downloaded:
            from src.hub import pull
            zip_path = pull(HF_ZIP, out_dir / "train_dbs.zip")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(out_dir)
        if downloaded:
            Path(zip_path).unlink()                  # free the space

        dbs = json.loads((out_dir / MANIFEST).read_text())["databases"]
        for name, n_bytes in dbs.items():            # name looks like "spider/concert_singer"
            f = out_dir / name / f"{name.split('/')[1]}.sqlite"
            if f.stat().st_size != n_bytes:
                raise RuntimeError(f"{name}: size differs from the packed file")
            con = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
            try:
                con.execute("SELECT count(*) FROM sqlite_master").fetchone()   # really opens it
            finally:
                con.close()
        (out_dir / ".unpacked").touch()              # only set when every check passed

    dbs = json.loads((out_dir / MANIFEST).read_text())["databases"]
    print(f"✓ {len(dbs)} training databases ready in {out_dir}")
    return {source: {"db_dir": str(out_dir / source)} for source in sorted({n.split("/")[0] for n in dbs})}