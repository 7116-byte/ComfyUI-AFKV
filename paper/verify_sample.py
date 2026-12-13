"""Check the optional H3 mountain archive. No ComfyUI installation required."""
import argparse
import csv
import hashlib
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="H3-370102-4K.zip from the report release")
    p.add_argument("--score", action="store_true", help="Recompute full-image metrics on CPU")
    args = p.parse_args()
    with (HERE / "data/h3_six.csv").open(encoding="utf8", newline="") as f:
        rows = {r["mode"]: r for r in csv.DictReader(f) if r["seed"] == "370102"}
    hashes = {k: v["png_sha"] for k, v in rows.items()}
    hashes["OFF"] = rows["K20"]["ref_sha"]
    if len(hashes) != 7 or any(r["ref_sha"] != hashes["OFF"] for r in rows.values()):
        raise ValueError("Inconsistent reference records")
    with ZipFile(args.archive) as archive, TemporaryDirectory() as tmp:
        files = {mode: Path(tmp) / (mode + ".png") for mode in hashes}
        for mode, path in files.items():
            info = archive.getinfo(path.name)
            if info.file_size > 64 * 1024**2:
                raise ValueError("Unexpected file size")
            data = archive.read(info)
            if hashlib.sha256(data).hexdigest() != hashes[mode]:
                raise ValueError(f"SHA-256 mismatch for {mode}")
            if args.score:
                path.write_bytes(data)
        print("All seven original PNG hashes match the published table.", flush=True)
        if not args.score:
            return
        sys.path.insert(0, str(HERE / "spatial"))
        from score_pair import score, rgb_metrics
        for mode, row in rows.items():
            pair = files["OFF"], files[mode]
            geometry = score(*pair)
            rgb = rgb_metrics(*pair)
            actual = dict(mae=rgb["mae_pct"], ssim=rgb["ssim"], psnr=rgb["psnr_db"],
                          contour=100*geometry["boundary_f1"],
                          near8=100*geometry["reference_tracks"]["near8_frac"])
            for key, value in actual.items():
                if not isclose(value, float(row[key]), rel_tol=0., abs_tol=1e-6):
                    raise ValueError(f"{mode} {key}: measured {value}, expected {row[key]}")
            print(mode, *(f"{k}={v:.6f}" for k, v in actual.items()), flush=True)


if __name__ == "__main__":
    main()
