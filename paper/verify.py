"""Recompute the AFKV technical report tables. Standard library only."""
import csv
import re
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data"
MIB = 1 << 20
MODES = ("INT8C", "K20", "K32")


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def avg(rows, field):
    return mean(float(r[field]) for r in rows)


def check():
    if not __debug__:
        raise RuntimeError("Use Python without -O to enable checks")
    rows = read("paired")
    assert len(rows) == 9
    assert all((r["v"], r["steps"], r["cache_hits"], r["encodes"], r["decodes"])
               == ("INT8C", "25", "24", "32", "800") for r in rows)
    assert all(abs(float(r["cache_mib"]) - int(r["cache_bytes"]) / MIB) < 0.001 for r in rows)
    bf16 = read("cached_bf16")
    assert {int(r["seed"]) for r in bf16} == {20261212, 20261213, 20261214}
    assert all(float(r["cache"]) == 4126 for r in bf16)

    print("Table 1: estimated bits per anchor, using 2/3/4/5 exponent bits")
    for r in read("exponents"):
        vals = [float(r["e" + str(i)]) for i in range(2, 6)]
        assert min(vals) == vals[1]
        print(r["case"], *vals)

    print("\nTables 2-3: K, cache MiB, torch peak MiB, seconds, MAE %, SSIM, median MAE %")
    sizes = {}
    for k in MODES:
        group = [r for r in rows if r["k"] == k]
        assert sorted(int(r["order"]) for r in group) == [1, 2, 3]
        sizes[k] = avg(group, "cache_bytes") / MIB
        print(k, f"{sizes[k]:.2f}", f"{avg(group,'torch_peak_mib'):.2f}",
              f"{avg(group,'seconds'):.3f}", f"{100 * avg(group,'rgb_mae'):.3f}",
              f"{avg(group,'ssim'):.4f}", f"{100 * median(float(r['rgb_mae']) for r in group):.3f}")
    for seed in range(20261212, 20261215):
        subset = [r for r in rows if int(r["seed"]) == seed]
        errors = {r["k"]: 100 * float(r["rgb_mae"]) for r in subset}
        assert set(errors) == set(MODES)
        print(seed, " ".join(f"{errors[k]:.4f}%" for k in MODES), min(errors, key=errors.get))

    # Two 64x64 references, 32 layers, 32 heads, 128 channels. Exclude V and text.
    per_bit = (2 * 4096 * 32 * 32 * 128) / (8 * MIB)
    assert per_bit == 128 and sizes["INT8C"] == 30 + 2 * 8.125 * per_bit
    bits = {k: (s - 1040 - 30) / per_bit for k, s in sizes.items()}
    a = 4 * bits["K20"] - 20
    assert a == 4 * bits["K32"] - 32
    e = (a - 11.25) * 16
    assert 0 <= e < 20 and sizes["INT8C"] - sizes["K20"] == 40 - 2 * e
    print(f"\nAnchor: {a:.6f} bits, {e:.6f} exceptions per 128 components")
    print(f"K20 vs INT8C: {40-2*e:.4f} MiB saved, {(40-2*e)/sizes['INT8C']:.3%}")

    print("\nTable 4: anchor experiment, mean seconds and maximum allocation in MiB")
    for k in MODES[1:]:
        group = [r for r in read("anchors") if r["k"] == k]
        assert [r["anchor"] for r in group] == ["BF16", "E3", "E3", "BF16"]
        assert len({r["latent_sha256"] for r in group}) == 1
        for variant in ("BF16", "E3"):
            batch = [r for r in group if r["anchor"] == variant]
            size = avg(batch, "cache_bytes") / MIB
            if variant == "E3":
                assert size == sizes[k]
            print(k, variant, f"{size:.2f}", f"{avg(batch,'seconds'):.5f}",
                  max(float(r["torch_peak_mib"]) for r in batch))

    print("\nTable 5: earlier direct kernel, time change and peak MiB saved")
    for k in MODES[1:]:
        trials = {r["path"]: r for r in read("kernel_pilot") if r["mode"] == k}
        a0, a1 = trials["joined"], trials["direct"]
        delta = float(a1["seconds_mean"]) / float(a0["seconds_mean"]) - 1
        assert abs(delta * 100 - float(a1["time_change_pct"])) < 0.002
        print(k, f"{delta:+.1%}", round(float(a0["pytorch_peak_mib"]) - float(a1["pytorch_peak_mib"]), 2))

    release = read("release")
    assert len(release) == 12 and all(r["latent_equal"] == "True" for r in release)
    full = [r for r in release if int(r["steps"]) > 2]
    assert len(full) == 8 and all(r["png_equal"] == "True" for r in full)
    print("\nRelease records: 8 matching PNGs and 12 matching latent hashes.")


def check_editions():
    """Compare the numerical body and equations of both HTML editions."""
    def content(lang):
        html = (DATA.parent / f"AFKV.{lang}.html").read_text(encoding="utf8")
        assert html.count('<section class="page">') == 16
        assert html.count('<figure') == 6
        tables = re.findall(r"<tbody>(.*?)</tbody>", html, re.S)
        assert len(tables) == 12
        cells = []
        for table in tables:
            for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S):
                items = re.findall(r"<td>(.*?)</td>", row, re.S)
                # Subject names change by language. Seeds and method numbers stay fixed.
                cells.append([re.findall(r"[-+−]?[0-9]+(?:[,.][0-9]+)*%?", value) for value in items])
        equations = re.findall(r'<div class="eq">(.*?)</div>', html, re.S)
        assert len(equations) == 11
        return cells, equations

    assert content("en") == content("zh-CN")
    print("Both editions agree on table values and equations.")


if __name__ == "__main__":
    from verify_h3 import check_h3
    check()
    check_h3()
    from verify_six import check_six
    check_six()
    check_editions()
    print("All checks passed on the supplied measurement tables.")
