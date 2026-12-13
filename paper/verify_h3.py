"""Verify the H3 tables, using Python's standard library."""
from collections import defaultdict
import csv
from itertools import product
from math import hypot, isclose, sqrt
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data"
PAIR = ("INT8C", "K20")
CUTS = set(product((1024, 2048, 4096), (1, 3, 6), (0, 12, 25, 37, 49)))


def load(name, n):
    with (DATA / f"h3_{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n, name
    return rows


def cut(r):
    return tuple(int(r[k]) for k in ("size", "step", "layer"))


def close(actual, expected, digits=3):
    assert abs(actual - expected) < 0.5 * 10 ** -digits, (actual, expected)


def check_formats():
    expected = {"INT8": (1.054, 5.834), "INT8C": (0.618, 2.544),
                "E4M3FN": (2.641, 12.864), "E5M2": (5.220, 24.173),
                "E4M3FN_scaled": (2.362, 10.158), "K20": (1.034, 3.036)}
    rows = load("formats", 270)
    assert {(cut(r), r["mode"]) for r in rows} == set(product(CUTS, expected))
    for r in rows:
        for key in ("k", "diff"):
            pct = 100 * sqrt(float(r[key+"_err2"]) / float(r[key+"_sig2"]))
            assert isclose(pct, float(r[key+"_pct"]), rel_tol=1e-9)
    groups = {m: [r for r in rows if r["mode"] == m and r["size"] == "4096"]
              for m in expected}
    avgs = {}
    print("\nTable 6: 4K slice means, K and adjacent differences, relative L2 (%)")
    for mode, group in groups.items():
        avgs[mode] = [mean(float(r[k]) for r in group) for k in ("k_pct", "diff_pct")]
        for value, ref in zip(avgs[mode], expected[mode]):
            close(value, ref)
        print(mode, *(f"{x:.3f}" for x in avgs[mode]))
    print("Small nonzero differences: exact, same sign (%)")
    for mode, group in groups.items():
        rates = [100 * mean(int(r["weak_"+k])/int(r["weak_count"]) for r in group)
                 for k in ("exact", "sign", "zero")]
        assert all(int(r["weak_exact"]) <= int(r["weak_sign"]) <=
                   int(r["weak_count"])-int(r["weak_zero"]) for r in group)
        print(mode, *(f"{x:.2f}" for x in rates[:2]))
        if mode in ("K20", "E4M3FN_scaled"):
            close(rates[0], 11.26 if mode == "K20" else 5.53, 2)
            close(rates[1], 61.63 if mode == "K20" else 73.69, 2)
    delta = {m: {cut(r): float(r["diff_pct"]) for r in g} for m, g in groups.items()}
    for mode, n in (("E4M3FN_scaled", 15), ("INT8C", 3)):
        assert sum(delta["K20"][c] < d for c, d in delta[mode].items()) == n
    close(100 * (1 - avgs["K20"][1] / avgs["E4M3FN_scaled"][1]), 70.1, 1)
    close(100 * (1 - avgs["INT8C"][0] / avgs["INT8"][0]), 41.4, 1)
    assert sum(int(r["gt448"]) for r in groups["E4M3FN"]) == 759
    for field, expected_value in (("pre_peak_rms", 3.758), ("post_peak_rms", 2.848)):
        close(mean(float(r[field]) for r in groups["INT8C"]), expected_value)

    limits = load("limits", 45)
    assert {cut(r) for r in limits} == CUTS
    assert sum(int(r["scalars"]) for r in limits) == 330301440
    assert all(int(r["clip_count"]) == 0 for r in limits)
    assert sum(int(r["torch_round_diff"]) for r in limits) == 4822
    sampled = [r for r in limits if r["size"] == "4096"]
    close(max(float(r["peak_to_head_rms"]) for r in sampled), 11.68, 2)
    for mode, flat, weak in (("INT8C", 28.30, 7.10), ("K20", 49.34, 23.67)):
        for label, value, ref in (("flat", "exact", flat), ("weak", "zero", weak)):
            prefix = f"{mode}_{label}_"
            close(100 * mean(int(r[prefix+value])/int(r[prefix+"count"]) for r in sampled), ref, 2)


def check_stress():
    rows = load("stress", 480)
    levels = (0, 1, 4, 8, 16, 32, 64, 128)
    conditions = ("uniform", "checker")
    groups = defaultdict(list)
    samples = [c for c in CUTS if c[0] == 4096]
    assert {(cut(r), r["mode"], r["pattern"], int(r["multiple"])) for r in rows} == \
        set(product(samples, PAIR, conditions, levels))
    for r in rows:
        groups[r["pattern"], int(r["multiple"]), r["mode"]].append(float(r["rest_l2"]))
    uniform = [r for r in rows if (r["mode"], r["pattern"]) == ("K20", "uniform")]
    for c in samples:
        assert len({r["rest_l2"] for r in uniform if cut(r) == c}) == 1
    print("\nFigure 4: other-channel relative L2 (%), INT8C / K20")
    for cond, expected in zip(conditions, ((1.388, 1.031), (1.389, 12.902))):
        for lvl in levels:
            vals = [mean(groups[cond, lvl, m]) for m in PAIR]
            print(cond, lvl, *(f"{v:.3f}" for v in vals))
            if lvl == 32:
                for v, ref in zip(vals, expected):
                    close(v, ref)


def check_tiles():
    rows = load("tiles", 1800)
    assert {tuple(int(r[k]) for k in ("step", "layer", "bin")) for r in rows} == \
        set(product(range(1, 7), range(50), range(6)))

    def total(group, key="count"):
        return sum(float(r[key]) for r in group)

    def error(group, mode, key="k"):
        return 100 * sqrt(total(group, mode+"_"+key) / total(group, key+"_sig"))

    n = total(rows)
    assert n == 68812800
    low = [r for r in rows if int(r["bin"]) < 3]
    print("\nTable 7: share, INT8C error, K20 error, K20 win rate (%)")
    for label, group in [("<1/8", low), ("1/8-1/4", [r for r in rows if r["bin"] == "3"]),
                         ("1/4-1/2", [r for r in rows if r["bin"] == "4"]),
                         (">=1/2", [r for r in rows if r["bin"] == "5"]), ("All", rows)]:
        share = 100 * total(group) / n
        win = 100 * total(group, "k20_k_win") / total(group)
        print(label, f"{share:.2f}", f"{error(group,'i8'):.3f}",
              f"{error(group,'k20'):.3f}", f"{win:.5f}")
        if group is low:
            close(share, 2.34, 2)
            close(win, 98.69, 2)
            close(error(low, "i8", "ac"), 4.721)
            close(error(low, "k20", "ac"), 2.717)
    for last, ref in ((True, 46.95), (False, 1.43)):
        group = [r for r in rows if (r["layer"] == "49") == last]
        subset = [r for r in group if int(r["bin"]) < 3]
        close(100 * total(subset) / total(group), ref, 2)
        if not last:
            close(100 * total(subset, "k20_k_win") / total(subset), 98.57, 2)


def check_images():
    rows = load("images", 16)
    seeds = list(dict.fromkeys(r["seed"] for r in rows))
    images = {(r["seed"], r["mode"]): r for r in rows}
    assert len(seeds) == 8 and set(images) == set(product(seeds, PAIR))
    matches = defaultdict(dict)
    for r in load("contours", 192):
        a, b, m = (int(r[k]) for k in ("n_ref", "n_test", "matched"))
        assert 0 <= m <= min(a, b)
        matches[r["seed"], r["mode"], r["filter"], int(r["radius"])][int(r["scale"])] = 2*m/(a+b)

    def score(seed, mode, radius=2, edges="standard"):
        table = matches[seed, mode, edges, radius]
        assert set(table) == {1, 2, 4}
        return 100 * mean(table.values())

    def margins(radius=2, edges="standard"):
        return [score(s, "K20", radius, edges) - score(s, "INT8C", radius, edges) for s in seeds]

    for (s, m), r in images.items():
        assert isclose(score(s, m), 100 * float(r["boundary_f1"]))
        assert 0 <= int(r["near8"]) <= int(r["valid"]) <= int(r["corners"]) == 2500
    timed = [s for s in seeds if images[s, "INT8C"]["sample_seconds"]]
    assert len(timed) == 6
    assert all(images[s, "INT8C"]["alloc_mib"] == images[s, "K20"]["alloc_mib"] != "" for s in timed)
    print("\nTable 8: contour score and tracked corners within 8 pixels (%)")
    delta = margins()
    for s, d in zip(seeds, delta):
        print(s, *(f"{score(s,m):.2f}" for m in PAIR), f"{d:+.2f}",
              *(f"{int(images[s,m]['near8'])/25:.2f}" for m in PAIR))
    baseline = mean(score(s, "INT8C") for s in seeds)
    for m, f, near, seconds in (("INT8C", 79.34, 77.40, 40.898), ("K20", 81.84, 82.19, 41.056)):
        close(mean(score(s, m) for s in seeds), f, 2)
        close(mean(int(images[s,m]["near8"]) / 25 for s in seeds), near, 2)
        close(mean(float(images[s,m]["sample_seconds"]) for s in timed), seconds)
    close(median(delta), 1.71, 2)
    close(100 * mean(delta) / (100 - baseline), 12.12, 2)
    assert seeds[delta.index(max(delta))] == "370106"
    close(100 * max(delta) / sum(delta), 81, 0)
    dropped = mean(d for d, s in zip(delta, seeds) if s != "370106")
    close(dropped, 0.54, 2)
    for radius, expected in ((1, 3.14), (2, 2.50), (3, 2.02)):
        ds = margins(radius)
        close(mean(ds), expected, 2)
        assert sum(d > 0 for d in ds) == 7
    print(f"Mean gain {mean(delta):+.4f}, without 370106 {dropped:+.4f}, "
          f"strong edges {mean(margins(2, 'strong')):+.4f}")
    regions = defaultdict(dict)
    for r in load("regions", 8):
        value = mean(float(r[k+"_f1"]) for k in ("native", "half", "quarter"))
        assert isclose(value, float(r["boundary_f1"]))
        regions[r["window"]][r["mode"]] = 100 * value
    for name, group in regions.items():
        print("Window", name, *(f"{group[m]:.2f}" for m in PAIR))
    for name, gain in (("lake", 3.41), ("rock", 7.68)):
        close(regions[name]["K20"] - regions[name]["INT8C"], gain, 2)
    print("\nTable 9: OPEN bounding box, center displacement (px), image MAE (%)")
    boxes = {r["mode"]: r for r in load("ablation", 12) if r["seed"] == "370106"}
    assert set(boxes) == {"raw", *PAIR, "keepA", "swapA", "fitA"}
    for mode, r in boxes.items():
        dx, dy = [float(r[k]) - float(boxes["raw"][k]) for k in ("cx", "cy")]
        assert isclose(hypot(dx, dy), float(r["offset_px"]))
        assert int(r["left"]) + int(r["width"])/2 == float(r["cx"])
        assert int(r["top"]) + int(r["height"])/2 == float(r["cy"])
        if mode in PAIR:
            assert isclose(float(r["frame_mae_pct"]), float(images["370106",mode]["mae_pct"]))
        print(mode, r["width"], r["height"], f"{hypot(dx,dy):.1f}", f"{float(r['frame_mae_pct']):.3f}")


def check_h3():
    if not __debug__:
        raise RuntimeError("Use Python without -O to enable checks")
    check_formats()
    check_stress()
    check_tiles()
    check_images()


if __name__ == "__main__":
    check_h3()
