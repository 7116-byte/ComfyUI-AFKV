"""Recompute Rev. 3 aggregates and cross-check recorded outputs using the standard library."""
from itertools import product
from math import isclose
import json
import re
from statistics import mean

from verify_h3 import DATA, load, close

MODES = ("INT8C", "K20", "S20", "Q20", "K32", "P32")
GROUPS = {"porcelain": (20261213, 20261214), "highlands": (370101, 370102),
          "portrait": (370103, 370104), "street": (370105, 370106), "lynx": (370017,)}
PAIRS = [seed for group in GROUPS.values() for seed in group]
KEYS = ("total_s", "peak_mib", "mae", "ssim", "psnr", "contour", "near8")


def check_six():
    report = (DATA.parent / "AFKV.zh-CN.html").read_text(encoding="utf8")
    tables = re.findall(r"<tbody>(.*?)</tbody>", report, re.S)[-3:]

    def printed(table):
        return [[float(v) for v in row[1:]] for row in
                (re.findall(r"<td>(.*?)</td>", line) for line in
                 re.findall(r"<tr[^>]*>(.*?)</tr>", tables[table], re.S))]

    rows = load("six", 54)
    ix = {(int(r["seed"]), r["mode"]): r for r in rows}
    assert set(ix) == set(product(PAIRS, MODES))
    assert set(json.loads((DATA/"h3_prompts.json").read_text(encoding="utf8"))) == set(GROUPS)
    for scene, seeds in GROUPS.items():
        for seed in seeds:
            group = [ix[seed, m] for m in MODES]
            assert all(r["scene"] == scene and r["calls"] == "300" for r in group)
            assert len({r["ref_sha"] for r in group}) == len({r["alloc_mib"] for r in group}) == 1
            assert sorted(int(r["position"]) for r in group) == list(range(1, 7))
    for r in rows:
        assert isclose(float(r["total_s"]), sum(float(r[k]) for k in ("seconds", "rgb_s", "save_s")))
        assert float(r["peak_mib"]) == max(float(r["board_mib"]), float(r["vae_board"]))
        assert all(len(r[k]) == 64 for k in ("ref_sha", "png_sha", "latent_sha256"))
    for old in load("images", 16):
        r = ix[int(old["seed"]), old["mode"]]
        assert isclose(float(r["contour"]), 100 * float(old["boundary_f1"]))
        assert isclose(float(r["mae"]), float(old["mae_pct"]))
        assert isclose(float(r["near8"]), 100 * int(old["near8"]) / int(old["corners"]))
    for key in ("previous_rgb", "previous_latent"):
        assert sum(r[key] == "True" for r in rows) == 24

    def metric(m, k, seeds=PAIRS[:8]):
        return mean(float(ix[s, m][k]) for s in seeds)

    expected = [(42.633, 15690.2, 4.324, .8430, 22.11, 79.34, 77.400),
                (42.597, 15726.4, 3.656, .8694, 23.13, 81.84, 82.185),
                (42.540, 15718.9, 4.032, .8509, 23.16, 80.69, 80.785),
                (42.647, 15697.1, 4.588, .8351, 22.13, 78.72, 76.445),
                (42.435, 15718.4, 4.321, .8441, 22.55, 79.68, 78.970),
                (42.443, 15733.6, 3.817, .8596, 22.78, 81.17, 80.985)]
    assert printed(0) == [list(t) for t in expected]
    digits = (3, 1, 3, 4, 2, 2, 3)
    print("Table 10 (8 pairs):", *KEYS)
    for mode, target in zip(MODES, expected):
        values = [metric(mode, k) for k in KEYS]
        for x, y, d in zip(values, target, digits):
            assert abs(x - y) <= .5 * 10**-d + 1e-10, (mode, x, y)
        print(mode, *(f"{v:.{d}f}" for v, d in zip(values, digits)))
        assert mean(int(ix[s, mode]["position"]) for s in PAIRS[:8]) == 3.5
    for a, b, gains in (("K20", "INT8C", (7, 7)), ("P32", "K32", (4, 5))):
        wins = tuple(sum(float(ix[s, a][k])*sign > float(ix[s, b][k])*sign for s in PAIRS[:8])
                     for k, sign in (("mae", -1), ("contour", 1)))
        assert wins == gains
        print(a, "vs", b, "MAE reduction %", 100*(1-metric(a,"mae")/metric(b,"mae")),
              "contour gain", metric(a,"contour")-metric(b,"contour"), "wins", wins)

    print("Table 11: MAE, contour by topic and weighting")
    for name, seeds in [*GROUPS.items(), ("six", PAIRS[2:8]), ("nine", PAIRS), ("equal5", None)]:
        def score(m, k):
            return metric(m, k, seeds) if seeds else mean(metric(m, k, g) for g in GROUPS.values())
        print(name, *(f"{m} {score(m,'mae'):.4f} {score(m,'contour'):.2f}" for m in MODES))
    assert printed(1) == [[round(metric(m, "mae", seeds), 3) for m in MODES]
                          for seeds in GROUPS.values()]
    close(metric("K20", "mae", PAIRS), 3.7666, 4)
    close(metric("P32", "mae", PAIRS), 3.7695, 4)

    windows = load("windows", 24)
    print("Table 12: contour in fixed regions")
    for r in rows + windows:
        assert isclose(float(r["contour"]), mean(float(r["f1_"+s]) for s in ("1", "2", "4")))
    region_scores = []
    for name in dict.fromkeys(r["window"] for r in windows):
        group = [r for r in windows if r["window"] == name]
        assert len({tuple(r[k] for k in ("seed", "x", "y", "w", "h")) for r in group}) == 1
        assert {r["mode"] for r in group} == set(MODES)
        by_mode = {r["mode"]: round(float(r["contour"]), 2) for r in group}
        region_scores.append([by_mode[m] for m in MODES])
        print(name, *(f"{r['mode']} {float(r['contour']):.2f}" for r in group))

    assert printed(2) == region_scores
    release = json.loads((DATA / "h3_release.json").read_text(encoding="utf8"))
    cuts = {f"s{s}_l{l}.pt" for s, l in product((0, 2, 5), (0, 12, 25, 37, 49))}
    modes = ("K20", "P32")
    assert len(release["slices"]) == 30 and len(release["sampler"]) == 4
    assert {(r["file"], r["mode"]) for r in release["slices"]} == set(product(cuts, modes))
    assert all(r["mismatch"] == 0 and r["n"] == 8*16384*128 for r in release["slices"])
    assert {(r["seed"], r["mode"]) for r in release["sampler"]} == set(product((370102, 370106), modes))
    for r in release["sampler"]:
        source = ix[r["seed"], r["mode"]]
        assert r["calls"] == 300 and r["engine"] == "Triton"
        assert r["scene"] == source["scene"] and r["latent_sha256"] == source["latent_sha256"]
    example = release["workflow"]
    assert example["text_equal"] and example["latent_match"] and example["calls"] == 300
    assert example["latent"] == ix[370102, "K20"]["latent_sha256"]
    assert example["differing_channels"] == 0
    print(release["version"], "recorded matches: 30 sampled key tensors, 4 final latents.")


if __name__ == "__main__":
    check_six()
