"""Inspect the published plan or render one 4K H3 case with local ComfyUI weights.

There are no network requests or server submissions in this script. Default
operation is a plan preview. This is a numerical replay, not a timing harness.
"""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODES = ("OFF", "INT8C", "K20", "S20", "Q20", "K32", "P32")


def plan():
    prompts = json.loads((HERE / "data/h3_prompts.json").read_text(encoding="utf8"))
    with (HERE / "data/h3_six.csv").open(encoding="utf8", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["serial"]))
    cases = {}
    for r in rows:
        seed = int(r["seed"])
        item = cases.setdefault(seed, dict(scene=r["scene"], prompt=prompts[r["scene"]],
                                         hashes={"OFF": None}))
        assert r["scene"] == item["scene"] and r["mode"] not in item["hashes"]
        item["hashes"][r["mode"]] = r["latent_sha256"]
    assert len(cases) == 9 and all(set(x["hashes"]) == set(MODES) for x in cases.values())
    return cases


def attach(mp, mode):
    from afkv import h3
    if mode in h3.MODES:
        branch = h3.apply_h3(mp, mode)
        return branch, branch.model_options["transformer_options"].get("optimized_attention_override")

    import h3_controls
    import torch

    class Control:
        applied = 0
        layout = None
        phase = None

        def __call__(self, fn, q, k, v, heads, **kw):
            layout = kw.get("transformer_options", {}).get("minimax_h3_layout")
            if layout is None or q.shape[2] != layout.seq_len:
                return fn(q, k, v, heads, **kw)
            span = h3.target(layout)
            if (not span or span[2:] != (128, 128) or kw.get("mask") is not None
                    or q.shape != k.shape or v.shape != k.shape or k.dtype != torch.bfloat16):
                raise ValueError("Requires single-image 4096 x 4096 H3 BF16 attention")
            start, end = span[:2]
            if layout is not self.layout:
                freq = mp.model.diffusion_model.rope.inv_freq
                self.phase = h3_controls.tables(mode, layout, freq, k.device)
                self.layout = layout
            h3_controls.reconstruct(mode, k.transpose(1, 2)[:, start:end],
                                    q.transpose(1, 2)[:, start:end], self.phase)
            self.applied += 1
            return fn(q, k, v, heads, **kw)

    branch = mp.clone()
    opt = branch.model_options.setdefault("transformer_options", {})
    if opt.get("optimized_attention_override") is not None:
        raise RuntimeError("Use a clean H3 model with no attention override")
    hook = Control()
    opt["optimized_attention_override"] = hook
    return branch, hook


def render(args, item):
    comfy_root = args.comfy_root.resolve()
    if not (comfy_root / "comfy/ldm/minimax/model.py").is_file():
        raise ValueError("Pass the ComfyUI directory containing comfy/ and nodes.py")
    sys.path[:0] = [str(comfy_root), str(ROOT), str(HERE)]
    if args.dynamic_vram:
        # The measured Windows installation used ComfyUI DynamicVRAM.
        import comfy_aimdo.control as ctl
        ctl.init(simple_vram_headroom=None, nvml_pressure=True)
    import numpy as np
    import torch
    import nodes
    import comfy.model_management as mm
    if args.dynamic_vram:
        import comfy.model_patcher
        import comfy.memory_management
        if not ctl.init_devices((d.index, 0) for d in mm.get_all_torch_devices()):
            raise RuntimeError("DynamicVRAM initialization failed")
        ctl.set_log_warning()
        comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
        comfy.memory_management.aimdo_enabled = True
    from PIL import Image
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning
    from comfy_extras.nodes_custom_sampler import (
        RandomNoise, KSamplerSelect, BasicGuider, BasicScheduler, SamplerCustomAdvanced,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Rendering requires CUDA and the ComfyUI Python environment")
    workflow = json.loads((ROOT / "examples/AFKV_H3_Image_4K.api.json").read_text(encoding="utf8"))
    unet = args.unet or str(Path(workflow["1"]["inputs"]["unet_name"].replace(chr(92), "/")))
    clip_name = args.clip or workflow["3"]["inputs"]["clip_name"]
    vae_name = args.vae or workflow["4"]["inputs"]["vae_name"]
    path = args.out / f"{item['scene']}_{args.seed}_{args.mode}.png"
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(f"Use another output directory to preserve {path.stem}")
    path.parent.mkdir(parents=True, exist_ok=True)

    def release():
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    with torch.inference_mode():
        clip, = nodes.CLIPLoader().load_clip(clip_name, "minimax")
        cond, latent = MiniMaxH3ImageConditioning.execute(clip, item["prompt"], 4096, 4096).result
        del clip
        release()
        mp, = nodes.UNETLoader().load_unet(unet, "default")
        branch, hook = attach(mp, args.mode)
        guider = BasicGuider.execute(branch, cond).result[0]
        sigmas = BasicScheduler.execute(branch, "simple", 6, 1.).result[0]
        noise = RandomNoise.execute(args.seed).result[0]
        sampler = KSamplerSelect.execute("euler").result[0]
        samples = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent).result[0]
        calls = getattr(hook, "applied", 0)
        if calls != (0 if args.mode == "OFF" else 300):
            raise RuntimeError(f"Unexpected number of image key interventions: {calls}")
        digest = hashlib.sha256(samples["samples"].cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
        del mp, branch, hook, guider, cond
        release()
        vae, = nodes.VAELoader().load_vae(vae_name)
        pixels = nodes.VAEDecode().decode(vae, samples)[0].cpu().numpy()
        pixels = pixels.reshape(4096, 4096, 3)
        if not np.isfinite(pixels).all():
            raise ValueError("Non-finite decoded image")
        Image.fromarray(np.rint(np.clip(pixels, 0, 1)*255).astype(np.uint8)).save(path)
    expected = item["hashes"][args.mode]
    meta = dict(scene=item["scene"], seed=args.seed, mode=args.mode, calls=calls,
                latent_sha256=digest, expected=expected, match=digest == expected if expected else None)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(path, meta)


def main():
    cases = plan()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=list(cases), default=370102)
    p.add_argument("--mode", choices=MODES, default="K20")
    p.add_argument("--comfy-root", type=Path)
    p.add_argument("--out", type=Path, default=Path("h3-output"))
    for arg in ("unet", "clip", "vae"):
        p.add_argument("--"+arg, help="Override the model filename relative to its ComfyUI model folder")
    p.add_argument("--dynamic-vram", action="store_true", help="Use the benchmark DynamicVRAM loader")
    p.add_argument("--render", action="store_true", help="Load weights and render this one case")
    args = p.parse_args()
    if not args.render:
        for seed, case in cases.items():
            print(seed, case["scene"], *case["hashes"])
        return
    if args.comfy_root is None:
        p.error("--render requires --comfy-root")
    render(args, cases[args.seed])


if __name__ == "__main__":
    main()
