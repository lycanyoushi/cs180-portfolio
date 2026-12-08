"""Reproduce the CS180 alignment experiments and save images, offsets, and timing.

Examples:
  python main.py --suite --resume
  python main.py --input data/harvesters.tif --metric ncc
  python main.py --input data/emir.tif --features gradient
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from PIL import Image, __version__ as pillow_version
import scipy
import skimage
from alignment import Settings, align_channels, compose_rgb, load_channels

ROOT = Path(__file__).resolve().parent
DISPLAY_MARGIN = 0.04


def execution_fingerprint():
    """Identify the implementation and runtime that produced cached outputs."""
    sources = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
               for name in ("alignment.py", "main.py")}
    runtime = {"python": platform.python_version(), "numpy": np.__version__,
               "scipy": scipy.__version__, "scikit_image": skimage.__version__,
               "pillow": pillow_version, "system": platform.system()}
    payload = {"sources": sources, "runtime": runtime}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return {"sha256": digest, **payload}


def to_image(rgb):
    return Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def save_preview(image, destination, longest_side=1400):
    preview = image.copy()
    preview.thumbnail((longest_side, longest_side), Image.Resampling.LANCZOS)
    preview.save(destination, quality=90, subsampling=0)


def run_image(path, output_dir, *, settings=None, method="pyramid", resume=False):
    path, output_dir = Path(path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = settings or Settings()
    key = f"{path.stem}_{method}_{settings.metric}_{settings.features}"
    result_path = output_dir / f"{key}.result.json"
    input_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    fingerprint = execution_fingerprint()
    if resume and result_path.exists():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if (existing.get("execution_fingerprint") == fingerprint
                and existing["settings"] == asdict(settings) and existing["input_sha256"] == input_hash
                and all((output_dir / name).exists() for name in existing["files"].values())):
            print(f"Reused {key}", flush=True)
            return existing
    start = perf_counter()
    blue, green, red = load_channels(path)
    load_seconds = perf_counter() - start
    result = align_channels(blue, green, red, settings=settings, method=method)
    rgb, bounds = compose_rgb(blue, green, red, result["green_dy_dx"], result["red_dy_dx"])
    aligned = to_image(rgb)
    del rgb
    files = {"full": f"{key}.jpg", "preview": f"{key}_preview.jpg",
             "before": f"{key}_before.jpg", "detail": f"{key}_detail.jpg"}
    aligned.save(output_dir / files["full"], quality=92, subsampling=0)
    # Fixed presentation trim; never used as an automatic-cropping extension.
    w, h = aligned.size
    my, mx = int(h * DISPLAY_MARGIN), int(w * DISPLAY_MARGIN)
    display_box = (mx, my, w-mx, h-my)
    save_preview(aligned.crop(display_box), output_dir / files["preview"])
    # Save a central detail at original pixel resolution for alignment inspection.
    side = min(900, w, h)
    x, y = max(0, (w-side)//2), max(0, int(h*0.42)-side//2)
    y = min(y, h-side)
    aligned.crop((x, y, x+side, y+side)).save(output_dir / files["detail"], quality=94, subsampling=0)
    y0, y1, x0, x1 = bounds
    before = to_image(np.stack((red[y0+my:y1-my, x0+mx:x1-mx],
                               green[y0+my:y1-my, x0+mx:x1-mx],
                               blue[y0+my:y1-my, x0+mx:x1-mx]), axis=-1))
    save_preview(before, output_dir / files["before"])
    try:
        source = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        source = path.name
    result.update({"name": path.stem, "key": key, "source_file": source,
                   "input_sha256": input_hash, "input_bytes": path.stat().st_size,
                   "input_group": "additional" if path.parent.name == "extra" else "provided",
                   "common_bounds_y0_y1_x0_x1": list(bounds), "display_margin_fraction": DISPLAY_MARGIN,
                   "load_seconds": load_seconds, "total_seconds": perf_counter()-start,
                   "files": files, "generated_utc": datetime.now(timezone.utc).isoformat(),
                   "execution_fingerprint": fingerprint, "runtime": fingerprint["runtime"]})
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{key}: G(x,y)={result['green_xy']} R(x,y)={result['red_xy']} "
          f"alignment={result['alignment_seconds']:.2f}s total={result['total_seconds']:.2f}s", flush=True)
    return result


def discover_images(directory):
    return sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".tif", ".tiff", ".png"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--suite", action="store_true", help="Run all required experiments plus the Emir edge-feature extension")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed outputs")
    parser.add_argument("--method", choices=["single", "pyramid"], default="pyramid")
    parser.add_argument("--metric", choices=["l2", "ncc"], default="ncc")
    parser.add_argument("--features", choices=["intensity", "gradient"], default="intensity")
    parser.add_argument("--coarse-radius", type=int, default=15)
    parser.add_argument("--refine-radius", type=int, default=3)
    parser.add_argument("--smallest-side", type=int, default=300)
    parser.add_argument("--crop-fraction", type=float, default=0.10)
    args = parser.parse_args()
    base = dict(coarse_radius=args.coarse_radius, refine_radius=args.refine_radius,
                smallest_side=args.smallest_side, crop_fraction=args.crop_fraction)
    jobs = []
    if args.suite:
        provided = discover_images(args.data)
        extra = discover_images(args.data / "extra") if (args.data / "extra").exists() else []
        if len(provided) != 14 or len(extra) < 3:
            parser.error("The suite needs the 14 supplied images and >=3 extras; run fetch_extra.py first")
        for p in provided:
            if p.suffix.lower() in {".jpg", ".jpeg"}:
                for metric in ("l2", "ncc"):
                    jobs.append((p, "single", Settings(metric=metric, **base)))
        jobs.extend((p, "pyramid", Settings(**base)) for p in [*provided, *extra])
        jobs.append((args.data / "emir.tif", "pyramid", Settings(features="gradient", **base)))
    elif args.input:
        jobs = [(p, args.method, Settings(metric=args.metric, features=args.features, **base)) for p in args.input]
    else:
        parser.error("Choose --suite or --input IMAGE [IMAGE ...]")
    for index, (path, method, settings) in enumerate(jobs, 1):
        print(f"[{index}/{len(jobs)}] {path.name} / {method} / {settings.metric} / {settings.features}", flush=True)
        run_image(path, args.output, settings=settings, method=method, resume=args.resume)
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.output.glob("*.result.json"))]
    (args.output / "results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} experiment records to {args.output / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
