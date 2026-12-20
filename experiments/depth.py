"""Measure near/far ordering and replay either sensor or prediction tiles."""

import argparse
import io
import json
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from PIL import Image

from depthcodec import encode
from .assets import asset


SAMPLES = {"Redwood": "SampleRedwoodRGBDImages.zip", "TUM": "SampleTUMRGBDImage.zip"}
TILE = 40
BANDS = [(20, 100), (100, 500), (500, np.inf)]


def images(dataset):
    with ZipFile(asset(SAMPLES[dataset])) as archive:
        for i in range(5 if dataset == "Redwood" else 1):
            if dataset == "Redwood":
                color, depth = f"color/{i:05d}.jpg", f"depth/{i:05d}.png"
            else:
                color, depth = "TUM_color.png", "TUM_depth.png"
            rgb = Image.open(io.BytesIO(archive.read(color))).convert("RGB")
            z = np.array(Image.open(io.BytesIO(archive.read(depth))), dtype=np.float32)
            if dataset == "TUM":
                z /= 5  # 5000 stored units per metre
                z[z >= 4000] = 0
            if z.shape != (480, 640) or rgb.size != (640, 480):
                raise ValueError("expected a registered 640x480 pair")
            yield rgb, z


def predict(model, rgb):
    resized = rgb.resize((686, 518), Image.Resampling.BICUBIC)
    x = np.asarray(resized, dtype=np.float32) / 255
    x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    batch = x.transpose(2, 0, 1)[None]
    out = model.run(["predicted_depth"], {"pixel_values": batch})[0][0]
    return np.asarray(Image.fromarray(out).resize(rgb.size, Image.Resampling.BICUBIC))


def tiles(values, valid):
    """Keep unknowns in the grid. Bounds are relative to the camera image."""
    h, w = values.shape
    if valid.shape != values.shape or h % TILE or w % TILE:
        raise ValueError("expected aligned, whole tiles")
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            region = np.s_[y:y + TILE, x:x + TILE]
            mask = valid[region] & np.isfinite(values[region])
            count = int(mask.sum())
            value = float(np.median(values[region][mask])) if count >= 0.8 * mask.size else None
            bounds = [x / w, y / h, (x + TILE) / w, (y + TILE) / h]
            yield bounds, value, count


def grid(values, kind, source):
    valid = np.isfinite(values)
    if kind != "relative_near":
        valid &= values > 0
    nodes = {}
    for i, (bounds, value, count) in enumerate(tiles(values, valid)):
        depth = {"kind": "unknown"} if value is None else {"kind": kind, "value": value}
        nodes[f"tile:{i}"] = {
            "space": "physical", "bounds": bounds, "source": source,
            "valid_pixels": count, "depth": depth,
        }
    return nodes


def evaluate(z, scores):
    if z.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("expected a finite prediction for each pixel")
    valid = np.isfinite(z) & (z > 0)
    reference = list(tiles(z, valid))
    prediction = list(tiles(scores, valid))
    keep = [i for i, (_, mm, _) in enumerate(reference) if mm is not None]
    mm = np.array([reference[i][1] for i in keep])
    near = np.array([prediction[i][1] for i in keep])
    a, b = np.triu_indices(len(keep), 1)
    gap = mm[a] - mm[b]
    correct = gap * (near[a] - near[b]) < 0
    counts = []
    for low, high in BANDS:
        within = (low <= abs(gap)) & (abs(gap) < high)
        counts.append([int((within & correct).sum()), int(within.sum())])

    # A monotonic quantizer can lose distinctions (ties), even without reversing order.
    eligible = abs(gap) >= BANDS[0][0]
    distinct = eligible & (near[a] != near[b])
    lost = {}
    for bits in (4, 8):
        span = float(np.ptp(scores))
        codes = np.rint((near - scores.min()) * (2**bits - 1) / span) if span else near
        lost[str(bits)] = int((distinct & (codes[a] == codes[b])).sum())
    return {
        "accepted_cells": len(keep), "unknown_pixels": int((~valid).sum()),
        "counts": counts, "distinct_pairs": int(distinct.sum()), "new_ties": lost,
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", choices=SAMPLES, help="emit JSONL packets instead of scores")
    parser.add_argument("--reference", action="store_true", help="replay reference Z, not RGB inference")
    args = parser.parse_args()
    if args.reference and not args.emit:
        parser.error("--reference requires --emit")
    if not args.reference:
        model = ort.InferenceSession(str(asset("model.onnx")), providers=["CPUExecutionProvider"])
    report = {}
    for dataset in ([args.emit] if args.emit else SAMPLES):
        previous = None
        report[dataset] = []
        for i, (rgb, z) in enumerate(images(dataset)):
            if not args.reference:
                scores = predict(model, rgb)
            if not args.emit:
                report[dataset].append(evaluate(z, scores))
                continue
            if args.reference:
                kind = "reference_z_mm" if dataset == "Redwood" else "measured_z_mm"
                nodes = grid(z, kind, dataset + ":reference")
            else:
                nodes = grid(scores, "relative_near", "Depth-Anything-V2-Small")
            frame = {"stream": dataset, "seq": i, "t_ms": 33 * i, "nodes": nodes}
            print(json.dumps(encode(frame, previous), allow_nan=False), flush=True)
            previous = frame
    if not args.emit:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
