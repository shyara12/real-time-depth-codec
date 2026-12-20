# Real-time depth codec

A mug sits in front of a monitor. Another mug is **in a photo** on that monitor.
The depth camera loses sight of the first mug just as a button on the screen
changes state. What should a nonvisual interface receive?

This is an encoding experiment for blind and low-vision accessibility research.
It keeps physical depth, screen controls and depicted content separate, then sends
only what changed. The receiver reconstructs observations, not pixels or sound.

**Research prototype.** The stream runs on recorded or synthetic inputs. No live
camera, real-time deadline, object tracker, sensory output or navigation safety
has been demonstrated. No accessibility study has been conducted.

## Try it offline

Python 3.12, no packages or account required. From the repository root:

```sh
python3 -m depthcodec encode < data/desk.jsonl
python3 -m depthcodec encode < data/desk.jsonl | python3 -m depthcodec decode
python3 -m unittest discover -s tests
```

The [three synthetic snapshots](data/desk.jsonl) start with a mug at 690 mm
and a monitor at 1260 mm along the camera's optical axis. The next packet
replaces the mug's depth with `unknown` and changes `Mute` to pressed. The
last packet removes the physical mug, leaving the photo unchanged. Removal
means the source stopped reporting it, not proof it left the room.

The three compact JSON lines take 1,038 bytes as packets versus 1,768 bytes
as snapshots (UTF-8 with LF). That example has mostly static nodes. A noisy
depth grid can cost **more** as deltas than as full frames.

## What the stream preserves

- A snapshot has `stream`, increasing integer `seq`, nondecreasing `t_ms`
  and `nodes` keyed by source-assigned IDs. Use one stream per encoder/decoder
  pair. Treat the previous snapshot as immutable. IDs do not identify people
  or persist across sessions.
- Every node carries `source`, `space` and normalized `bounds` in
  `[left, top, right, bottom]` order, with origin at top left. Physical bounds
  are in the camera image, UI bounds in the viewport, depicted bounds in their
  parent image. A `parent` connects nodes, **not** coordinate systems.
- Only `physical` nodes carry `depth`. `measured_z_mm`, `reference_z_mm`
  (synthetic) and `estimated_z_mm` are positive axial Z, not distance along
  a viewing ray. `relative_near` is unitless; higher means nearer **within
  one prediction**. `unknown` has no value. Pixel support is not confidence.
- `ui` nodes can include `role`, `label` and `states`. `depicted` nodes must
  reference a UI container. The desk fixture supplies these links manually;
  the codec does not infer them from a photo.
- Version `v:1` keyframes carry a whole snapshot. Deltas specify `base`
  (previous sequence), `put` (whole nodes, never field merges) and `remove`
  (IDs). The CLI sends a keyframe every 30 records. An invalid chain stops
  the CLI; a streaming caller can resume with `decode(next_keyframe)`.
  No missing changes are guessed. Transport, expiry and tracking are out of scope.

## Reproduce the experiments

The optional experiments run locally. The download step fetches about 103 MB
of external research inputs, verifies SHA-256 and caches them in `.data/`.
Check upstream terms before use. Chromium is a separate Playwright download.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/requirements.txt
python -m unittest tests.test_codec experiments.test_depth
python -m experiments.assets
python -m experiments.depth > .data/run.json
diff -u data/depth-baseline.json .data/run.json
python -m playwright install chromium --only-shell
python -m experiments.screen
```

Replay any adapter through the same decoder. The replay timestamps are
illustrative, not capture times or inference latency. Tile IDs denote fixed
image locations, not tracked objects.

```sh
python -m experiments.depth --emit TUM --reference | python -m depthcodec decode
python -m experiments.depth --emit Redwood | python -m depthcodec decode
python -m experiments.screen --emit | python -m depthcodec decode
```

### 1. Does the model put the nearer region first?

[Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2)
receives only RGB: 686 x 518 bicubic, ImageNet normalization, float32 NCHW,
ONNX Runtime CPU, bicubic scores back to 640 x 480. The reference samples
come from Open3D: five views of [one synthetic Redwood room](https://www.open3d.org/html/python_api/open3d.data.SampleRedwoodRGBDImages.html)
and [one real TUM image](https://www.open3d.org/docs/latest/tutorial/geometry/rgbd_image.html).
Redwood uses mm; TUM uses 5000 units/m and this trial excludes Z >= 4 m.
Zero is invalid.

For evaluation only, keep 40 x 40 tiles with at least 80% valid Z. Take both
medians at the same valid pixels. Compare unordered tile pairs **within each
frame** by absolute Z gap. Skip gaps under 20 mm. A larger near score must
correspond to smaller Z; ties count as errors. The RGB replay never masks its
output with reference data.

| Reference gap | Redwood correct / total | TUM correct / total |
| --- | ---: | ---: |
| 20 to <100 mm | 3,763 / 5,149 | 794 / 1,128 |
| 100 to <500 mm | 19,501 / 23,996 | 3,829 / 3,970 |
| >=500 mm | 15,504 / 20,018 | 2,145 / 2,175 |

**Failure worth inspecting:** in Redwood frame 0, tile 49 at 2,465 mm scored
3.759, ahead of tile 107 at 1,201 mm scoring 3.006. The model reversed a
1,264 mm gap. A more precise codec cannot repair that mistake.

### 2. How many distinctions disappear when scores are rounded?

Quantize each retained median to the nearest of 16 or 256 evenly spaced levels
between the frame's minimum and maximum pixel scores. Of 56,436 previously
distinct eligible pairs, **6,803 became ties at 4 bits; 395 at 8 bits**.
This includes originally wrong orderings. It measures information loss, not
user performance, and does not change the default JSON wire format.

The [per-frame baseline](data/depth-baseline.json) records counts as
`[correct, total]` in table order, invalid reference pixels, retained tiles,
distinct pairs and new ties. Pairs share tiles and frames share a scene.
These are two scenes, not 56,436 independent trials. CPU kernels and library
versions can affect near-ties.

### 3. Can the pixels stay identical when the interface changes?

The [offline Chromium trial](experiments/screen.py) toggles `aria-pressed`
without changing CSS. The PNGs are byte-identical, but the accessibility tree
changes. The first delta updates only `Mute`. Opening a dialog then removes
the background controls and exposes `Review`, its two buttons and focus on
`Cancel`. This fixture tests exposed semantics, not arbitrary screen recognition.

## Sources and boundaries

The [pinned inputs](experiments/assets.py) include an
[ONNX conversion](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d)
and two [Open3D sample archives](https://github.com/isl-org/open3d_downloads).
Weights, third-party images and browser binaries are not redistributed.
The desk scene is original synthetic data; the baseline contains measurements.

Related work: [The vOICe](https://www.seeingwithsound.com/intro.htm) explores
learnable image-to-sound mappings; [McGill IMAGE](https://image.a11y.mcgill.ca/)
separates scene preprocessing from rendering. Neither project's code is used here.
The next research decision is which spatial distinctions matter to blind users,
before choosing a sensory output.
