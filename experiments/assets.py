"""Fetch opt-in research inputs. Do not extract or commit third-party archives."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / ".data"
OPEN3D = "https://github.com/isl-org/open3d_downloads/releases/download/"
MODEL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/"
ASSETS = {
    "model.onnx": (
        MODEL + "4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx",
        "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
    ),
    "SampleRedwoodRGBDImages.zip": (
        OPEN3D + "20220301-data/SampleRedwoodRGBDImages.zip",
        "4f161ba04d81cbe628fc69dac20552749f1b255b0090fe51c766e5d02355937b",
    ),
    "SampleTUMRGBDImage.zip": (
        OPEN3D + "20220201-data/SampleTUMRGBDImage.zip",
        "54638be5c83e72ab8335178f8912eb3a15d6fbd64612c4c9950b3e812a52fa07",
    ),
}


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def asset(name):
    path = DATA / name
    if not path.is_file():
        raise FileNotFoundError(f"missing {name}; run python -m experiments.assets")
    verify(path, ASSETS[name][1])
    return path


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, (url, digest) in ASSETS.items():
        if not (DATA / name).exists():
            with tempfile.TemporaryDirectory(dir=DATA) as tmp:
                path = Path(tmp) / name
                with urllib.request.urlopen(url, timeout=90) as src, path.open("wb") as dest:
                    shutil.copyfileobj(src, dest)
                verify(path, digest)
                path.replace(DATA / name)
        print("Verified", asset(name).name)
