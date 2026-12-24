"""Python reference: run MobileNetV2 on one image.

The C++ engine must later produce the same numbers. This script also saves
the prepared input and the raw output as .bin files for C++ to compare against.

Usage:  .venv/bin/python python/reference.py data/cat.jpg
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "mobilenetv2-12.onnx"
LABELS = ROOT / "models" / "imagenet_classes.txt"
OUT_DIR = ROOT / "data" / "reference"

# ImageNet statistics: every pixel channel is normalized with these.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # R, G, B
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")             # always 3 channels, RGB order

    # 1. Resize so the SHORTER side becomes 256 (keeps the aspect ratio).
    w, h = img.size
    scale = 256 / min(w, h)
    img = img.resize((round(w * scale), round(h * scale)), Image.BILINEAR)

    # 2. Cut out the 224 x 224 square in the middle.
    w, h = img.size
    left, top = (w - 224) // 2, (h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))

    x = np.asarray(img, dtype=np.float32) / 255.0     # shape (224, 224, 3) = HWC, values 0..1
    x = (x - MEAN) / STD                              # normalize each channel
    x = x.transpose(2, 0, 1)                          # HWC -> CHW: (3, 224, 224)
    return x[np.newaxis, ...]                         # add batch: (1, 3, 224, 224) = NCHW


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()                                   # same trick as your C++ softmax
    e = np.exp(z)
    return e / e.sum()


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    labels = LABELS.read_text().splitlines()
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    inp, out = session.get_inputs()[0], session.get_outputs()[0]
    print(f"model input : {inp.name} {inp.shape} {inp.type}")
    print(f"model output: {out.name} {out.shape} {out.type}\n")

    x = preprocess(sys.argv[1])
    print(f"prepared input: shape {x.shape}, {x.dtype}, min {x.min():.3f}, max {x.max():.3f}\n")

    logits = session.run(None, {inp.name: x})[0][0]   # [0] = first output, [0] = first image in batch
    probs = softmax(logits)

    print("top 5:")
    for i in np.argsort(probs)[::-1][:5]:
        print(f"  {labels[i]:<28} {probs[i]:.4f}   (class {i})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    x.astype(np.float32).tofile(OUT_DIR / "input.bin")       # 1*3*224*224 = 150528 floats
    logits.astype(np.float32).tofile(OUT_DIR / "logits.bin")  # 1000 floats
    print(f"\nsaved reference files to {OUT_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()