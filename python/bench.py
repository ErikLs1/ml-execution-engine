import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from reference import LABELS, MODEL, preprocess, softmax  # reuse, don't copy

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGES = ["data/dog.jpg", "data/dog1.jpg", "data/dog2.jpg"]
TOP_K = 5

# Which percentiles to report. 0.5 = median (p50), 0.99 = p99. Same as the C++ benchmark.
PERCENTILES = (0.50, 0.90, 0.95, 0.99)


def parse_args(argv: list[str]) -> tuple[list[str], int, int, int]:
    images, runs, warmup, threads = [], 1000, 20, 0
    for arg in argv:
        if arg.startswith("--runs="):
            runs = int(arg.removeprefix("--runs="))
        elif arg.startswith("--warmup="):
            warmup = int(arg.removeprefix("--warmup="))
        elif arg.startswith("--threads="):
            threads = int(arg.removeprefix("--threads="))
        elif arg.startswith("--"):
            sys.exit(f"unknown option: {arg}\n{__doc__}")
        else:
            images.append(arg)
    return images or DEFAULT_IMAGES, runs, warmup, threads


def make_session(threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    if threads > 0:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


def ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def classify_once(session, input_name: str, path: str, times: dict | None) -> int:
    """One full request. If `times` is given, store each stage's time in it."""
    total_start = time.perf_counter()

    t = time.perf_counter()
    x = preprocess(path)
    pre = ms_since(t)

    t = time.perf_counter()
    logits = session.run(None, {input_name: x})[0][0]
    model = ms_since(t)

    t = time.perf_counter()
    probs = softmax(logits)
    top = np.argsort(probs)[::-1][:TOP_K]
    post = ms_since(t)

    if times is not None:
        times["preprocess"].append(pre)
        times["model"].append(model)
        times["postprocess"].append(post)
        times["total"].append(ms_since(total_start))
    return int(top[0])


def print_table(times: dict) -> None:
    headers = [f"p{round(p * 100)}" for p in PERCENTILES] + ["max", "mean"]
    print(f"  {'stage':<12}" + "".join(f"{h:>10}" for h in headers) + "   (ms)")
    for stage, values in times.items():
        v = np.array(values)
        # np.percentile uses linear interpolation, the same as the C++ percentile().
        numbers = [np.percentile(v, p * 100) for p in PERCENTILES] + [v.max(), v.mean()]
        print(f"  {stage:<12}" + "".join(f"{n:>10.3f}" for n in numbers))


def main() -> None:
    images, runs, warmup, threads = parse_args(sys.argv[1:])
    labels = LABELS.read_text().splitlines()

    session = make_session(threads)                 # setup: NOT timed
    input_name = session.get_inputs()[0].name

    print(f"python {platform.python_version()}, onnxruntime {ort.__version__}, numpy {np.__version__}")
    print(f"{platform.machine()} {platform.mac_ver()[0] or platform.platform()}")
    print(f"runs {runs} per image, warm-up {warmup}, threads {threads or 'default'}\n")

    paths = [image if Path(image).is_absolute() else str(ROOT / image) for image in images]

    for i in range(warmup):                         # warm-up ONCE, cycling through all images: NOT measured
        classify_once(session, input_name, paths[i % len(paths)], None)

    for image, path in zip(images, paths):          # measure each image separately -> one table each
        times = {"preprocess": [], "model": [], "postprocess": [], "total": []}
        image_start = time.perf_counter()
        for _ in range(runs):
            top1 = classify_once(session, input_name, path, times)
        throughput = runs * 1000.0 / ms_since(image_start)

        print(f"{image}  ->  {labels[top1]} (class {top1})")
        print_table(times)
        print(f"  throughput: {throughput:.1f} images/s\n")


if __name__ == "__main__":
    main()
