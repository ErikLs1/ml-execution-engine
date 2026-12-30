# ML Execution Engine

C++ project that explores how machine learning models are
actually executed on hardware: from running a pretrained model through an established
runtime, to writing my own tensor operations, CPU parallelism, CUDA kernels, a small
transformer inference engine and, eventually, a minimal graph optimizer.

## Setup (macOS)

```bash
brew install cmake onnxruntime opencv
python3.14 -m venv .venv && .venv/bin/pip install onnxruntime numpy pillow   # onnxruntime has no Python 3.15 build yet
```

Download the model:

```bash
mkdir -p models data
curl -L -o models/mobilenetv2-12.onnx https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx
curl -L -o models/imagenet_classes.txt https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt
```

Put a photo at `data/dog.jpg`, then make the Python reference the tests compare against:

```bash
.venv/bin/python python/reference.py data/dog.jpg
```

## Build and run

```bash
cmake -S . -B build && cmake --build build
./build/ml-execution-engine --model=models/mobilenetv2-12.onnx --labels=models/imagenet_classes.txt --top=3 data/dog.jpg
```

## Test

```bash
ctest --test-dir build --output-on-failure   # all
ctest --test-dir build -L unit               # only unit
ctest --test-dir build -L integration        # only integration
```

With sanitizers (finds memory bugs, ~2× slower):

```bash
cmake -S . -B build-asan -DENABLE_SANITIZERS=ON && cmake --build build-asan && ctest --test-dir build-asan
```

## References
TODO

## AI Usage
TODO
