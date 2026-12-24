# Run the 1920 × 1216 paired-frame pipeline on Jetson

From the extracted portable package, use the three fixed-shape graphs (`paired-1920x1216/engines`) with OpenCV, NumPy and an ONNX Runtime build compatible with your JetPack/CUDA/TensorRT installation. Verify that the runtime lists `TensorrtExecutionProvider` before choosing it.

```sh
python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"
python3 runner/portable_pair.py previous.png current.png --models models --provider tensorrt --out boxes.json --warmup 2 --repeat 10
```

Supply two consecutive 1920 × 1216 images from the same camera. The first run builds its own TensorRT engine cache under `models/.ort-trt-cache`. ORT may assign individual unsupported operations to CUDA or CPU. The driver records the provider list from each session, the three peaks and crop rectangles, decoded boxes in current-image pixels and warm stage timings. Repetitions measure a single in-memory image pair. To check the pipeline on a CPU machine with standard ONNX Runtime, use `--provider cpu`.

The portable directory contains `runner/{portable_pair.py,alignment_roi.py,export_alignment.py,stage2.py}`, `stage2-hrnet/upstream/{seg_prediction_to_items.py,common_utils.py,config.py,LICENSE}` and `models/*.onnx`. PyTorch is only needed to regenerate the ONNX models. A CPU replay of all three graphs (`portable-replay.json`) on the supplied example reproduced all peak and crop coordinates. Its largest difference from the original detection box was 0.000185 pixels. [ONNX Runtime TensorRT provider requirements and engine caching](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)

## Benchmark single stages with trtexec

These commands build standalone TensorRT 10.3 engines. Run them from the directory containing the three ONNX files.

```sh
/usr/src/tensorrt/bin/trtexec --onnx=camflow-backward-576x320.onnx --fp16 --saveEngine=camflow-backward-576x320.engine --skipInference
/usr/src/tensorrt/bin/trtexec --onnx=w32-pair-1920x1216.onnx --fp16 --saveEngine=w32-pair-1920x1216.engine --skipInference
/usr/src/tensorrt/bin/trtexec --onnx=w48-three-pairs-512.onnx --fp16 --saveEngine=w48-three-pairs-512.engine --skipInference
```

To measure warm inference on each engine, run them sequentially.

```sh
/usr/src/tensorrt/bin/trtexec --loadEngine=camflow-backward-576x320.engine --warmUp=2000 --duration=30
/usr/src/tensorrt/bin/trtexec --loadEngine=w32-pair-1920x1216.engine --warmUp=2000 --duration=30
/usr/src/tensorrt/bin/trtexec --loadEngine=w48-three-pairs-512.engine --warmUp=2000 --duration=30
```

The W48 GPU compute time is for the entire batch of three crops. The ONNX files contain FP32 weights. The build flag enables TensorRT to choose FP16 kernels on the target. The existing Apollo Run 6 and 7 camera runner expects a different output format.

| Stage | Input (NCHW, float32) | Outputs |
| --- | --- | --- |
| CamFlow backward | `previous_current`, 1 × 2 × 320 × 576, normalized ROI inputs | `backward_samples`, 1 × 40 × 64 × 2 displacements expressed in native crop pixels |
| W32, full frame | `pair`, 1 × 2 × 1216 × 1920, 0–1 | `probability` at 1 × 1 × 152 × 240 |
| W48, three crops | `pair`, 3 × 2 × 512 × 512, 0–1 | `probability`, `offset`, `size`, `tracking`, `distance`, `above_horizon`, each on a 64 × 64 grid |

Stack the aligned previous grayscale image first and the current grayscale image second. The W32 output already includes the sigmoid. Use its three peak locations to cut the same three 512 × 512 rectangles from both images. W48 also applies sigmoid to its probability output. All other W48 maps are raw, as expected by the crop decoder (`stage2.py`). The distance and above-horizon maps are included for compatibility with that decoder. If a frame yields fewer than three distinct proposals, pad the unused batch slots with zero image pairs and discard those slots' outputs.

The portable runner fits the affine transform to CamFlow output, warps the full previous frame, finds peaks, extracts crops, decodes boxes and suppresses duplicates using CPU NumPy and OpenCV. Its JSON gives each final box a backward tracking offset. Track-ID association across a sequence is a separate step. The PyTorch reference runner (`detect_pair.py`) demonstrates the stages. The detector exporter (`export_pair_detectors.py`) and alignment exporter (`export_alignment.py`) recreate the graphs on the Mac.

The verification reports measure an ONNX Runtime FP32 replay on the Mac. TensorRT FP16 output parity and performance require a separate run on the target Jetson. [TensorRT 10.3 command-line options](https://github.com/NVIDIA/TensorRT/blob/release/10.3/samples/common/sampleOptions.cpp)
