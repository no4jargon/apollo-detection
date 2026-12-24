# Apollo Drone Labeler

Copy this whole folder to your drive. On the GPU machine, open a terminal in the folder. The launcher opens the bundled `drone-chasing-banniuk` sequence at the last saved box. The folder includes the full image sequence, its existing drafts, and SAM 2.1 Tiny weights.

## NVIDIA desktop PC

Use a graphical Windows or Linux x64 desktop with Python 3.12 and a current NVIDIA driver. The first launch downloads CUDA-enabled PyTorch and the other dependencies into a local Python environment on that machine. Allow several gigabytes of free space for setup. The bundled weights, images, and labels stay in this folder. [PyTorch install instructions](https://pytorch.org/get-started/locally/)

On Windows, run this in PowerShell.

```powershell
py -3.12 run_labeler.py
```

On Linux, run this in a terminal. Some distributions package `venv` separately as `python3-venv` or `python3.12-venv`.

```bash
python3.12 run_labeler.py
```

The default uses CUDA 13.2 wheels with an NVIDIA R595-series or newer driver. For a machine with a CUDA 12.8-compatible driver, add `--cuda-build cu128`. For a GPU and driver supported by CUDA 12.6, use `--cuda-build cu126`. Keep the same flag on later launches to reuse that environment. [PyTorch builds](https://pytorch.org/get-started/previous-versions/) · [NVIDIA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

Add `--check` to verify the checkpoint and time five tracked frames from the bundled clip. The check prints its result in the terminal.

## Existing GPU environment or Jetson

If the machine already has a working CUDA PyTorch and torchvision environment, activate it first. It also needs Ultralytics `8.4.224`, NumPy, and GUI-enabled OpenCV. For Jetson, use the PyTorch build that matches its JetPack release. [NVIDIA Jetson PyTorch installation](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)

```bash
python run_labeler.py --existing-env --check
python run_labeler.py --existing-env
```

## Labeling

- Drag a box around the drone. Press **Space** to track forward or pause.
- Press **A** or **D** to step a frame. Use **[** or **]** to jump 15 frames.
- Press **S** on the last good frame to save reviewed boxes through that frame and discard later previews. Redraw where the drone is visible again, then press **Space**.
- Press **X** to clear a box or **Q** to close the window.

To open a different video or image folder, pass its path to the launcher. `--start-frame 500` opens the zero-based position 500. Omit it to resume from the last approved box. Image folders are read in numeric filename order.

```bash
python3.12 run_labeler.py "/path/to/a/video-or-image-folder" --start-frame 500
```

Image sequence drafts are saved in `drone_labels/image_sequences/<folder-name>/`. Each box uses Apollo's `drone` class and normalized `[x_center, y_center, width, height]` coordinates. The JSON filename matches the source image basename. Copy the corresponding subfolder under `drone_labels` back with your work. Use `--output` to choose another draft directory.

The bundled checkpoint is the Ultralytics SAM 2.1 Tiny asset based on Meta's SAM 2.1. [Checkpoint source](https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_t.pt) · [SAM 2 license](weights/LICENSE-SAM2.txt)
