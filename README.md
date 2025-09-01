# CoralVision-AI

End-to-end YOLOv11 training setup for coral reef bleaching/object detection. This repo includes ready-to-train folders exported from Roboflow with `data.yaml`, sample pretrained weights, and helper scripts.

- Works on Windows with a Python virtual environment.
- Uses Ultralytics YOLOv11 (n/s/m/l/x) models.
- Dataset layout already matches YOLO format: `images/` + `labels/` with TXT annotations.

## Repo layout

- `Classification_of_Corals.v29i.yolov11/` – dataset + `train_model.py`
- `CoralVision-AI-v1/` – dataset + `data.yaml` + `train_model.py`
- `CoralVision-AI-v2/` – dataset + `data.yaml` + `train_model.py`
- `.venv/` – your Python virtual environment (ignored)
- `runs/` – YOLO training outputs (ignored)

## Requirements

- Windows 10/11
- Python 3.10–3.12 recommended (3.13 may work but some packages lag support)
- Optional: NVIDIA GPU with CUDA 12.x drivers

## Quick start (PowerShell)

```powershell
# 1) Create and activate venv in repo root
py -m venv .venv
. .venv\Scripts\Activate.ps1

# 2) Upgrade pip and install packages
python -m pip install -U pip
pip install -U ultralytics
# Optional: install a specific torch. CPU only:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
# For CUDA, pick the command from https://pytorch.org/get-started/locally/

# 3) Verify
python -c "import ultralytics, torch; print('ultralytics', ultralytics.__version__, 'torch', torch.__version__)"
```

## Pretrained YOLOv11 models

Choose one of: `yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt`, `yolo11l.pt`, `yolo11x.pt`.

- Model list: https://docs.ultralytics.com/tasks/detect/#what-pretrained-models-are-available-in-yolo11
- Roboflow Universe (datasets/models): https://universe.roboflow.com/models/object-detection

Place your chosen `.pt` in the training folder or reference it by name (it will auto-download).

## Dataset structure

Each dataset folder follows:

```
<dataset>/
  data.yaml
  train/
    images/
    labels/
  valid/
    images/
    labels/
  test/            # optional
    images/
    labels/
```

`data.yaml` example (edit paths as needed):

```yaml
names: [bleached, healthy]  # or your class list
nc: 2                       # number of classes
path: .                     # base path (relative to this file)
train: train/images
val: valid/images
# test: test/images         # optional
```

If your images/labels live elsewhere, set `path` to an absolute path or point `train`/`val` directly to folders.

## How to train (two options)

### A) Use the provided Python scripts

Each dataset folder has a `train_model.py`. They typically:

- load a pretrained model (e.g., `yolo11n.pt`),
- read `data.yaml`,
- start training.

From the repo root, activate the venv and run any folder’s script:

```powershell
. .venv\Scripts\Activate.ps1

# Option 1: v1 dataset
python .\CoralVision-AI-v1\train_model.py

# Option 2: v2 dataset
python .\CoralVision-AI-v2\train_model.py

# Option 3: Classification_of_Corals dataset
python .\Classification_of_Corals.v29i.yolov11\train_model.py
```

Tips:
- Update the script’s `model = YOLO("yolo11n.pt")` to your desired size.
- To force CPU: pass `device="cpu"`; for first GPU: `device=0`.
- On Windows, if you see a multiprocessing error, add the guard in the script (see Troubleshooting) or set workers to 0.

### B) Use the Ultralytics CLI directly

Run from inside a dataset folder (so relative `data.yaml` resolves):

```powershell
. .venv\Scripts\Activate.ps1
cd .\CoralVision-AI-v1

# Train
yolo task=detect mode=train model=yolo11n.pt data=data.yaml epochs=100 imgsz=640 device=0

# (Optional) Validate
yolo task=detect mode=val model=runs\detect\train\weights\best.pt data=data.yaml

# (Optional) Export to ONNX
yolo mode=export model=runs\detect\train\weights\best.pt format=onnx
```

Common flags:
- `epochs=100` – training iterations
- `imgsz=640` – input size
- `batch=16` – adjust to your VRAM
- `device=cpu` or `device=0`
- `workers=0` – avoid Windows multiprocessing issues

## Windows multiprocessing note (important)

If you hit this error:

> RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase

Do one (or both) of the following:

1) Ensure your script has the safe entrypoint:

```python
if __name__ == "__main__":
    main()  # where your training code runs
```

2) Disable dataloader workers for Windows:

- In Python script: `model.train(..., workers=0)`
- In CLI: add `workers=0`

This avoids Python multiprocessing spawn issues on Windows.

## Resuming, evaluating, exporting

- Resume: `yolo mode=train resume=True` or in code `model.train(resume=True)`
- Validate: `yolo mode=val model=PATH/TO/best.pt data=data.yaml`
- Export: `yolo mode=export model=PATH/TO/best.pt format=onnx | openvino | torchscript | tflite`

## Best practices

- Start with `yolo11n.pt` for quick iteration; scale up to `s/m/l/x` later.
- Keep `imgsz` at 640 or 768 initially; only increase if necessary.
- Monitor overfitting with validation metrics and early stopping.
- Use `runs/` artifacts (`results.csv`, `confusion_matrix.png`, `pr_curve.png`) to diagnose.

## Troubleshooting

- "Model not found": ensure the `.pt` exists or use a valid YOLOv11 name to auto-download.
- "CUDA out of memory": reduce `batch`, use a smaller model, or set `device=cpu`.
- "multiprocessing RuntimeError" on Windows: see section above; set `workers=0`.
- "FileNotFoundError data.yaml": run commands from within the dataset folder or pass an absolute path to `data.yaml`.

## Acknowledgements

- Ultralytics YOLO: https://github.com/ultralytics/ultralytics
- Roboflow: https://roboflow.com/
