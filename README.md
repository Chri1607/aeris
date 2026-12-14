# AERIS

AERIS is an industrial drone perception system for wind-turbine blade inspection. The long-term aim is a complete perception stack: from image handling and detection through tracking, geometry, simulation, and an inspection report a human can review.

This repository currently implements **M01 — Computer Vision Foundations** only.

M01 can load and describe images, convert between BGR and RGB, resize and crop, draw bounding boxes, and run the generic COCO-pretrained YOLO11n detector on a single image. It does not detect blade defects. Crack, corrosion, and other defect classes require a model trained for that task. That training is a later milestone and is not part of this code.

## Environment

- Windows
- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- A project-local virtual environment (`.venv`), created by uv

The detection path runs on CPU. CUDA is not required.

Pinned versions live in `uv.lock`. PyTorch and torchvision are taken from the official CPU wheel index (`https://download.pytorch.org/whl/cpu`), so this environment does not install a CUDA build. On this machine `torch.cuda.is_available()` is false.

| Component | Version |
| --- | --- |
| Python | 3.12.16 |
| uv | 0.13.13 |
| OpenCV (`opencv-python`) | 4.14.0 |
| NumPy | 2.5.5 |
| PyTorch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| Ultralytics | 8.4.235 |
| pytest | 9.2.0 |
| Ruff | 0.17.7 |

The same versions, the test log, and the CPU inference log are recorded in [docs/milestones/M01.md](docs/milestones/M01.md).

## Installation

From the repository root:

```bash
uv sync
```

`uv sync` creates `.venv`, installs the locked runtime and development dependencies, and installs the `aeris` package in that environment. It does not install packages into the system Python.

## Commands

Run these from the repository root.

Print the width, height, channel count, NumPy shape, and dtype of an image:

```bash
uv run aeris inspect --image data/samples/image.jpg
```

Write a deterministic synthetic-image demonstration to `artifacts/demo/`. The shapes and boxes in that demonstration are drawn by hand. They are not model predictions.

```bash
uv run aeris demo
```

Run YOLO11n on one image and save an annotated copy. `--model` is optional. Omit it to use `artifacts/models/yolo11n.pt`.

```bash
uv run aeris detect --image data/samples/image.jpg --output artifacts/predictions/image.jpg --confidence 0.25 --imgsz 640 --device cpu
```

If the detector finds nothing, the command still saves the output image and reports zero detections.

## Tests

The automated tests are offline. They do not download weights, call the network, or use a GPU.

```bash
uv run pytest -q
uv run ruff check .
```

A separate CPU inference check against a real photograph is described in [docs/milestones/M01.md](docs/milestones/M01.md). That check is not part of `pytest`.

## Model weights

The first default `aeris detect` run downloads `yolo11n.pt` into `artifacts/models/` when that file is absent. The download uses the Ultralytics asset downloader and needs network access. Later runs reuse the file.

`--model` must point at a weights file that already exists. A missing custom path is an error; AERIS does not download an arbitrary filename.

Weight files, datasets, and generated images are gitignored.

The photograph used for the CPU smoke test is also gitignored. It is a 1280-pixel-wide Wikimedia thumbnail of Kristoffer Trolle's *Bikes on Frederiksberg Allé in the Rain, Copenhagen, Denmark*, licensed [CC BY 2.0](https://creativecommons.org/licenses/by/2.0). Attribution and the download URL are in [docs/milestones/M01.md](docs/milestones/M01.md). The annotated copy is a local generated file under `artifacts/predictions/`. Publishing that copy still requires the CC BY 2.0 attribution.

## Licensing

This repository does not yet have a project license. One should be added only with an explicit decision by the maintainer.

Third-party terms still apply:

- Ultralytics YOLO, including the YOLO11n code and the pretrained `yolo11n.pt` weights, is distributed under AGPL-3.0. Ultralytics states that use in a project that is not released under AGPL-3.0 requires an Ultralytics enterprise license. That includes closed-source, embedded, and many commercial uses. Confirm the current terms at [ultralytics.com/license](https://www.ultralytics.com/license) before publishing or shipping this project.
- OpenCV is Apache-2.0. The `opencv-python` wheels also ship FFmpeg under LGPLv2.1 and, on some non-headless builds, Qt under LGPLv3. See the `opencv-python` project page for the wheel's third-party license list.
- NumPy is under the BSD-3-Clause license together with other permissive component licenses declared by the project.
- PyTorch and torchvision use the BSD-style PyTorch license.
- pytest and Ruff are MIT.

The COCO images used to train YOLO11n are not included here. COCO images have their own upstream licenses and are not redistributed by AERIS.

## Limitations

- YOLO11n detects the generic COCO classes it was trained on, such as person, car, or bus. A detection of "person" is not a blade finding.
- Nothing in M01 measures cracks, erosion, corrosion, or lightning damage.
- Inference here is one still image on CPU. There is no video path, tracker, camera model, or 3D estimate.
- Box drawing clips coordinates to the image. It does not reject a detection just because part of the box lies outside the frame.

## Roadmap

| Milestone | Scope | State |
| --- | --- | --- |
| M01 | Computer vision foundations | Implemented |
| M02 | Dataset engineering | Not started |
| M03 | Model training | Not started |
| M04 | Model evaluation | Not started |
| M05 | Small object detection | Not started |
| M06 | Real-time video processing | Not started |
| M07 | Multi-object tracking | Not started |
| M08 | Camera calibration and geometry | Not started |
| M09 | Depth estimation and 3D vision | Not started |
| M10 | ROS 2 and Gazebo simulation | Not started |
| M11 | Sensor fusion and spatial localization | Not started |
| M12 | Inspection intelligence and deployment | Not started |

Only M01 exists in this tree. Later milestones are names for future work, not modules in this repository.
