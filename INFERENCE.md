# RGB + events inference

The model sees every third RGB frame, starting at frame 0, and uses events up to each prediction time. It returns a pose at every frame, including frames where RGB is withheld.

## Setup

Install the dependencies in a Python 3.11+ environment. For a GPU, use a CUDA build of PyTorch compatible with your driver.

```bash
python -m pip install -r requirements.txt
python -m evubody --help
```

Keep the directory names and capitalization shown below. For a single run, download the weights and input files for just that subset. If your weights live elsewhere, pass the parent of the lowercase subset folders with `--weights`.

```text
checkpoints/
├── interact/model.safetensors
└── oakink2/model.safetensors
data/
├── metadata.json
├── Interact/
│   ├── index/manifest.json
│   ├── RGB/20260907_154308.mp4
│   ├── Event/20260907_154308.h5
│   └── Skeleton/20260907_154308.npz
└── OakInk2/
    ├── index/manifest.json
    ├── RGB/
    ├── Event/
    └── Skeleton/
```

Each row of `manifest.json` under `sequences` gives the three paths relative to its subset directory. Inference reads camera intrinsics, frame timestamps and event cutoffs from the NPZ file. You can verify the downloaded files with the model repository's `SHA256SUMS`.

## One sequence

Run these commands from the repository root. The examples use the first Interact test sequence and the first OakInk2 sequence in the manifest.

```bash
python -m evubody --data ./data --subset Interact --frames 16
python -m evubody --data ./data --subset OakInk2 --frames 16
```

The default OakInk2 sequence is `scene_01__A001++seq__07bb164dc3d3873d6389__2023-04-27-20-45-29`. To process another recording, pass its `--sequence` ID. Omit `--frames` to process the entire recording.

```bash
python -m evubody --data ./data --subset Interact --sequence 20260907_154308 --output ./outputs
```

The default device is CUDA when available, otherwise CPU. Inference uses FP32 by default. Use `--bf16` for BF16 autocast on supported CUDA devices. Reduce `--clip-size` from 96 if memory is limited. Each clip includes up to 32 earlier frames for context.

### Output

Each run writes `outputs/<subset>/<sequence_id>.npz`. Choose another output directory to keep earlier predictions for the same sequence.

| Array | Shape | Meaning |
| --- | --- | --- |
| `joints3d` | (T, 57, 3) | Predicted XYZ in metres, in the RGB camera frame |
| `frame_index` | (T,) | Zero-based position in the video |
| `rgb_pts_us` | (T,) | Video presentation time in microseconds |
| `rgb_retained` | (T,) | True if RGB was available to the model at this frame |

The first 15 points describe the upper body, followed by 21 left-hand and 21 right-hand points. Each wrist appears in both the body and hand arrays.

## Acknowledgments

The RGB backbone uses the ViT-H architecture and initialization from [SMPLest-X](https://github.com/MotrixLab/SMPLest-X). See the [upstream license](https://huggingface.co/waanqii/SMPLest-X/blob/main/LICENSE) for its non-commercial terms. No body mesh files are required.
