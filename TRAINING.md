# Training EvUBody

Use Python 3.11 or later and run the commands from the repository root. Install a CUDA build of PyTorch for GPU training. The command uses one device and selects CUDA when available.

```bash
python -m pip install -r requirements.txt
python -m evubody.train --help
```

Follow the [dataset layout](INFERENCE.md#setup). The loader selects rows marked `train` in the subset manifest. Each sequence needs its RGB video, event stream and skeleton file. Training uses `joints3d` in metres and masks missing or nonfinite points with `joint_valid`.

## Try one update

This example uses one OakInk2 sequence and the [OakInk2 weights](https://huggingface.co/AobtDAI/EvUBody/tree/main/oakink2). The first command trains on four frames. The second loads the new weights for inference.

```bash
python -m evubody.train --data ./data --subset OakInk2 \
  --sequence scene_01__A001++seq__07bb164dc3d3873d6389__2023-04-27-20-45-29 \
  --init ./checkpoints/oakink2/model.safetensors \
  --clip-size 4 --max-steps 1 --clean-rgb --output ./outputs/example

python -m evubody --data ./data --subset OakInk2 --weights ./outputs/example --frames 4
```

## Train on OakInk2

Omit both initialization options to train from scratch. To start with a pretrained image encoder, pass a compatible SMPLest-X ViT-H encoder state dictionary with `--encoder`. The remaining layers start with new parameters.

```bash
python -m evubody.train --data ./data --subset OakInk2 \
  --encoder ./checkpoints/encoder.pt --epochs 60 \
  --batch-size 8 --clip-size 448 --bf16 --output ./outputs/oakink2_run
```

The encoder loader accepts safetensors or a PyTorch tensor dictionary with an optional `encoder` key. It checks all encoder parameters. See [SMPLest-X](https://huggingface.co/waanqii/SMPLest-X) and the [upstream license](https://huggingface.co/waanqii/SMPLest-X/blob/main/LICENSE).

## Transfer to Interact

Pass the complete OakInk2 model with `--init` to initialize both the encoder and the prediction heads. Each run starts a new optimizer and learning rate schedule. The released checkpoints contain model parameters only.

```bash
python -m evubody.train --data ./data --subset Interact \
  --init ./outputs/oakink2_run/oakink2/model.safetensors \
  --epochs 40 --batch-size 8 --clip-size 448 --bf16 --output ./outputs/interact_run
```

## Memory and outputs

- For a smaller run, start with the defaults of 16 new frames per clip, one clip per update and one epoch. The examples with 448 frames require considerably more memory. The loader adds up to 35 earlier frames for context.
- `--batch-size` accumulates gradients across clips. `--bf16` enables mixed precision on supported CUDA devices. Omit it for FP32. With pretrained weights, `--freeze-encoder` keeps the image encoder fixed.
- Training uses the original RGB exposure plus a darker and a brighter view. `--clean-rgb` uses only the original view. The event stream stays unchanged.
- AdamW uses base learning rates of 0.00001 for the image encoder and 0.0001 for the other layers. The schedule warms up over two epochs, then follows a cosine decay to 10% of the base rates by epoch 40.
- Each epoch updates `<output>/<subset in lowercase>/model.safetensors`. A step limit also triggers a save. Use a new output directory for each run to protect existing weights. Pass that directory to the [inference command](INFERENCE.md#one-sequence) with `--weights`.
