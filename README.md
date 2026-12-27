# integer-training-check

Does integer-only training give exactly the same model on different computers?

This repo reruns the small language model training from
[Nocklayer](https://github.com/dj-haley/nocklayer) by DJ Haley (MIT licence) and
compares the SHA-256 fingerprints of the weights with the ones its author
published from an Apple A18 Pro.

- `check.py` runs the training on the CPU and compares the starting weights,
  steps 1 to 5, every 50th step up to 300, and the generated sample.
- A second, control run changes the learning rate slightly. Its trained
  fingerprints must all be different, which shows that the check can fail.
- `published.json` is Nocklayer's own report, copied from commit `93bfc7e`.
  Its licence is in `NOCKLAYER_LICENSE`.
- The workflow runs this on Linux (x86 and Arm), Windows and macOS. See the
  Actions tab for results.

## Limits

- CPU only. No GPU is tested.
- One small model (82,624 parameters) and one training setup.
- The integer training method is Nocklayer's work. This repo only checks it.
