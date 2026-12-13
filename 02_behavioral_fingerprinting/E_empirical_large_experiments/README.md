# Probex confirmation

The large run shares the reproduction’s implementation, splits and package dependencies.

- [README.md](../D_reproduced_medium_experiments/probex/README.md)
- [muat/confirmatory.py](cross_precision.py)

After separate compute approval, the shared driver calls the cross-precision implementation here:

```sh
modal run experiments/sane/modal_app.py --experiment probex --mode confirmatory --confirm-gpu-approved
```
