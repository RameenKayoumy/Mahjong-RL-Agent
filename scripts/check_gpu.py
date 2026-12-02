"""Require a functioning JAX GPU and report the device used for a compiled operation."""
import sys
from importlib.metadata import PackageNotFoundError, version

import jax
import jax.numpy as jnp


def main():
    print(f"Python {sys.version.split()[0]}, JAX {jax.__version__}, "
          f"jaxlib {version('jaxlib')}, MahJax {version('mahjax')}", flush=True)
    try:
        devices = jax.local_devices()
    except (RuntimeError, AssertionError) as error:
        detail = str(error) or "No JAX backend was registered for the requested platform."
        raise SystemExit("JAX could not initialize the allocated device. Check the node's "
                         f"NVIDIA driver and requirements-gpu.txt environment.\n{detail}") from None
    device = devices[0]
    if device.platform not in ("gpu", "cuda"):
        raise SystemExit(f"GPU required. JAX selected {device.platform} ({device.device_kind}). "
                         "Check your allocation and CUDA-enabled Linux environment.")
    for package in ("jax-cuda12-plugin", "nvidia-cudnn-cu12"):
        try:
            print(f"{package} {version(package)}", flush=True)
        except PackageNotFoundError:
            pass  # The site may supply its CUDA libraries through modules.
    x = jax.device_put(jnp.eye(32, dtype=jnp.float32), device)
    result = jax.jit(lambda a: (a @ a).sum())(x)
    if result.device != device or float(result) != 32:
        raise RuntimeError("Compiled GPU arithmetic check failed")
    print(f"JAX GPU ready: {device.device_kind} ({device}), "
          f"{len(devices)} visible device(s); one GPU per trainer.", flush=True)


if __name__ == "__main__":
    main()
