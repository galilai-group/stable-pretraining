AMD GPUs (experimental)
=======================

The ROCm build of PyTorch exposes AMD GPUs through ``torch.cuda``, so
``stable-pretraining`` uses the same code path as on NVIDIA GPUs and needs no
separate accelerator. Support is **experimental**: it has **not been validated on
AMD hardware yet**.

Install
-------

Install the ROCm build of PyTorch first, following the `PyTorch instructions
<https://pytorch.org/get-started/locally/>`_, then install ``stable-pretraining``
in the same environment.

Quick start
-----------

The trainer config is the one for any GPU:

.. code-block:: yaml

    trainer:
      accelerator: gpu
      devices: 1
      precision: bf16-mixed

``HIP_VISIBLE_DEVICES`` selects the devices, and DDP with the ``nccl`` backend
runs on RCCL.

Differences from NVIDIA GPUs
----------------------------

- **Attention:** cuDNN is not preferred for scaled dot-product attention, since it
  is NVIDIA-only.
- **HardwareMonitor:** GPU metrics come from ``amdsmi`` instead of ``pynvml``.
  Install the Python package that ships with ROCm (``/opt/rocm/share/amd_smi``).
- **LeJEPA:** ``fused_sigreg=True`` falls back to the standard implementation,
  because the Triton kernel is only enabled on CUDA builds.
