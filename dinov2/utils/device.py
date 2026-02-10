# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Device abstraction layer for supporting both NVIDIA CUDA and Huawei Ascend NPU.

This module provides a unified API that automatically detects the available
accelerator (NPU preferred over CUDA) and dispatches calls accordingly.
"""

from functools import lru_cache

import torch

# Detect NPU availability (torch_npu registers the "npu" device upon import)
try:
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except (ImportError, AttributeError):
    _HAS_NPU = False

_HAS_CUDA = torch.cuda.is_available()


# ──────────────────── Core queries ────────────────────


@lru_cache(maxsize=1)
def get_device_type() -> str:
    """Return the accelerator device type string: ``"npu"`` or ``"cuda"``."""
    if _HAS_NPU:
        return "npu"
    return "cuda"


def get_device() -> torch.device:
    """Return a :class:`torch.device` for the current accelerator."""
    return torch.device(get_device_type())


def is_available() -> bool:
    """Return *True* if any supported accelerator is present."""
    return _HAS_NPU or _HAS_CUDA


def is_npu() -> bool:
    """Return *True* when running on Ascend NPU."""
    return _HAS_NPU


def is_cuda() -> bool:
    """Return *True* when running on NVIDIA CUDA."""
    return _HAS_CUDA and not _HAS_NPU


# ──────────────────── Device management ────────────────────


def device_count() -> int:
    if _HAS_NPU:
        return torch.npu.device_count()
    return torch.cuda.device_count()


def set_device(device_id: int) -> None:
    if _HAS_NPU:
        torch.npu.set_device(device_id)
    else:
        torch.cuda.set_device(device_id)


def current_device() -> int:
    if _HAS_NPU:
        return torch.npu.current_device()
    return torch.cuda.current_device()


def synchronize() -> None:
    if _HAS_NPU:
        torch.npu.synchronize()
    else:
        torch.cuda.synchronize()


# ──────────────────── Memory ────────────────────


def max_memory_allocated() -> int:
    if _HAS_NPU:
        return torch.npu.max_memory_allocated()
    return torch.cuda.max_memory_allocated()


def empty_cache() -> None:
    if _HAS_NPU:
        torch.npu.empty_cache()
    else:
        torch.cuda.empty_cache()


# ──────────────────── Seeding ────────────────────


def manual_seed_all(seed: int) -> None:
    if _HAS_NPU:
        torch.npu.manual_seed_all(seed)
    else:
        torch.cuda.manual_seed_all(seed)


# ──────────────────── Distributed backend ────────────────────


def get_dist_backend() -> str:
    """Return ``"hccl"`` for NPU or ``"nccl"`` for CUDA."""
    if _HAS_NPU:
        return "hccl"
    return "nccl"


# ──────────────────── Mixed precision ────────────────────


def amp_autocast(**kwargs):
    """Return an AMP autocast context manager for the current accelerator."""
    device_type = get_device_type()
    return torch.autocast(device_type=device_type, **kwargs)
