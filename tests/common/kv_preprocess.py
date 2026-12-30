# Copyright (c) 2027, Minghua Shen.

"""End-to-end KV preprocessing allocation checks for Ascend 910."""

from importlib import import_module

import pytest
import torch
import torch_npu


def check_kv_preprocess_allocation(package):
    npu = torch_npu.npu
    if "Ascend910" not in npu.get_device_name():
        pytest.skip("KV preprocessing targets Ascend 910")
    if npu.mem_get_info()[0] < (1 << 30):
        pytest.skip("Insufficient free NPU memory for isolated KV allocation tests")
    # Isolate the allocator limit and OOM counters from other tests on this worker.
    torch.multiprocessing.spawn(
        _run_allocation_cases, args=(package, npu.current_device()), nprocs=1
    )


def _run_allocation_cases(_rank, package, device):
    npu = torch_npu.npu
    npu.set_device(device)
    fa = import_module(package)
    q = torch.zeros(1, 4353, 16, 128, device="npu", dtype=torch.float16)
    k = torch.zeros(1, 32768, 16, 128, device="npu", dtype=torch.float16)
    v = torch.ones_like(k)

    # Leave room for the output and workspace, but no 128 MiB NZ buffer.
    npu.synchronize()
    npu.empty_cache()
    total = npu.get_device_properties(device).total_memory
    limit = npu.memory_reserved() + (160 << 20)
    npu.set_per_process_memory_fraction(limit / total, device)

    # Check the noncausal and causal reuse thresholds one token on either side.
    # At Sq=2112 causal visibility is exactly 15.5 scans and rounds up to 16.
    for causal, cases in (
        (False, ((2047, 0), (2048, 1), (2049, 1))),
        (True, ((2111, 1), (2112, 1), (2113, 0))),
    ):
        for sq, expected_ooms in cases:
            _check_allocation(fa.flash_attn_func, q[:, :sq], k, v, expected_ooms, causal=causal)

    # Packed KV lengths are 12288 and 20480. Hold the longer Q fixed and
    # vary the shorter Q across the estimated 15.5-scan threshold.
    cu_k = torch.tensor([0, 12288, 32768], dtype=torch.int32, device="npu")
    for causal, max_q, threshold in ((False, 2048, 1920), (True, 2304, 2048)):
        for sq in (threshold - 1, threshold, threshold + 1):
            cu_q = torch.tensor([0, sq, sq + max_q], dtype=torch.int32, device="npu")
            _check_allocation(
                fa.flash_attn_varlen_func,
                q[0, : sq + max_q],
                k[0],
                v[0],
                expected_ooms=int(sq >= threshold),
                causal=causal,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=max_q,
                max_seqlen_k=20480,
            )

    # Allow K to succeed and verify it is released when V fails.
    npu.empty_cache()
    npu.set_per_process_memory_fraction((limit + k.nbytes) / total, device)
    _check_allocation(fa.flash_attn_func, q[:, :2048], k, v, expected_ooms=1, expected_buffers=1)


def _check_allocation(flash_attn_func, q, k, v, expected_ooms, expected_buffers=0, **kwargs):
    npu = torch_npu.npu
    npu.synchronize()
    npu.empty_cache()
    npu.reset_peak_memory_stats()
    before = npu.memory_allocated()
    ooms = npu.memory_stats()["num_ooms"]

    out = flash_attn_func(q, k, v, **kwargs)
    npu.synchronize()
    peak = npu.max_memory_allocated() - before
    assert npu.memory_stats()["num_ooms"] - ooms == expected_ooms, (
        f"Q={q.shape}, causal={kwargs.get('causal', False)}"
    )
    # Output and workspace together are smaller than one NZ buffer for this shape.
    assert peak // k.nbytes == expected_buffers
    assert npu.memory_allocated() - before < k.nbytes
    # Zero logits give uniform attention over all-one values.
    torch.testing.assert_close(out.cpu(), torch.ones_like(q, device="cpu"))
