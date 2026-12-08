"""Unit tests for sleep-mode plain tensor static state restore and audit (#51699)."""

from __future__ import annotations

import logging
import unittest
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.sleep_static_state import (
    collect_plain_device_tensors,
    compute_static_state_digests,
    export_static_state,
    import_static_state,
    verify_static_state_digests,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _zero_storage(tensor: torch.Tensor) -> None:
    """Simulate torch_memory_saver unmapping and zero-remapping a tensor's storage."""
    storage = tensor.untyped_storage()
    raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )
    raw.zero_()


class _WeightlessRMSNorm(nn.Module):
    """Minimal reproduction of RMSNorm(has_weight=False) from #47147 / #51699."""

    def __init__(self, hidden_size: int = 8) -> None:
        super().__init__()
        self.weight = torch.ones(hidden_size, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class _NamedPair(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor


@dataclass
class _QuantHelper:
    scale: torch.Tensor
    nested_map: dict


@dataclass(slots=True)
class _SlottedMoEDispatcher:
    expert_ids_per_ep_rank: torch.Tensor
    parent: object = None


class _FakeKVCacheBase:
    pass


class KVCache(_FakeKVCacheBase):
    def __init__(self, tensor: torch.Tensor) -> None:
        self.pool_data = tensor


class AttentionBackend:
    def __init__(self, tensor: torch.Tensor) -> None:
        self.scratch = tensor


class TestSleepStaticStateRestore(unittest.TestCase):
    def test_plain_tensor_zeroed_and_restored_preserving_identity_and_ptr(self):
        model = _WeightlessRMSNorm(hidden_size=16)
        orig_weight = model.weight
        orig_ptr = orig_weight.data_ptr()
        orig_values = orig_weight.clone()

        state = export_static_state(model, include_cpu=True)
        self.assertEqual(len(state["plain_tensors"]), 1)
        self.assertEqual(state["plain_tensors"][0].host_bytes.device.type, "cpu")

        _zero_storage(model.weight)
        self.assertTrue(torch.all(model.weight == 0))

        import_static_state(model, state)
        self.assertIs(model.weight, orig_weight)
        self.assertEqual(model.weight.data_ptr(), orig_ptr)
        self.assertTrue(torch.equal(model.weight, orig_values))

    def test_nested_modules_containers_helpers_slots_and_cycles(self):
        class _ComplexModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = _WeightlessRMSNorm(8)
                self.register_buffer(
                    "cos_sin_cache", torch.arange(12, dtype=torch.float32)
                )
                self.tensor_list = [torch.tensor([1.5, 2.5]), torch.tensor([3.5, 4.5])]
                self.tensor_dict = {
                    "hadamard": torch.arange(16, dtype=torch.float32).reshape(4, 4)
                }
                self.tensor_pair = _NamedPair(
                    torch.tensor([7.0, 8.0]), torch.tensor([9.0, 10.0])
                )
                self.tensor_set = {torch.tensor([11.0, 12.0])}
                self.quant_helper = _QuantHelper(
                    scale=torch.tensor([0.25, 0.5]),
                    nested_map={"lut": torch.arange(6, dtype=torch.int32)},
                )
                self.dispatcher = _SlottedMoEDispatcher(
                    expert_ids_per_ep_rank=torch.tensor(
                        [0, 1, 2, 3], dtype=torch.int64
                    ),
                    parent=self,  # intentional cycle back to module!
                )
                # Mutual cycle between helpers
                self.quant_helper.nested_map["back"] = self.quant_helper

        model = _ComplexModel()
        tracked = [
            model.norm.weight,
            model.cos_sin_cache,
            model.tensor_list[0],
            model.tensor_list[1],
            model.tensor_dict["hadamard"],
            model.tensor_pair.first,
            model.tensor_pair.second,
            next(iter(model.tensor_set)),
            model.quant_helper.scale,
            model.quant_helper.nested_map["lut"],
            model.dispatcher.expert_ids_per_ep_rank,
        ]
        orig_ptrs = [t.data_ptr() for t in tracked]
        orig_clones = [t.clone() for t in tracked]

        state = export_static_state(model, include_cpu=True)
        for t in tracked:
            _zero_storage(t)
            self.assertTrue(torch.all(t == 0))

        import_static_state(model, state)
        for t, ptr, expected in zip(tracked, orig_ptrs, orig_clones):
            self.assertEqual(t.data_ptr(), ptr)
            self.assertTrue(torch.equal(t, expected))

    def test_aliased_storages_and_overlapping_slices_deduplicated(self):
        class _AliasedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                base = torch.arange(1, 21, dtype=torch.float32)
                self.first_half = base[2:10]
                self.second_half = base[6:16]  # overlaps [6:10]
                self.transposed = base[:12].reshape(3, 4).T  # overlaps [0:12]
                self._base = base  # keep alive to verify untouched tail

        model = _AliasedModel()
        # Hide _base behind skip marker so only the three views are collected.
        model._base = None
        orig_first = model.first_half.clone()
        orig_second = model.second_half.clone()
        orig_t = model.transposed.clone()

        state = export_static_state(model, include_cpu=True)
        # All three views share one underlying storage and merge into one span [0, 16*4).
        self.assertEqual(len(state["plain_tensors"]), 1)
        self.assertEqual(state["plain_tensors"][0].nbytes, 16 * 4)

        _zero_storage(model.first_half)
        self.assertTrue(torch.all(model.first_half == 0))
        self.assertTrue(torch.all(model.second_half == 0))

        import_static_state(model, state)
        self.assertTrue(torch.equal(model.first_half, orig_first))
        self.assertTrue(torch.equal(model.second_half, orig_second))
        self.assertTrue(torch.equal(model.transposed, orig_t))

    def test_plain_alias_of_buffer_deduplicated_and_partial_buffer_sibling_restored(
        self,
    ):
        class _BufferAliasModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                full_buf = torch.arange(1, 9, dtype=torch.float32)
                self.register_buffer("full_buf", full_buf)
                self.full_buf_alias = full_buf.view(2, 4)

                shared = torch.arange(10, 22, dtype=torch.float32)
                self.register_buffer("part_buf", shared[:6])
                self.sibling_plain = shared[6:]

        model = _BufferAliasModel()
        orig_full = model.full_buf.clone()
        orig_part = model.part_buf.clone()
        orig_sib = model.sibling_plain.clone()

        state = export_static_state(model, include_cpu=True)
        # full_buf_alias is covered by full_buf, so only sibling_plain needs a plain span.
        self.assertEqual(len(state["plain_tensors"]), 1)
        self.assertEqual(state["plain_tensors"][0].paths, ("sibling_plain",))

        _zero_storage(model.full_buf)
        _zero_storage(model.part_buf)
        import_static_state(model, state)

        self.assertTrue(torch.equal(model.full_buf, orig_full))
        self.assertTrue(torch.equal(model.full_buf_alias, orig_full.view(2, 4)))
        self.assertTrue(torch.equal(model.part_buf, orig_part))
        self.assertTrue(torch.equal(model.sibling_plain, orig_sib))

    def test_expanded_and_low_precision_tensors(self):
        class _ExpandedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.expanded_plain = torch.tensor([3.25], dtype=torch.float32).expand(
                    512, 512
                )
                self.register_buffer(
                    "expanded_buf",
                    torch.tensor([1.75], dtype=torch.bfloat16).expand(128, 128),
                )
                if hasattr(torch, "float8_e4m3fn"):
                    self.fp8_scale = torch.tensor([1.0, 2.0, 4.0, 8.0]).to(
                        torch.float8_e4m3fn
                    )

        model = _ExpandedModel()
        state = export_static_state(model, audit=True, include_cpu=True)
        # Expanded tensor snapshot must only store its 4-byte backing storage!
        plain_by_path = {span.paths[0]: span for span in state["plain_tensors"]}
        self.assertEqual(plain_by_path["expanded_plain"].nbytes, 4)

        _zero_storage(model.expanded_plain)
        _zero_storage(model.expanded_buf)
        if hasattr(model, "fp8_scale"):
            _zero_storage(model.fp8_scale)

        import_static_state(model, state)
        self.assertEqual(model.expanded_plain[511, 511].item(), 3.25)
        self.assertEqual(model.expanded_buf[127, 127].item(), 1.75)
        if hasattr(model, "fp8_scale"):
            self.assertTrue(
                torch.equal(model.fp8_scale.float(), torch.tensor([1.0, 2.0, 4.0, 8.0]))
            )

    def test_parameters_and_parameter_aliases_excluded_regardless_of_order(self):
        class _ParamAliasModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                raw_param = nn.Parameter(
                    torch.arange(1, 17, dtype=torch.float32).reshape(4, 4)
                )
                # Plain view placed BEFORE the parameter in attribute order.
                self.a_param_view = raw_param.data[:2]
                self.z_weight = raw_param
                self.real_plain = torch.tensor([42.0, 43.0])

        model = _ParamAliasModel()
        state = export_static_state(model, include_cpu=True)
        self.assertEqual(len(state["plain_tensors"]), 1)
        self.assertEqual(state["plain_tensors"][0].paths, ("real_plain",))

        _zero_storage(model.z_weight)
        _zero_storage(model.real_plain)
        import_static_state(model, state)

        # Parameter and its view remain zero (refilled by weight updates), plain tensor restored.
        self.assertTrue(torch.all(model.z_weight == 0))
        self.assertTrue(torch.all(model.a_param_view == 0))
        self.assertTrue(torch.equal(model.real_plain, torch.tensor([42.0, 43.0])))

    def test_kv_pools_dynamic_caches_properties_skip_markers_and_cpu_default_excluded(
        self,
    ):
        class _ModelWithPools(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.kv_cache = torch.ones(8)
                self.token_to_kv_pool = {"k": torch.ones(8)}
                self.req_to_token_pool = torch.ones(8)
                self.mamba_pool = torch.ones(8)
                self.radix_cache = torch.ones(8)
                # Excluded by base class name even under an arbitrary attribute name
                self.custom_pool_ref = KVCache(torch.ones(8))
                self.custom_backend_ref = AttentionBackend(torch.ones(8))
                # Explicit opt-out marker on helper or tensor
                self.skipped_helper = _QuantHelper(scale=torch.ones(4), nested_map={})
                self.skipped_helper._skip_sleep_restore = True
                # Real plain static tensor that MUST be captured
                self.static_scale = torch.tensor([5.0, 6.0])

            @property
            def exploding_property(self):
                raise AssertionError("@property must never be invoked by walker")

        model = _ModelWithPools()

        # Default include_cpu=False skips CPU plain tensors (only accelerator tensors).
        self.assertEqual(collect_plain_device_tensors(model), [])

        # With include_cpu=True, ONLY static_scale is collected; all pools/markers skipped.
        found = collect_plain_device_tensors(model, include_cpu=True)
        self.assertEqual([path for path, _ in found], ["static_scale"])

    def test_strided_buffer_with_holes_passes_audit_without_false_positive(self):
        class _StridedBufModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                base = torch.arange(1, 9, dtype=torch.float32)
                self.register_buffer("even_buf", base[::2])

        model = _StridedBufModel()
        orig = model.even_buf.clone()
        state = export_static_state(model, audit=True, include_cpu=True)
        _zero_storage(model.even_buf)
        import_static_state(model, state)
        self.assertTrue(torch.equal(model.even_buf, orig))

    def test_sleep_state_audit_env_passes_when_restored(self):
        model = _WeightlessRMSNorm(hidden_size=8)
        model.register_buffer("scale_buf", torch.tensor([2.0, 3.0]))

        # Default env is False -> no audit digests collected.
        with envs.SGLANG_SLEEP_STATE_AUDIT.override(False):
            state_no_audit = export_static_state(model, include_cpu=True)
            self.assertIsNone(state_no_audit["audit_digests"])

        # Enabled via SGLANG_SLEEP_STATE_AUDIT=1 -> digests collected and verified.
        with envs.SGLANG_SLEEP_STATE_AUDIT.override(True):
            state = export_static_state(model, include_cpu=True)
            self.assertIsNotNone(state["audit_digests"])
            self.assertIn("buffer:scale_buf", state["audit_digests"])
            self.assertIn("plain:weight", state["audit_digests"])

            _zero_storage(model.scale_buf)
            _zero_storage(model.weight)

            with self.assertLogs(
                "sglang.srt.managers.scheduler_components.sleep_static_state",
                level=logging.INFO,
            ) as logs:
                import_static_state(model, state)
            self.assertTrue(
                any("0 mismatches" in line for line in logs.output),
                logs.output,
            )

    def test_sleep_state_audit_fails_loudly_on_unrestored_zeroed_tensor(self):
        model = _WeightlessRMSNorm(hidden_size=8)
        with envs.SGLANG_SLEEP_STATE_AUDIT.override(True):
            state = export_static_state(model, include_cpu=True)
            # Simulate legacy/unpatched resume that omits plain tensor restore.
            state["plain_tensors"] = []
            _zero_storage(model.weight)

            with self.assertRaisesRegex(
                RuntimeError, r"plain:weight.*digest mismatch.*ALL ZEROS"
            ):
                import_static_state(model, state)

    def test_sleep_state_audit_detects_pointer_drift_for_cuda_graph_safety(self):
        model = _WeightlessRMSNorm(hidden_size=8)
        before = compute_static_state_digests(model, include_cpu=True)
        # Rebind to a new tensor with identical values but a different data_ptr().
        model.weight = model.weight.clone()
        after = compute_static_state_digests(model, include_cpu=True)

        mismatches = verify_static_state_digests(before, after)
        self.assertEqual(len(mismatches), 1)
        self.assertIn("plain:weight", mismatches[0])
        self.assertIn("data_ptr changed", mismatches[0])

    def test_multi_round_sleep_resume_and_inference_mode_plain_tensors(self):
        class _MultiRoundModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("inv_freq", torch.linspace(0.1, 1.0, 8))
                with torch.inference_mode():
                    self.lazy_table = (
                        torch.arange(1, 13, dtype=torch.float32).reshape(3, 4).T
                    )  # inference-mode non-contiguous plain tensor

        model = _MultiRoundModel()
        orig_ptr = model.lazy_table.data_ptr()
        orig_table = model.lazy_table.clone()
        orig_freq = model.inv_freq.clone()

        with envs.SGLANG_SLEEP_STATE_AUDIT.override(True):
            for _ in range(4):
                state = export_static_state(model, include_cpu=True)
                _zero_storage(model.inv_freq)
                _zero_storage(model.lazy_table)
                import_static_state(model, state)
                self.assertEqual(model.lazy_table.data_ptr(), orig_ptr)
                self.assertTrue(torch.equal(model.lazy_table, orig_table))
                self.assertTrue(torch.equal(model.inv_freq, orig_freq))


if __name__ == "__main__":
    unittest.main()
