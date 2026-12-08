"""Snapshot, restore, and audit model static tensor state across sleep/wake.

When ``release_memory_occupation(tags=["weights"])`` pauses the weights region
via torch_memory_saver, remapped pages come back zero-filled on resume.
Parameters are refilled by subsequent weight updates, and registered buffers
are restored via ``named_buffers()``, but plain ``torch.Tensor`` attributes on
modules, containers, or non-``nn.Module`` helpers are otherwise left zeroed at
their original virtual addresses.

This module recursively discovers those non-parameter, non-buffer static device
tensors, deduplicates aliased/overlapping storages at the byte-span level,
snapshots them to host memory on release, and restores them in-place on resume
(preserving ``data_ptr()`` for captured CUDA graphs). When
``SGLANG_SLEEP_STATE_AUDIT=1`` is set, it also verifies SHA-256 digests and
virtual addresses across release/resume and raises loudly on any discrepancy.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import types
import weakref
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import torch
import torch.nn as nn

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_StorageKey = Tuple[torch.device, int]

_NN_MODULE_INTERNAL_ATTRS = frozenset(
    {
        "_parameters",
        "_buffers",
        "_modules",
        "_non_persistent_buffers_set",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_forward_hooks",
        "_forward_pre_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_is_full_backward_hook",
        "_compiled_call_impl",
        "_call_impl",
        "training",
    }
)

_EXCLUDED_ATTR_NAMES = frozenset(
    {
        # KV / memory pools, allocators, and dynamic caches
        "kv_cache",
        "k_cache",
        "v_cache",
        "kv_pool",
        "k_buffer",
        "v_buffer",
        "kv_buffer",
        "token_to_kv_pool",
        "token_to_kv_pool_allocator",
        "req_to_token_pool",
        "req_to_token",
        "mamba_pool",
        "radix_cache",
        "prefix_cache",
        "hicache",
        "host_pool",
        "memory_pool",
        # Dynamic runtime / engine / runner back-references
        "forward_batch",
        "attn_backend",
        "model_runner",
        "scheduler",
        "tp_worker",
        "draft_worker",
        "memory_saver_adapter",
        "cuda_graph_runner",
        "graph_runner",
        "weight_updater",
        "weight_checker",
    }
)

_EXCLUDED_MODULE_PREFIXES = (
    "sglang.srt.mem_cache.",
    "sglang.srt.distributed.",
    "sglang.srt.managers.",
    "sglang.srt.model_executor.",
    "sglang.srt.configs.",
    "sglang.srt.server_args",
    "torch.distributed.",
    "torch.utils.",
    "torch_memory_saver",
    "transformers.configuration_utils",
)

_EXCLUDED_BASE_CLASS_NAMES = frozenset(
    {
        "KVCache",
        "ReqToTokenPool",
        "MambaPool",
        "BasePrefixCache",
        "BaseTokenToKVPoolAllocator",
        "AttentionBackend",
        "ModelRunner",
        "Scheduler",
        "TpModelWorker",
        "ForwardBatch",
        "TorchMemorySaverAdapter",
        "ProcessGroup",
        "GroupCoordinator",
    }
)

_PRIMITIVE_TYPES: Tuple[type, ...] = tuple(
    t
    for t in (
        type(None),
        bool,
        int,
        float,
        str,
        bytes,
        bytearray,
        complex,
        range,
        slice,
        type,
        types.ModuleType,
        types.FunctionType,
        types.MethodType,
        types.BuiltinFunctionType,
        types.CodeType,
        types.FrameType,
        weakref.ReferenceType,
        logging.Logger,
        torch.dtype,
        torch.device,
        torch.layout,
        torch.memory_format,
        torch.Size,
        torch.Generator,
        getattr(torch, "Stream", None),
        getattr(torch, "Event", None),
        getattr(getattr(torch, "cuda", None), "CUDAGraph", None),
    )
    if isinstance(t, type)
)

_UNINITIALIZED_TENSOR_TYPES: Tuple[type, ...] = tuple(
    t
    for t in (
        getattr(nn.parameter, "UninitializedParameter", None),
        getattr(nn.parameter, "UninitializedBuffer", None),
    )
    if isinstance(t, type)
)


@dataclass(frozen=True, slots=True)
class PlainTensorSpan:
    """Host snapshot of one deduplicated storage byte span for plain tensors."""

    paths: Tuple[str, ...]
    tensor: torch.Tensor
    storage_ptr: int
    byte_offset: int
    nbytes: int
    host_bytes: torch.Tensor


@dataclass(frozen=True, slots=True)
class _ExpandedBufferSnapshot:
    """Host byte-span snapshot for a registered buffer with overlapping strides."""

    byte_offset: int
    nbytes: int
    host_bytes: torch.Tensor


@dataclass(frozen=True, slots=True)
class TensorAuditDigest:
    """Pre-release or post-resume fingerprint for sleep-state integrity auditing."""

    path: str
    kind: str  # "buffer" or "plain"
    shape: Tuple[int, ...]
    dtype: str
    nbytes: int
    data_ptr: int
    sha256: str
    is_all_zero: bool


@functools.lru_cache(maxsize=None)
def _is_excluded_type(cls: type) -> bool:
    mod = getattr(cls, "__module__", "") or ""
    if any(mod.startswith(prefix) for prefix in _EXCLUDED_MODULE_PREFIXES):
        return True
    for base in cls.__mro__:
        if base.__name__ in _EXCLUDED_BASE_CLASS_NAMES:
            return True
    return False


def _has_skip_marker(obj: Any) -> bool:
    try:
        obj_dict = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        return False
    return bool(
        obj_dict.get("_skip_sleep_restore")
        or obj_dict.get("_sglang_skip_sleep_restore")
    )


def _iter_instance_attrs(obj: Any) -> Iterator[Tuple[str, Any]]:
    """Yield raw instance attributes from __dict__ and __slots__ without invoking properties."""
    seen_names: Set[str] = set()
    try:
        obj_dict = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        obj_dict = None
    if isinstance(obj_dict, dict):
        for name, val in obj_dict.items():
            seen_names.add(name)
            yield name, val

    for cls in type(obj).__mro__:
        slots = cls.__dict__.get("__slots__")
        if not slots:
            continue
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            if slot in ("__dict__", "__weakref__") or slot in seen_names:
                continue
            desc = cls.__dict__.get(slot)
            if not isinstance(desc, types.MemberDescriptorType):
                continue
            try:
                val = desc.__get__(obj, cls)
            except AttributeError:
                continue
            seen_names.add(slot)
            yield slot, val


def _is_snapshotable_tensor(tensor: torch.Tensor, *, include_cpu: bool) -> bool:
    if not include_cpu and tensor.device.type == "cpu":
        return False
    return tensor.numel() > 0 and _storage_key(tensor) is not None


def _storage_key(tensor: torch.Tensor) -> Optional[_StorageKey]:
    if _UNINITIALIZED_TENSOR_TYPES and isinstance(tensor, _UNINITIALIZED_TENSOR_TYPES):
        return None
    if tensor.is_meta or tensor.layout != torch.strided or tensor.is_quantized:
        return None
    try:
        storage = tensor.untyped_storage()
        if storage.nbytes() == 0:
            return None
        return (tensor.device, storage.data_ptr())
    except (RuntimeError, NotImplementedError, AttributeError):
        return None


def _has_overlapping_stride(tensor: torch.Tensor) -> bool:
    return any(
        stride == 0 and size > 1 for size, stride in zip(tensor.shape, tensor.stride())
    )


def _tensor_byte_span(tensor: torch.Tensor) -> Tuple[int, int]:
    elem_size = tensor.element_size()
    base = tensor.storage_offset()
    min_rel = 0
    max_rel = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size > 1:
            delta = (size - 1) * stride
            if delta >= 0:
                max_rel += delta
            else:
                min_rel += delta
    start = max(0, (base + min_rel) * elem_size)
    end = min(tensor.untyped_storage().nbytes(), (base + max_rel + 1) * elem_size)
    return start, end


def _storage_byte_view(tensor: torch.Tensor, start: int, end: int) -> torch.Tensor:
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage(), start, (end - start,), (1,)
    )


def _merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: List[Tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _is_span_covered(start: int, end: int, merged: List[Tuple[int, int]]) -> bool:
    for cov_start, cov_end in merged:
        if cov_start <= start and end <= cov_end:
            return True
    return False


def _merge_span_entries(
    entries: List[Tuple[int, int, str, torch.Tensor]],
) -> List[Tuple[int, int, Tuple[str, ...], torch.Tensor]]:
    entries_sorted = sorted(entries, key=lambda item: (item[0], item[1]))
    merged: List[Tuple[int, int, List[str], torch.Tensor]] = []
    for start, end, path, tensor in entries_sorted:
        if not merged or start > merged[-1][1]:
            merged.append((start, end, [path], tensor))
        else:
            cur_start, cur_end, paths, rep = merged[-1]
            paths.append(path)
            merged[-1] = (cur_start, max(cur_end, end), paths, rep)
    return [(s, e, tuple(paths), rep) for s, e, paths, rep in merged]


def collect_plain_device_tensors(
    model: nn.Module,
    *,
    include_cpu: bool = False,
    max_depth: int = 16,
) -> List[Tuple[str, torch.Tensor]]:
    """Recursively find non-parameter, non-buffer static device tensors on ``model``."""
    param_storage_keys: Set[_StorageKey] = set()
    for param in model.parameters():
        if param is not None:
            key = _storage_key(param)
            if key is not None:
                param_storage_keys.add(key)

    buffer_ids: Set[int] = {id(buf) for buf in model.buffers() if buf is not None}
    seen_ids: Set[int] = set()
    candidates: List[Tuple[str, torch.Tensor]] = []

    stack: List[Tuple[Any, str, int]] = [(model, "", 0)]
    while stack:
        obj, path, depth = stack.pop()
        if obj is None or isinstance(obj, _PRIMITIVE_TYPES):
            continue
        if isinstance(obj, weakref.ProxyTypes):
            continue

        obj_id = id(obj)
        if obj_id in seen_ids:
            continue
        seen_ids.add(obj_id)

        if isinstance(obj, nn.Parameter):
            key = _storage_key(obj)
            if key is not None:
                param_storage_keys.add(key)
            continue

        if isinstance(obj, torch.Tensor):
            if obj_id not in buffer_ids and not _has_skip_marker(obj):
                if _is_snapshotable_tensor(obj, include_cpu=include_cpu):
                    candidates.append((path, obj))
            continue

        if depth >= max_depth or _is_excluded_type(type(obj)) or _has_skip_marker(obj):
            continue

        children: List[Tuple[Any, str, int]] = []
        if isinstance(obj, nn.Module):
            for mod_name, submod in obj._modules.items():
                if submod is not None:
                    child_path = f"{path}.{mod_name}" if path else mod_name
                    children.append((submod, child_path, depth + 1))
            for attr_name, attr_val in _iter_instance_attrs(obj):
                if (
                    attr_name in _NN_MODULE_INTERNAL_ATTRS
                    or attr_name in _EXCLUDED_ATTR_NAMES
                ):
                    continue
                child_path = f"{path}.{attr_name}" if path else attr_name
                children.append((attr_val, child_path, depth + 1))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                children.append((v, f"{path}[{k!r}]", depth + 1))
        elif isinstance(obj, (list, tuple, deque)):
            for idx, item in enumerate(obj):
                children.append((item, f"{path}[{idx}]", depth + 1))
        elif isinstance(obj, (set, frozenset)):
            for idx, item in enumerate(sorted(obj, key=id)):
                children.append((item, f"{path}[{idx}]", depth + 1))
        else:
            for attr_name, attr_val in _iter_instance_attrs(obj):
                if attr_name in _EXCLUDED_ATTR_NAMES:
                    continue
                child_path = f"{path}.{attr_name}" if path else attr_name
                children.append((attr_val, child_path, depth + 1))

        # Reverse so LIFO stack preserves natural left-to-right traversal order.
        stack.extend(reversed(children))

    return [
        (path, tensor)
        for path, tensor in candidates
        if _storage_key(tensor) not in param_storage_keys
    ]


def _digest_tensor(path: str, kind: str, tensor: torch.Tensor) -> TensorAuditDigest:
    if tensor.is_contiguous() or _has_overlapping_stride(tensor):
        start, end = _tensor_byte_span(tensor)
        cpu_u8 = _storage_byte_view(tensor, start, end).to("cpu", copy=True)
        nbytes = end - start
    else:
        contig_cpu = tensor.detach().to("cpu", copy=True).contiguous()
        nbytes = contig_cpu.nbytes
        cpu_u8 = _storage_byte_view(contig_cpu, 0, nbytes)
    sha256 = hashlib.sha256(cpu_u8.numpy().tobytes()).hexdigest()
    is_all_zero = not bool(cpu_u8.any().item())
    return TensorAuditDigest(
        path=path,
        kind=kind,
        shape=tuple(tensor.shape),
        dtype=str(tensor.dtype),
        nbytes=nbytes,
        data_ptr=tensor.data_ptr(),
        sha256=sha256,
        is_all_zero=is_all_zero,
    )


def compute_static_state_digests(
    model: nn.Module, *, include_cpu: bool = False
) -> Dict[str, TensorAuditDigest]:
    """Compute content digests and addresses for all buffers and plain device tensors."""
    digests: Dict[str, TensorAuditDigest] = {}
    for name, buf in model.named_buffers():
        if buf is not None and _is_snapshotable_tensor(buf, include_cpu=include_cpu):
            digests[f"buffer:{name}"] = _digest_tensor(name, "buffer", buf)
    for path, tensor in collect_plain_device_tensors(model, include_cpu=include_cpu):
        digests[f"plain:{path}"] = _digest_tensor(path, "plain", tensor)
    return digests


def verify_static_state_digests(
    before: Dict[str, TensorAuditDigest],
    after: Dict[str, TensorAuditDigest],
) -> List[str]:
    """Return human-readable mismatch descriptions between pre-release and post-resume digests."""
    mismatches: List[str] = []
    for key in sorted(before):
        pre = before[key]
        post = after.get(key)
        if post is None:
            mismatches.append(f"{key} ({pre.shape} {pre.dtype}): missing after resume")
            continue
        reasons: List[str] = []
        if post.shape != pre.shape or post.dtype != pre.dtype:
            reasons.append(
                f"metadata changed ({pre.shape} {pre.dtype} -> {post.shape} {post.dtype})"
            )
        if pre.nbytes > 0 and post.data_ptr != pre.data_ptr:
            reasons.append(
                f"data_ptr changed (0x{pre.data_ptr:x} -> 0x{post.data_ptr:x})"
            )
        if post.sha256 != pre.sha256:
            zero_tag = (
                " [ALL ZEROS]" if (post.is_all_zero and not pre.is_all_zero) else ""
            )
            reasons.append(
                f"digest mismatch ({pre.sha256[:12]} -> {post.sha256[:12]}){zero_tag}"
            )
        if reasons:
            mismatches.append(f"{key} ({pre.shape} {pre.dtype}): " + "; ".join(reasons))
    return mismatches


def export_static_state(
    model: nn.Module,
    *,
    audit: Optional[bool] = None,
    include_cpu: bool = False,
) -> Dict[str, Any]:
    """Snapshot registered buffers and reachable plain device tensors to host memory."""
    run_audit = envs.SGLANG_SLEEP_STATE_AUDIT.get() if audit is None else audit
    buffers: List[Tuple[str, Any]] = []
    raw_buffer_spans: Dict[_StorageKey, List[Tuple[int, int]]] = {}

    for name, buf in model.named_buffers():
        if buf is None or buf.is_meta:
            continue
        if _UNINITIALIZED_TENSOR_TYPES and isinstance(buf, _UNINITIALIZED_TENSOR_TYPES):
            continue
        if buf.numel() == 0 or buf.layout != torch.strided:
            buffers.append((name, buf.detach().to("cpu", copy=True)))
            continue
        key = _storage_key(buf)
        if _has_overlapping_stride(buf):
            start, end = _tensor_byte_span(buf)
            host_bytes = _storage_byte_view(buf, start, end).to("cpu", copy=True)
            buffers.append(
                (name, _ExpandedBufferSnapshot(start, end - start, host_bytes))
            )
            if key is not None and end > start:
                raw_buffer_spans.setdefault(key, []).append((start, end))
        else:
            buffers.append((name, buf.detach().to("cpu", copy=True)))
            if key is not None and buf.is_contiguous():
                start, end = _tensor_byte_span(buf)
                if end > start:
                    raw_buffer_spans.setdefault(key, []).append((start, end))

    merged_buffer_spans = {
        key: _merge_intervals(spans) for key, spans in raw_buffer_spans.items()
    }

    plain_by_storage: Dict[_StorageKey, List[Tuple[int, int, str, torch.Tensor]]] = {}
    plain_tensors_found = collect_plain_device_tensors(model, include_cpu=include_cpu)
    for path, tensor in plain_tensors_found:
        key = _storage_key(tensor)
        if key is None:
            continue
        start, end = _tensor_byte_span(tensor)
        if end <= start:
            continue
        if _is_span_covered(start, end, merged_buffer_spans.get(key, [])):
            continue
        plain_by_storage.setdefault(key, []).append((start, end, path, tensor))

    plain_spans: List[PlainTensorSpan] = []
    total_plain_bytes = 0
    for (_, storage_ptr), entries in plain_by_storage.items():
        for start, end, paths, rep in _merge_span_entries(entries):
            host_bytes = _storage_byte_view(rep, start, end).to("cpu", copy=True)
            plain_spans.append(
                PlainTensorSpan(
                    paths=paths,
                    tensor=rep,
                    storage_ptr=storage_ptr,
                    byte_offset=start,
                    nbytes=end - start,
                    host_bytes=host_bytes,
                )
            )
            total_plain_bytes += end - start

    audit_digests = (
        compute_static_state_digests(model, include_cpu=include_cpu)
        if run_audit
        else None
    )
    if plain_spans:
        logger.debug(
            "Exported sleep static state: %d buffers, %d plain tensors (%d merged spans, %.3f MiB).",
            len(buffers),
            len(plain_tensors_found),
            len(plain_spans),
            total_plain_bytes / (1024 * 1024),
        )
    return {
        "buffers": buffers,
        "plain_tensors": plain_spans,
        "audit_digests": audit_digests,
        "include_cpu": include_cpu,
    }


def import_static_state(
    model: nn.Module,
    static_state: Dict[str, Any],
    *,
    include_cpu: Optional[bool] = None,
) -> None:
    """Restore snapshotted buffers and plain device tensors in-place, and run audit if enabled."""
    with torch.inference_mode():
        named_buffers = dict(model.named_buffers())
        for name, snap in static_state.get("buffers", ()):
            target = named_buffers.get(name)
            if target is None or target.numel() == 0:
                continue
            if isinstance(snap, _ExpandedBufferSnapshot):
                _storage_byte_view(
                    target, snap.byte_offset, snap.byte_offset + snap.nbytes
                ).copy_(snap.host_bytes)
            else:
                target.copy_(snap)

        for span in static_state.get("plain_tensors", ()):
            storage = span.tensor.untyped_storage()
            end = span.byte_offset + span.nbytes
            if storage.nbytes() < end:
                raise RuntimeError(
                    f"Cannot restore plain tensor span {span.paths}: "
                    f"storage shrunk from >= {end} to {storage.nbytes()} bytes"
                )
            _storage_byte_view(span.tensor, span.byte_offset, end).copy_(
                span.host_bytes
            )

    before_digests = static_state.get("audit_digests")
    if before_digests is not None:
        effective_include_cpu = (
            static_state.get("include_cpu", False)
            if include_cpu is None
            else include_cpu
        )
        after_digests = compute_static_state_digests(
            model, include_cpu=effective_include_cpu
        )
        mismatches = verify_static_state_digests(before_digests, after_digests)
        num_buffers = sum(1 for d in before_digests.values() if d.kind == "buffer")
        num_plain = sum(1 for d in before_digests.values() if d.kind == "plain")
        if mismatches:
            shown = mismatches[:32]
            suffix = (
                f"\n  ... and {len(mismatches) - 32} more"
                if len(mismatches) > 32
                else ""
            )
            msg = (
                f"SGLANG_SLEEP_STATE_AUDIT detected {len(mismatches)} corrupted/drifted "
                f"static tensor(s) across release/resume:\n  "
                + "\n  ".join(shown)
                + suffix
            )
            logger.error(msg)
            raise RuntimeError(msg)
        logger.info(
            "SGLANG_SLEEP_STATE_AUDIT passed: verified %d static tensors "
            "(%d buffers, %d plain tensors), 0 mismatches.",
            len(before_digests),
            num_buffers,
            num_plain,
        )
