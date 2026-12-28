"""Tier 2 hidden-state diagnostics engine (`/v1/diagnostics/*`) for SGLang.

Implements strictly neutral diagnostics primitives on top of Tier 1 (`control_vector.py`):
- Binary `.safetensors` serialization for multi-site hidden-state & MoE `router_logits` capture.
- Exact prompt-only and post-apply activation capture (`residual_stream_post_layer`,
  `attn_out_pre_residual`, `ffn_out_pre_residual`, `router_logits`).
- Exact FP64 teacher-forced `logprobs` with fixed-support `target_token_ids`, enforcing
  GLP v5 `decode_only` (`T - 1`) and GLP v6 prompt-latched `gate.<L>` semantics.
- Ephemeral in-memory control-vector registration & removal across TP ranks.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from sglang.srt.control_vector import (
    ControlVector,
    ControlVectorError,
    ControlVectorRuntime,
    encode_control_vector_salt,
    get_global_control_vector_registry,
)

logger = logging.getLogger(__name__)


def encode_safetensors(
    tensors: Dict[str, np.ndarray],
    metadata: Optional[Dict[str, str]] = None,
) -> bytes:
    """Encode contiguous float32 NumPy arrays into binary `.safetensors` bytes."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: List[bytes] = []
    offset = 0
    for key in sorted(tensors):
        arr = np.ascontiguousarray(tensors[key], dtype="<f4")
        raw = arr.tobytes()
        header[key] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def resolve_capture_positions(position: Union[str, int], seq_len: int) -> Tuple[List[int], bool]:
    """Return `(token_indices, squeeze_single_position)` for a capture position specifier."""
    if seq_len <= 0:
        raise ValueError("Cannot capture from empty sequence (seq_len == 0)")
    if isinstance(position, int) and not isinstance(position, bool):
        idx = position if position >= 0 else (seq_len + position)
        idx = max(0, min(seq_len - 1, idx))
        return [idx], True
    pos = str(position).strip().lower()
    if pos in ("last_prompt_token", "last", "after_think"):
        return [seq_len - 1], True
    if pos == "all":
        return list(range(seq_len)), False
    if pos.startswith("sample_"):
        k = max(1, int(pos.split("_", 1)[1]))
        n = min(k, seq_len)
        idxs = [int(x) for x in np.linspace(0, seq_len - 1, num=n, dtype=int).tolist()]
        return idxs, False
    try:
        idx = int(pos)
        idx = idx if idx >= 0 else (seq_len + idx)
        idx = max(0, min(seq_len - 1, idx))
        return [idx], True
    except ValueError as exc:
        raise ValueError(f"Unsupported capture position specifier {position!r}") from exc


def compute_quant_sha256(model_path: str, quant_spec: str = "") -> str:
    """Fast deterministic fingerprint of the served checkpoint & quantization config."""
    h = hashlib.sha256()
    p = Path(model_path)
    if p.is_dir():
        cfg_file = p / "config.json"
        if cfg_file.is_file():
            h.update(cfg_file.read_bytes())
        idx_file = p / "model.safetensors.index.json"
        if idx_file.is_file():
            h.update(idx_file.read_bytes())
        else:
            shards = sorted(p.glob("*.safetensors"))
            for s in shards:
                st = s.stat()
                h.update(f"{s.name}:{st.st_size}\n".encode("utf-8"))
    else:
        h.update(f"{model_path}:{quant_spec}".encode("utf-8"))
    return h.hexdigest()


def compute_logprobs_from_logits(
    logits: Any,
    full_ids: Sequence[int],
    *,
    prompt_len: int,
    has_continuation: bool,
    top_k: int = 64,
    max_positions: int = 50,
    include_prompt_nll: bool = False,
    target_token_ids: Optional[List[List[int]]] = None,
) -> Dict[str, Any]:
    """Compute exact FP64 teacher-forced top-k / fixed-support logprobs from `[T, V]` logits."""
    if logits.ndim == 3:
        logits = logits[0]
    seq_len = int(logits.shape[0])
    vocab_size = int(logits.shape[-1])
    if seq_len == 0:
        return {"num_tokens": 0, "mean_nll": 0.0, "positions": []}

    # Determine scored `(logit_pos, target_token_id_or_None)` pairs per protocol §2.4
    scored_pairs: List[Tuple[int, Optional[int]]] = []
    if has_continuation:
        n_cont = min(max(0, len(full_ids) - prompt_len), max_positions)
        for i in range(n_cont):
            lpos = prompt_len - 1 + i
            if 0 <= lpos < seq_len:
                scored_pairs.append((lpos, int(full_ids[prompt_len + i])))
    elif include_prompt_nll:
        if seq_len == 1:
            scored_pairs.append((0, None))
        else:
            n_sc = min(seq_len - 1, max_positions)
            start = seq_len - n_sc
            for t_idx in range(start, seq_len):
                scored_pairs.append((t_idx - 1, int(full_ids[t_idx])))
    else:
        scored_pairs.append((seq_len - 1, None))

    positions_out: List[Dict[str, Any]] = []
    nll_sum = 0.0
    nll_cnt = 0
    k_eff = max(1, min(int(top_k), vocab_size))

    for row_idx, (lpos, tok_id) in enumerate(scored_pairs):
        row_f64 = logits[lpos].to(torch.float64)
        lsm = torch.log_softmax(row_f64, dim=-1)

        row_targets: Optional[List[int]] = None
        if target_token_ids:
            raw_row = (
                target_token_ids[row_idx]
                if row_idx < len(target_token_ids)
                else target_token_ids[-1]
            )
            seen: set[int] = set()
            filtered: List[int] = []
            for tid in raw_row:
                itid = int(tid)
                if 0 <= itid < vocab_size and itid not in seen:
                    seen.add(itid)
                    filtered.append(itid)
            if filtered:
                row_targets = filtered

        if row_targets is not None:
            idx_t = torch.tensor(row_targets, dtype=torch.long, device=lsm.device)
            vals = lsm.index_select(0, idx_t).detach().cpu().tolist()
            out_ids = row_targets
            out_lps = [float(v) for v in vals]
        else:
            top_vals, top_idx = torch.topk(lsm, k=k_eff)
            out_ids = [int(i) for i in top_idx.detach().cpu().tolist()]
            out_lps = [float(v) for v in top_vals.detach().cpu().tolist()]

        if tok_id is None:
            best_pos = int(torch.argmax(lsm).item())
            chosen_id = best_pos
            chosen_lp = float(lsm[best_pos].item())
        else:
            chosen_id = tok_id
            chosen_lp = float(lsm[tok_id].item())
            nll_sum += -chosen_lp
            nll_cnt += 1

        positions_out.append(
            {
                "token_id": chosen_id,
                "token_logprob": chosen_lp,
                "top_k_ids": out_ids,
                "top_k_logprobs": out_lps,
            }
        )

    mean_nll = (nll_sum / nll_cnt) if nll_cnt > 0 else (
        -positions_out[0]["token_logprob"] if positions_out else 0.0
    )
    return {
        "num_tokens": len(positions_out),
        "mean_nll": float(mean_nll),
        "positions": positions_out,
    }


class DiagnosticsEngine:
    """Worker-resident Tier 2 diagnostics engine attached to `ModelRunner`."""

    def __init__(
        self,
        model_runner: Any,
        cv_runtime: Optional[ControlVectorRuntime],
    ) -> None:
        self.model_runner = model_runner
        self.cv_runtime = cv_runtime

    def _run_eager_prefill(
        self,
        token_ids: Sequence[int],
        *,
        control_vector_name: Optional[str] = None,
        prompt_len: Optional[int] = None,
        return_logits: bool = False,
    ) -> Optional[Any]:
        """Run a single uncached eager forward pass through the resident model."""
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

        device = self.model_runner.device
        t_len = len(token_ids)
        input_ids = torch.tensor(list(token_ids), dtype=torch.long, device=device)
        positions = torch.arange(t_len, dtype=torch.long, device=device)

        salt: Optional[str] = None
        if control_vector_name:
            reg = get_global_control_vector_registry()
            cv = reg.get(control_vector_name)
            if cv is None:
                raise ControlVectorError(f"Unknown control_vector {control_vector_name!r}")
            salt = encode_control_vector_salt(cv.name, cv.runtime_digest)

        # Build a minimal self-contained extend ForwardBatch using transient KV slots
        import contextlib as _cl
        from types import SimpleNamespace

        pool = self.model_runner.token_to_kv_pool_allocator
        req_pool = self.model_runner.req_to_token_pool
        dummy_req = SimpleNamespace(
            req_pool_idx=None, inflight_middle_chunks=0, kv_committed_len=0
        )
        used_req_obj = False
        try:
            req_slot = req_pool.alloc([dummy_req])
            used_req_obj = True
        except TypeError:
            req_slot = req_pool.alloc(1)
        if req_slot is None:
            raise RuntimeError("No free request pool slot for diagnostics forward")
        req_idx = int(req_slot[0])
        kv_locs = pool.alloc(t_len)
        if kv_locs is None:
            req_pool.free(dummy_req if used_req_obj else req_idx)
            raise RuntimeError("Insufficient KV pool capacity for diagnostics forward")

        try:
            req_pool.write((req_idx, slice(0, t_len)), kv_locs)
            fb = ForwardBatch(
                forward_mode=ForwardMode.EXTEND,
                batch_size=1,
                input_ids=input_ids,
                req_pool_indices=torch.tensor([req_idx], dtype=torch.int32, device=device),
                seq_lens=torch.tensor([t_len], dtype=torch.int32, device=device),
                seq_lens_cpu=torch.tensor([t_len], dtype=torch.int32),
                out_cache_loc=kv_locs,
                seq_lens_sum=t_len,
                is_extend_in_batch=True,
                return_logprob=False,
                positions=positions,
                extend_num_tokens=t_len,
                extend_seq_lens=torch.tensor([t_len], dtype=torch.int32, device=device),
                extend_prefix_lens=torch.tensor([0], dtype=torch.int32, device=device),
                extend_start_loc=torch.tensor([0], dtype=torch.int32, device=device),
                extend_seq_lens_cpu=[t_len],
                extend_prefix_lens_cpu=[0],
                control_vector_salts=[salt] if salt is not None else None,
                req_prompt_lens=[prompt_len if prompt_len is not None else t_len],
                rids=[f"__diag_{time.time_ns()}"],
            )
            self.model_runner.attn_backend.init_forward_metadata(fb)
            if self.cv_runtime is not None:
                self.cv_runtime.prepare_forward(fb)
            try:
                from sglang.srt.model_executor.forward_context import (
                    ForwardContext,
                    forward_context,
                )

                _fc_ctx: Any = forward_context(
                    ForwardContext(attn_backend=self.model_runner.attn_backend)
                )
            except Exception:
                _fc_ctx = _cl.nullcontext()
            with torch.inference_mode(), _fc_ctx:
                model = self.model_runner.model
                if hasattr(model, "model") and hasattr(model, "lm_head"):
                    hidden = model.model(input_ids, positions, fb)
                    if isinstance(hidden, tuple):
                        hidden = hidden[0]
                    if not return_logits:
                        return None
                    lm_head = model.lm_head
                    if getattr(lm_head, "quant_method", None) is not None and hasattr(
                        lm_head.quant_method, "apply"
                    ):
                        logits = lm_head.quant_method.apply(lm_head, hidden)
                    else:
                        logits = torch.matmul(hidden, lm_head.weight.t())
                    vocab = int(
                        getattr(self.model_runner.model_config, "vocab_size", logits.shape[-1])
                    )
                    return logits[..., :vocab]
                out = model.forward(
                    input_ids=input_ids,
                    positions=positions,
                    forward_batch=fb,
                )
            if not return_logits:
                return None
            if hasattr(out, "next_token_logits") and out.next_token_logits is not None:
                return out.next_token_logits
            return out
        finally:
            if self.cv_runtime is not None:
                self.cv_runtime.clear_forward()
            pool.free(kv_locs)
            req_pool.free(dummy_req if used_req_obj else req_idx)

    def capture_hidden_states(
        self,
        *,
        prompts_token_ids: List[List[int]],
        sites: List[str],
        layers: Optional[List[int]],
        position: Union[str, int],
        stream_mode: str,
        control_vector_name: Optional[str],
    ) -> bytes:
        t0 = time.perf_counter()
        if self.cv_runtime is None:
            raise RuntimeError("ControlVectorRuntime is not initialized on ModelRunner")
        want_sites = set(sites or ["residual_stream_post_layer"])
        want_layers = (
            set(layers)
            if layers is not None
            else set(range(self.cv_runtime.num_layers))
        )
        tensors_out: Dict[str, np.ndarray] = {}
        token_counts: List[int] = []

        for p_idx, tok_ids in enumerate(prompts_token_ids):
            seq_len = len(tok_ids)
            token_counts.append(seq_len)
            pos_indices, squeeze_pos = resolve_capture_positions(position, seq_len)
            recorded: Dict[Tuple[str, int], np.ndarray] = {}

            def _cb(site: str, layer_idx: int, tensor: Any) -> None:
                if site not in want_sites or layer_idx not in want_layers:
                    return
                t = tensor.detach().to(torch.float32)
                if t.ndim == 3 and t.shape[0] == 1:
                    t = t[0]
                idx_t = torch.tensor(pos_indices, dtype=torch.long, device=t.device)
                sliced = t.index_select(0, idx_t)
                if squeeze_pos:
                    sliced = sliced[0]
                recorded[(site, layer_idx)] = sliced.cpu().numpy()

            self.cv_runtime.set_capture_callback(_cb)
            try:
                self._run_eager_prefill(
                    tok_ids,
                    control_vector_name=control_vector_name,
                    prompt_len=seq_len,
                    return_logits=False,
                )
            finally:
                self.cv_runtime.set_capture_callback(None)

            for (site, layer_idx), arr in recorded.items():
                tensors_out[f"p{p_idx}.layer.{layer_idx}.{site}"] = arr

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        model_cfg = self.model_runner.model_config
        q_sha = compute_quant_sha256(
            getattr(model_cfg, "model_path", ""),
            str(getattr(model_cfg, "quantization", "") or ""),
        )
        meta = {
            "quant_sha256": q_sha,
            "kv_cache_quant": str(getattr(self.model_runner, "kv_cache_dtype", "fp16")),
            "stream_mode": str(stream_mode),
            "position": str(position),
            "token_counts": json.dumps(token_counts),
            "elapsed_ms": f"{elapsed_ms:.3f}",
        }
        return encode_safetensors(tensors_out, metadata=meta)

    def handle_rpc(self, method: str, params: Dict[str, Any]) -> str:
        """Dispatch Tier 2 diagnostics RPCs inside TP workers."""
        reg = get_global_control_vector_registry()
        model_cfg = self.model_runner.model_config
        if method == "diagnostics_control_vector_register":
            raw = base64.b64decode(params["raw_bytes_b64"])
            cv = reg.register_bytes(
                params["name"],
                raw,
                expected_hidden_size=getattr(model_cfg, "hidden_size", None),
                num_layers=getattr(model_cfg, "num_hidden_layers", None),
            )
            return json.dumps(
                {
                    "name": cv.name,
                    "content_sha256": cv.content_sha256,
                    "runtime_digest": cv.runtime_digest,
                    "layers": cv.sorted_layers,
                    "cache_isolated": True,
                    "provenance_warnings": cv.provenance_warnings,
                }
            )
        if method == "diagnostics_control_vector_unregister":
            existed = reg.unregister(params["name"])
            return json.dumps({"deleted": existed})
        if method == "diagnostics_info":
            supported = (
                list(self.cv_runtime.supported_sites)
                if self.cv_runtime is not None
                else ["residual_stream_post_layer"]
            )
            return json.dumps(
                {
                    "supported_sites": supported,
                    "num_layers": int(getattr(model_cfg, "num_hidden_layers", 0)),
                    "hidden_size": int(getattr(model_cfg, "hidden_size", 0)),
                    "kv_cache_quant": str(getattr(self.model_runner, "kv_cache_dtype", "fp16")),
                    "quant_spec": str(getattr(model_cfg, "quantization", None) or getattr(model_cfg, "dtype", "bf16")),
                }
            )
        if method == "diagnostics_capture":
            raw_st = self.capture_hidden_states(
                prompts_token_ids=params["prompts_token_ids"],
                sites=params.get("sites") or ["residual_stream_post_layer"],
                layers=params.get("layers"),
                position=params.get("position", "last_prompt_token"),
                stream_mode=params.get("stream_mode", "single"),
                control_vector_name=params.get("control_vector"),
            )
            return base64.b64encode(raw_st).decode("ascii")
        if method == "diagnostics_logprobs":
            t0 = time.perf_counter()
            prompt_ids: List[int] = list(params["prompt_ids"])
            cont_ids: List[int] = list(params.get("continuation_ids") or [])
            full_ids = prompt_ids + cont_ids
            logits = self._run_eager_prefill(
                full_ids,
                control_vector_name=params.get("control_vector"),
                prompt_len=len(prompt_ids),
                return_logits=True,
            )
            if logits is None:
                raise RuntimeError("Model forward did not return logits for diagnostics_logprobs")
            res = compute_logprobs_from_logits(
                logits,
                full_ids,
                prompt_len=len(prompt_ids),
                has_continuation=bool(cont_ids),
                top_k=int(params.get("top_k", 64)),
                max_positions=int(params.get("max_positions", 50)),
                include_prompt_nll=bool(params.get("include_prompt_nll", False)),
                target_token_ids=params.get("target_token_ids"),
            )
            res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
            return json.dumps(res)
        raise ValueError(f"Unknown diagnostics RPC method {method!r}")
