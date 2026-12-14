#!/usr/bin/env python3
"""Standalone OpenAI-compatible SGLang launcher for PreSA (Predictive Sparse Attention) on Qwen3.8-27B.

Supports both:
  - Stock SGLang 1.0.0 (native `layer_boundary` + `sgl_fa3`, zero legacy fastpath hooks)
  - SGLang 0.5.17 / 0.5.23 (full 6-slice NVSwitch overlap + optional fastpath hooks)

Accepts either a local indexer checkpoint path or a Hugging Face repository ID
(e.g. `zky233/PreSA-Qwen3.8-27B` or `hf://zky233/PreSA-Qwen3.8-27B/l4_d128_polished_45M_64k.pt`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sparseattn.decode._sitecustomize_boot import write_sitecustomize

DEFAULT_CKPT_FILENAME = "l4_d128_polished_45M_64k.pt"
CANONICAL_CKPT_SHA256 = (
    "0dc5198fb98ac64ba2aacb8bbd0b479ab90b6a26ab7f608e54a5ef7d18288359"
)


def parse_hf_ckpt_spec(spec: str) -> Optional[Tuple[str, str]]:
    """Parse a Hugging Face checkpoint spec into `(repo_id, filename)`.

    Returns `None` if `spec` looks like a local filesystem path.
    Supported forms:
      - `hf://owner/repo`
      - `hf://owner/repo/path/to/file.pt`
      - `owner/repo` (when not an existing local path and not starting with `.`, `/`, `~`)
      - `owner/repo/file.pt` (when not an existing local path and ends with `.pt`/`.safetensors`)
    """
    raw = spec.strip()
    if not raw:
        return None
    if raw.startswith("hf://"):
        body = raw[len("hf://") :].strip("/")
        parts = [p for p in body.split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"Invalid hf:// checkpoint spec: {spec!r}")
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = "/".join(parts[2:]) if len(parts) > 2 else DEFAULT_CKPT_FILENAME
        return repo_id, filename

    if raw.startswith(("/", "./", "../", "~")) or os.path.exists(os.path.expanduser(raw)):
        return None

    parts = [p for p in raw.split("/") if p]
    if len(parts) == 2 and not raw.endswith((".pt", ".pth", ".bin", ".safetensors")):
        return f"{parts[0]}/{parts[1]}", DEFAULT_CKPT_FILENAME
    if len(parts) >= 3 and parts[-1].endswith((".pt", ".pth", ".bin", ".safetensors")):
        return f"{parts[0]}/{parts[1]}", "/".join(parts[2:])
    return None


def _verify_sha256(path: Path, expected_sha256: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual.lower() != expected_sha256.lower():
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}"
        )


def resolve_indexer_checkpoint(
    spec: str,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    download_fn=None,
) -> Path:
    """Resolve a local path or Hugging Face repo spec to a verified local file path."""
    hf_spec = parse_hf_ckpt_spec(spec)
    if hf_spec is None:
        local = Path(os.path.expanduser(spec)).resolve()
        if not local.is_file():
            raise FileNotFoundError(f"Indexer checkpoint not found: {local}")
        resolved = local
    else:
        repo_id, filename = hf_spec
        if download_fn is None:
            try:
                from huggingface_hub import hf_hub_download as download_fn
            except ImportError as exc:
                raise RuntimeError(
                    "huggingface_hub is required to download checkpoints from Hugging Face. "
                    "Install it with `pip install huggingface_hub` or pass a local .pt path."
                ) from exc
        kwargs: Dict[str, object] = {"repo_id": repo_id, "filename": filename}
        if revision:
            kwargs["revision"] = revision
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        resolved = Path(download_fn(**kwargs)).resolve()

    if expected_sha256:
        _verify_sha256(resolved, expected_sha256)
    return resolved


def detect_sglang_mode(python_bin: str) -> str:
    """Probe the target Python interpreter to distinguish SGLang 1.0+ vs 0.5.x."""
    probe = (
        "import importlib.metadata as m; "
        "v = m.version('sglang'); "
        "major = int(v.split('.')[0]); "
        "print('1.0' if major >= 1 else '0.5')"
    )
    proc = subprocess.run(
        [python_bin, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        out = proc.stdout.strip().splitlines()
        if out and out[-1] in ("1.0", "0.5"):
            return out[-1]
    return "1.0"


def build_launch_plan(
    args: argparse.Namespace,
    *,
    resolved_ckpt: Optional[Path],
    sglang_mode: str,
    hook_dir: Path,
    repo_root: Path = REPO_ROOT,
    base_env: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Build the `(argv, env)` pair for `python -m sglang.launch_server`."""
    env = dict(base_env if base_env is not None else os.environ)

    # Ensure sitecustomize hook_dir comes first, followed by repo_root, then any user PYTHONPATH.
    py_entries = [str(hook_dir), str(repo_root)]
    existing_py = env.get("PYTHONPATH", "")
    if existing_py:
        py_entries.extend([p for p in existing_py.split(os.pathsep) if p])
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(py_entries))

    # Avoid unintended legacy 0.5.x monkey patches on stock SGLang 1.0.0.
    if sglang_mode == "1.0":
        env["SGLANG_QWEN38_FASTPATH"] = "0"
    else:
        env.setdefault(
            "SGLANG_QWEN38_FASTPATH", "1" if args.enable_legacy_fastpath else "0"
        )

    if args.dense:
        env.pop("SGLANG_QWEN38_SPARSE_CKPT", None)
    else:
        if resolved_ckpt is None:
            raise ValueError("Sparse mode requires --sparse-ckpt (or pass --dense).")
        env["SGLANG_QWEN38_SPARSE_CKPT"] = str(resolved_ckpt)
        env["SGLANG_QWEN38_SPARSE_ARCH"] = args.sparse_arch
        env["SGLANG_QWEN38_SPARSE_K"] = str(args.sparse_k)
        env["SGLANG_QWEN38_SPARSE_SINK"] = str(args.sparse_sink)
        env["SGLANG_QWEN38_SPARSE_LOCAL"] = str(args.sparse_local)
        env["SGLANG_QWEN38_SPARSE_DENSE_ABOVE"] = str(args.sparse_dense_above)
        env["SGLANG_SPARSE_IK_INT4_HAD"] = "1" if args.hadamard_int4 else "0"
        env["SGLANG_SPARSE_NATIVE_FA3_GQA"] = "1"
        env["SGLANG_SPARSE_SR3_FAST_OUT"] = "1"
        env["SGLANG_SPARSE_C2F_TOPK"] = "0"
        env["SGLANG_SPARSE_SYNC_MODE"] = args.sync_mode
        env["SGLANG_SPARSE_SYNC_SLICE_CTAS"] = str(args.sync_slice_ctas)
        env["SGLANG_SPARSE_SYNC_GREEN_AR_SMS"] = "0"
        env["SGLANG_SPARSE_PREFILL_K_OVERLAP"] = "1"
        if sglang_mode == "0.5":
            env["SGLANG_SPARSE_DEFER_K_SCATTER_TO_OPROJ_AR"] = "1"
            env["SGLANG_SPARSE_DOWN_PROJ_AR_OVERLAP"] = "1"
            env["SGLANG_SPARSE_MTP_SHARE_LAST_PAIR"] = "1"
            env["SGLANG_SPARSE_MTP_EXTEND_SHARE"] = "1"

    cmd: List[str] = [
        args.python,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.model_path,
        "--tp",
        str(args.tp),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--attention-backend",
        "fa3",
        "--page-size",
        str(args.page_size),
        "--kv-cache-dtype",
        "bf16",
        "--mamba-ssm-dtype",
        "float32",
        "--context-length",
        str(args.context_length),
        "--mem-fraction-static",
        str(args.mem_fraction_static),
        "--mamba-full-memory-ratio",
        str(args.mamba_full_memory_ratio),
        "--chunked-prefill-size",
        str(args.chunked_prefill_size),
        "--disable-prefill-cuda-graph",
    ]
    if args.enable_eagle3:
        cmd.extend(
            [
                "--speculative-algorithm",
                "EAGLE",
                "--speculative-num-steps",
                "3",
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                "4",
            ]
        )
    if args.extra_sglang_args:
        cmd.extend(args.extra_sglang_args)

    return cmd, env


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Launch an OpenAI-compatible SGLang server with Qwen3.8-27B Lookahead Hadamard-INT4 Sparse Attention.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--model-path",
        required=True,
        help="Path or HF ID for Qwen3.8-27B (recommended: Block-128 FP8).",
    )
    p.add_argument(
        "--sparse-ckpt",
        default=None,
        help="Local .pt path or HF repo spec (e.g. zky233/<repo> or hf://zky233/<repo>/l4_d128_polished_45M_64k.pt).",
    )
    p.add_argument(
        "--dense",
        action="store_true",
        help="Run matched dense FP8 baseline without activating sparse attention.",
    )
    p.add_argument("--hf-revision", default=None, help="Optional HF revision/commit for --sparse-ckpt.")
    p.add_argument("--hf-cache-dir", default=None, help="Optional HF cache directory.")
    p.add_argument(
        "--verify-sha256",
        default=None,
        help="Optional expected SHA-256 hex digest for the indexer checkpoint.",
    )
    p.add_argument("--python", default=sys.executable, help="Python interpreter with SGLang installed.")
    p.add_argument(
        "--sglang-mode",
        choices=("auto", "1.0", "0.5"),
        default="auto",
        help="Target SGLang API generation (auto detects installed sglang version).",
    )
    p.add_argument("--tp", type=int, default=4, help="Tensor-parallel size (4 matches Qwen3.8-27B's 4 KV heads).")
    p.add_argument("--host", default="0.0.0.0", help="Server bind host.")
    p.add_argument("--port", type=int, default=30000, help="Server HTTP port.")
    p.add_argument("--page-size", type=int, default=64, help="Paged KV cache page size.")
    p.add_argument("--context-length", type=int, default=131072, help="Maximum context length.")
    p.add_argument("--mem-fraction-static", type=float, default=0.78, help="Static KV/GDN memory fraction.")
    p.add_argument("--mamba-full-memory-ratio", type=float, default=0.22, help="GDN/Mamba memory pool ratio.")
    p.add_argument("--chunked-prefill-size", type=int, default=8192, help="Chunked prefill token budget.")
    p.add_argument("--enable-eagle3", action="store_true", help="Enable EAGLE-3 speculative decoding (3 steps, q=4).")
    p.add_argument("--sparse-arch", default="d128_s4", help="Sparse indexer architecture tag.")
    p.add_argument("--sparse-k", type=int, default=3072, help="Total selected tokens per full-attention layer.")
    p.add_argument("--sparse-sink", type=int, default=4, help="Pinned attention-sink tokens.")
    p.add_argument("--sparse-local", type=int, default=124, help="Pinned local-window tokens.")
    p.add_argument("--sparse-dense-above", type=int, default=0, help="Context threshold for dense fallback (0 = disabled).")
    p.add_argument(
        "--no-hadamard-int4",
        dest="hadamard_int4",
        action="store_false",
        default=True,
        help="Disable zero-retrain Hadamard-INT4 indexer keys.",
    )
    p.add_argument("--sync-mode", default="s3_ar", help="Side-stream all-reduce overlap schedule.")
    p.add_argument("--sync-slice-ctas", type=int, default=400, help="CTA budget per scorer slice.")
    p.add_argument(
        "--enable-legacy-fastpath",
        action="store_true",
        help="Enable SGLang 0.5.x fastpath hooks (ignored when --sglang-mode=1.0).",
    )
    p.add_argument(
        "--hook-dir",
        default=None,
        help="Directory to place the generated sitecustomize.py shim (defaults to a temp directory).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved launch command and sparse environment variables without starting the server.",
    )
    p.add_argument(
        "extra_sglang_args",
        nargs=argparse.REMAINDER,
        help="Additional arguments forwarded verbatim to `sglang.launch_server` (prefix with `--`).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.extra_sglang_args and args.extra_sglang_args[0] == "--":
        args.extra_sglang_args = args.extra_sglang_args[1:]

    if not args.dense and not args.sparse_ckpt:
        parser.error("Provide --sparse-ckpt <path_or_hf_repo> or pass --dense.")

    sglang_mode = (
        detect_sglang_mode(args.python) if args.sglang_mode == "auto" else args.sglang_mode
    )
    resolved_ckpt: Optional[Path] = None
    if not args.dense:
        if args.dry_run and parse_hf_ckpt_spec(args.sparse_ckpt) is not None:
            repo_id, filename = parse_hf_ckpt_spec(args.sparse_ckpt)  # type: ignore[misc]
            resolved_ckpt = Path(f"<hf:{repo_id}/{filename}>")
        else:
            resolved_ckpt = resolve_indexer_checkpoint(
                args.sparse_ckpt,
                revision=args.hf_revision,
                cache_dir=args.hf_cache_dir,
                expected_sha256=args.verify_sha256,
            )

    if args.hook_dir:
        hook_dir = Path(args.hook_dir).resolve()
        hook_dir.mkdir(parents=True, exist_ok=True)
        write_sitecustomize(hook_dir, repo_dir=REPO_ROOT)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="pdw_sglang_hook_")
        hook_dir = Path(temp_ctx.name)
        write_sitecustomize(hook_dir, repo_dir=REPO_ROOT)

    try:
        cmd, env = build_launch_plan(
            args,
            resolved_ckpt=resolved_ckpt,
            sglang_mode=sglang_mode,
            hook_dir=hook_dir,
        )
        sparse_env = {
            k: v
            for k, v in sorted(env.items())
            if k == "PYTHONPATH" or k.startswith("SGLANG_")
        }
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "sglang_mode": sglang_mode,
                        "command": cmd,
                        "shell": " ".join(shlex.quote(x) for x in cmd),
                        "env": sparse_env,
                    },
                    indent=2,
                )
            )
            return 0
        proc = subprocess.run(cmd, env=env, check=False)
        return int(proc.returncode)
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
