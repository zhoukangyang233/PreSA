#!/usr/bin/env python3
"""Standalone OpenAI-compatible SGLang launcher for PreSA on Qwen3.8-27B.

Supports stock SGLang 1.0.0 (no fork, no `DecoderLayer.forward` patch; runtime
hooks into `FlashAttentionBackend` and model attention boundaries) and SGLang
0.5.17/0.5.23.

Pulls sparse architecture defaults directly from `scripts._tb21_common.SPARSE_ARCH_ENV`
so the launched environment stays in lockstep with the benchmarked `d128_s4` recipe,
enables native MTP EAGLE speculative decoding (`q=4`) by default, and verifies
the canonical SHA-256 digest automatically when loading `l4_d128_polished_45M_64k.pt`.

Examples:
    # Serve PreSA on stock SGLang 1.0.0 using the Hugging Face checkpoint:
    python3 scripts/serve_qwen38_sparse.py \
        --model-path Qwen/Qwen3.8-27B-FP8 \
        --sparse-ckpt zky233/PreSA-Qwen3.8-27B \
        --tp 4 --port 30000

    # Print the resolved command and environment without launching:
    python3 scripts/serve_qwen38_sparse.py \
        --model-path Qwen/Qwen3.8-27B-FP8 \
        --sparse-ckpt zky233/PreSA-Qwen3.8-27B \
        --dry-run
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
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._tb21_common import SPARSE_ARCH_ENV

DEFAULT_HF_REPO_ID = "zky233/PreSA-Qwen3.8-27B"
DEFAULT_CKPT_FILENAME = "l4_d128_polished_45M_64k.pt"
CANONICAL_CKPT_SHA256 = (
    "0dc5198fb98ac64ba2aacb8bbd0b479ab90b6a26ab7f608e54a5ef7d18288359"
)

# Keys from SPARSE_ARCH_ENV that only apply to the 0.5.x fastpath stack, not stock SGLang 1.0.0.
_LEGACY_FASTPATH_PREFIXES = ("SGLANG_FASTPATH_", "SGLANG_GDN_")


def sitecustomize_source(repo_dir: Path = REPO_ROOT) -> str:
    """Return sitecustomize.py that registers PreSA runtime hooks in every worker."""
    repo_str = str(Path(repo_dir).resolve())
    lines = [
        "import os, sys",
        f"_repo = {repo_str!r}",
        "if _repo not in sys.path:",
        "    sys.path.insert(0, _repo)",
        "if os.environ.get('SGLANG_QWEN38_FASTPATH', '0') == '1':",
        "    try:",
        "        import sparseattn.decode.sglang_qwen38_fastpath as _fp",
        "        _fp.install()",
        "    except Exception as _e:",
        "        print(f'[sitecustomize] fastpath install skipped: {_e}', flush=True)",
        "if os.environ.get('SGLANG_QWEN38_SPARSE_CKPT', '').strip():",
        "    import sparseattn.decode.sglang_qwen38_sparse as _sp",
        "    _sp.install()",
    ]
    return "\n".join(lines) + "\n"


def write_sitecustomize(hook_dir: Path, repo_dir: Path = REPO_ROOT) -> Path:
    hook_dir.mkdir(parents=True, exist_ok=True)
    path = hook_dir / "sitecustomize.py"
    path.write_text(sitecustomize_source(repo_dir), encoding="utf-8")
    return path


def parse_hf_ckpt_spec(spec: str) -> Optional[Tuple[str, str]]:
    """Parse `hf://<org>/<repo>[/<file>]` or `<org>/<repo>[/<file>]` into `(repo_id, filename)`.

    Returns None when `spec` refers to a local filesystem path.
    """
    raw = (spec or "").strip()
    if not raw:
        return None
    if raw.startswith("hf://"):
        body = raw[len("hf://") :].strip("/")
        parts = [p for p in body.split("/") if p]
        if len(parts) < 2:
            raise ValueError(
                f"Invalid Hugging Face spec {spec!r}; expected hf://<org>/<repo>[/<filename>]"
            )
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = "/".join(parts[2:]) if len(parts) > 2 else DEFAULT_CKPT_FILENAME
        return repo_id, filename

    if raw.startswith(("/", "./", "../", "~")) or raw.endswith((".pt", ".pth", ".bin", ".safetensors")):
        if Path(os.path.expanduser(raw)).exists() or raw.startswith(("/", "./", "../", "~")):
            return None
        parts = [p for p in raw.split("/") if p]
        if len(parts) >= 3 and not parts[0].startswith("."):
            return f"{parts[0]}/{parts[1]}", "/".join(parts[2:])
        return None

    local_candidate = Path(os.path.expanduser(raw))
    if local_candidate.exists():
        return None

    parts = [p for p in raw.split("/") if p]
    if len(parts) == 2:
        return f"{parts[0]}/{parts[1]}", DEFAULT_CKPT_FILENAME
    if len(parts) > 2:
        return f"{parts[0]}/{parts[1]}", "/".join(parts[2:])
    return None


def _verify_sha256(path: Path, expected_sha256: str) -> None:
    expected = expected_sha256.strip().lower()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )


def effective_expected_sha256(
    ckpt_spec: str,
    *,
    verify_sha256: Optional[str],
    no_verify_sha256: bool = False,
) -> Optional[str]:
    """Resolve the SHA-256 digest to enforce for `ckpt_spec`.

    Automatically enforces `CANONICAL_CKPT_SHA256` whenever the target file is
    `l4_d128_polished_45M_64k.pt`, unless `--no-verify-sha256` is explicitly set.
    """
    if no_verify_sha256:
        return None
    if verify_sha256:
        return verify_sha256.strip().lower()
    hf_spec = parse_hf_ckpt_spec(ckpt_spec)
    filename = hf_spec[1] if hf_spec is not None else Path(os.path.expanduser(ckpt_spec)).name
    if Path(filename).name == DEFAULT_CKPT_FILENAME:
        return CANONICAL_CKPT_SHA256
    return None


def resolve_indexer_checkpoint(
    spec: str,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    download_fn: Optional[Callable[..., str]] = None,
) -> Path:
    """Resolve a local `.pt` checkpoint path or download one from Hugging Face Hub."""
    hf_spec = parse_hf_ckpt_spec(spec)
    if hf_spec is None:
        local = Path(os.path.expanduser(spec)).resolve()
        if not local.is_file():
            raise FileNotFoundError(
                f"Indexer checkpoint not found at {local}. "
                f"Pass a valid local .pt file or a Hugging Face repo ID (e.g. {DEFAULT_HF_REPO_ID})."
            )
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

    # Avoid unintended legacy 0.5.x fastpath patches on stock SGLang 1.0.0.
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
        if args.sparse_arch not in SPARSE_ARCH_ENV:
            raise ValueError(
                f"Unknown --sparse-arch {args.sparse_arch!r}; expected one of {sorted(SPARSE_ARCH_ENV)}"
            )

        # Start from the canonical benchmarked arch env (`SPARSE_ARCH_ENV[arch]`),
        # filtering 0.5.x-only fastpath/GDN keys when targeting stock SGLang 1.0.0.
        for k, v in SPARSE_ARCH_ENV[args.sparse_arch].items():
            if sglang_mode == "1.0" and k.startswith(_LEGACY_FASTPATH_PREFIXES):
                continue
            env[k] = v

        # Runtime-read sparse checkpoint & selection geometry env vars.
        env["SGLANG_QWEN38_SPARSE_CKPT"] = str(resolved_ckpt)
        env["SGLANG_QWEN38_SPARSE_K"] = str(args.sparse_k)
        env["SGLANG_SPARSE_SINK_TOKENS"] = str(args.sparse_sink)
        env["SGLANG_SPARSE_LOCAL_WINDOW"] = str(args.sparse_local)
        env["SGLANG_SPARSE_DENSE_ABOVE_LEN"] = str(args.sparse_dense_above)

        # CLI overrides on top of the canonical arch env.
        if not args.hadamard_int4:
            env["SGLANG_SPARSE_IK_INT4_HAD"] = "0"
        if args.sync_mode is not None:
            env["SGLANG_SPARSE_SYNC_MODE"] = args.sync_mode
        if args.sync_slice_ctas is not None:
            env["SGLANG_SPARSE_SYNC_SLICE_CTAS"] = str(args.sync_slice_ctas)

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
    if args.enable_eagle:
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
        description="Launch an OpenAI-compatible SGLang server with PreSA (L-4 Lookahead Hadamard-INT4 Sparse Attention) on Qwen3.8-27B.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--model-path",
        required=True,
        help="Path or HF ID for Qwen3.8-27B (e.g. Qwen/Qwen3.8-27B-FP8 or locally quantized Block-128 FP8).",
    )
    p.add_argument(
        "--sparse-ckpt",
        default=None,
        help=f"Local .pt path or HF repo spec (e.g. {DEFAULT_HF_REPO_ID} or hf://{DEFAULT_HF_REPO_ID}/{DEFAULT_CKPT_FILENAME}).",
    )
    p.add_argument(
        "--dense",
        action="store_true",
        help="Run dense FA3 FP8 serving without activating sparse attention (same flags/memory caps as sparse).",
    )
    p.add_argument("--hf-revision", default=None, help="Optional HF revision/commit for --sparse-ckpt.")
    p.add_argument("--hf-cache-dir", default=None, help="Optional HF cache directory.")
    p.add_argument(
        "--verify-sha256",
        default=None,
        help=f"Expected SHA-256 hex digest (defaults automatically to canonical digest for {DEFAULT_CKPT_FILENAME}).",
    )
    p.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help="Disable automatic SHA-256 verification for the canonical checkpoint.",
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
    eagle_grp = p.add_mutually_exclusive_group()
    eagle_grp.add_argument(
        "--enable-eagle",
        "--enable-eagle3",
        dest="enable_eagle",
        action="store_true",
        default=True,
        help="Enable SGLang EAGLE speculative decoding on Qwen3.8-27B's native MTP head (3 steps, q=4; on by default).",
    )
    eagle_grp.add_argument(
        "--no-eagle",
        dest="enable_eagle",
        action="store_false",
        help="Disable EAGLE speculative decoding.",
    )
    p.add_argument(
        "--sparse-arch",
        default="d128_s4",
        choices=sorted(SPARSE_ARCH_ENV.keys()),
        help="Canonical sparse architecture profile from scripts/_tb21_common.py.",
    )
    p.add_argument("--sparse-k", type=int, default=3072, help="Total selected tokens per full-attention layer.")
    p.add_argument("--sparse-sink", type=int, default=4, help="Pinned attention-sink tokens.")
    p.add_argument("--sparse-local", type=int, default=124, help="Pinned local-window tokens.")
    p.add_argument("--sparse-dense-above", type=int, default=0, help="Context threshold for dense fallback (0 = disabled).")
    p.add_argument(
        "--no-hadamard-int4",
        dest="hadamard_int4",
        action="store_false",
        default=True,
        help="Disable on-the-fly Hadamard-INT4 indexer keys (falls back to FP8/BF16 keys).",
    )
    p.add_argument("--sync-mode", default=None, help="Override SGLANG_SPARSE_SYNC_MODE (default from arch profile: s3_ar).")
    p.add_argument("--sync-slice-ctas", type=int, default=None, help="Override SGLANG_SPARSE_SYNC_SLICE_CTAS (default: 400).")
    p.add_argument(
        "--enable-legacy-fastpath",
        action="store_true",
        help="On SGLang 0.5.x only, also activate sglang_qwen38_fastpath patches.",
    )
    p.add_argument("--hook-dir", default=None, help="Optional persistent directory for generated sitecustomize.py.")
    p.add_argument("--dry-run", action="store_true", help="Print resolved launch JSON without starting SGLang.")
    p.add_argument(
        "extra_sglang_args",
        nargs=argparse.REMAINDER,
        help="Additional arguments forwarded to sglang.launch_server (place after `--`).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.extra_sglang_args and args.extra_sglang_args[0] == "--":
        args.extra_sglang_args = args.extra_sglang_args[1:]

    if not args.dense and not args.sparse_ckpt:
        parser.error("Pass --sparse-ckpt <local.pt | org/repo> or --dense.")

    sglang_mode = (
        detect_sglang_mode(args.python)
        if args.sglang_mode == "auto"
        else args.sglang_mode
    )

    resolved_ckpt: Optional[Path] = None
    expected_sha256: Optional[str] = None
    if not args.dense:
        expected_sha256 = effective_expected_sha256(
            args.sparse_ckpt,
            verify_sha256=args.verify_sha256,
            no_verify_sha256=args.no_verify_sha256,
        )
        if args.dry_run and parse_hf_ckpt_spec(args.sparse_ckpt) is not None:
            repo_id, filename = parse_hf_ckpt_spec(args.sparse_ckpt)  # type: ignore[misc]
            resolved_ckpt = Path(f"<hf:{repo_id}/{filename}>")
        else:
            resolved_ckpt = resolve_indexer_checkpoint(
                args.sparse_ckpt,
                revision=args.hf_revision,
                cache_dir=args.hf_cache_dir,
                expected_sha256=expected_sha256,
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
                        "expected_sha256": expected_sha256,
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
