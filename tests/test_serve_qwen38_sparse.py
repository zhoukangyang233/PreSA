"""CPU unit tests for the standalone OpenAI-compatible sparse SGLang launcher."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import serve_qwen38_sparse as launcher


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("zky233/Qwen3.8-27B-Lookahead-Indexer", ("zky233/Qwen3.8-27B-Lookahead-Indexer", launcher.DEFAULT_CKPT_FILENAME)),
        ("hf://zky233/Qwen3.8-27B-Lookahead-Indexer", ("zky233/Qwen3.8-27B-Lookahead-Indexer", launcher.DEFAULT_CKPT_FILENAME)),
        ("hf://zky233/Qwen3.8-27B-Lookahead-Indexer/custom.pt", ("zky233/Qwen3.8-27B-Lookahead-Indexer", "custom.pt")),
        ("zky233/Qwen3.8-27B-Lookahead-Indexer/v2/idx.pt", ("zky233/Qwen3.8-27B-Lookahead-Indexer", "v2/idx.pt")),
        ("/tmp/l4_d128_polished_45M_64k.pt", None),
        ("./checkpoints/l4_d128_polished_45M_64k.pt", None),
    ],
)
def test_parse_hf_ckpt_spec(spec, expected):
    assert launcher.parse_hf_ckpt_spec(spec) == expected


def test_resolve_local_and_hf_checkpoint_with_sha256(tmp_path):
    ckpt = tmp_path / "l4_d128_polished_45M_64k.pt"
    payload = b"dummy-indexer-weights"
    ckpt.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    assert launcher.resolve_indexer_checkpoint(str(ckpt), expected_sha256=digest) == ckpt.resolve()

    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return str(ckpt)

    resolved = launcher.resolve_indexer_checkpoint(
        "hf://zky233/my-indexer/l4_d128_polished_45M_64k.pt",
        revision="main",
        expected_sha256=digest,
        download_fn=fake_download,
    )
    assert resolved == ckpt.resolve()
    assert calls == [
        {
            "repo_id": "zky233/my-indexer",
            "filename": "l4_d128_polished_45M_64k.pt",
            "revision": "main",
        }
    ]

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        launcher.resolve_indexer_checkpoint(str(ckpt), expected_sha256="0" * 64)


def test_build_launch_plan_sglang10_and_dense_and_eagle3(tmp_path):
    ckpt = tmp_path / "l4_d128_polished_45M_64k.pt"
    ckpt.write_bytes(b"ok")
    hook_dir = tmp_path / "hook"
    hook_dir.mkdir()

    parser = launcher.build_parser()
    args = parser.parse_args(
        [
            "--model-path",
            "Qwen/Qwen3.8-27B-FP8",
            "--sparse-ckpt",
            str(ckpt),
            "--sglang-mode",
            "1.0",
            "--enable-eagle3",
            "--",
            "--max-running-requests",
            "64",
        ]
    )
    args.extra_sglang_args = args.extra_sglang_args[1:]

    cmd, env = launcher.build_launch_plan(
        args,
        resolved_ckpt=ckpt,
        sglang_mode="1.0",
        hook_dir=hook_dir,
        base_env={"PATH": "/usr/bin"},
    )
    assert cmd[1:3] == ["-m", "sglang.launch_server"]
    assert "--kv-cache-dtype" in cmd and cmd[cmd.index("--kv-cache-dtype") + 1] == "bf16"
    assert "--mamba-ssm-dtype" in cmd and cmd[cmd.index("--mamba-ssm-dtype") + 1] == "float32"
    assert "--page-size" in cmd and cmd[cmd.index("--page-size") + 1] == "64"
    assert "--speculative-algorithm" in cmd and cmd[cmd.index("--speculative-algorithm") + 1] == "EAGLE"
    assert "--max-running-requests" in cmd
    assert env["SGLANG_QWEN38_FASTPATH"] == "0"
    assert env["SGLANG_QWEN38_SPARSE_CKPT"] == str(ckpt)
    assert env["SGLANG_SPARSE_IK_INT4_HAD"] == "1"
    assert env["SGLANG_SPARSE_SYNC_MODE"] == "s3_ar"
    assert "SGLANG_SPARSE_DOWN_PROJ_AR_OVERLAP" not in env
    assert env["PYTHONPATH"].startswith(f"{hook_dir}:{REPO_ROOT}")

    dense_args = parser.parse_args(["--model-path", "Qwen/Qwen3.8-27B-FP8", "--dense", "--sglang-mode", "1.0"])
    _, dense_env = launcher.build_launch_plan(
        dense_args,
        resolved_ckpt=None,
        sglang_mode="1.0",
        hook_dir=hook_dir,
        base_env={"SGLANG_QWEN38_SPARSE_CKPT": "/stale/path.pt"},
    )
    assert "SGLANG_QWEN38_SPARSE_CKPT" not in dense_env


def test_cli_dry_run_hf_spec_emits_valid_json(tmp_path):
    hook_dir = tmp_path / "hook"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "serve_qwen38_sparse.py"),
            "--model-path",
            "Qwen/Qwen3.8-27B-FP8",
            "--sparse-ckpt",
            "hf://zky233/example-indexer",
            "--sglang-mode",
            "1.0",
            "--hook-dir",
            str(hook_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["sglang_mode"] == "1.0"
    assert data["env"]["SGLANG_SPARSE_IK_INT4_HAD"] == "1"
    assert (hook_dir / "sitecustomize.py").is_file()
