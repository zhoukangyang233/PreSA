"""CPU unit tests for the standalone OpenAI-compatible PreSA SGLang launcher."""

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
from scripts._tb21_common import SPARSE_ARCH_ENV


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("zky233/PreSA-Qwen3.8-27B", ("zky233/PreSA-Qwen3.8-27B", launcher.DEFAULT_CKPT_FILENAME)),
        ("hf://zky233/PreSA-Qwen3.8-27B", ("zky233/PreSA-Qwen3.8-27B", launcher.DEFAULT_CKPT_FILENAME)),
        ("hf://zky233/PreSA-Qwen3.8-27B/custom.pt", ("zky233/PreSA-Qwen3.8-27B", "custom.pt")),
        ("zky233/PreSA-Qwen3.8-27B/v2/idx.pt", ("zky233/PreSA-Qwen3.8-27B", "v2/idx.pt")),
        ("/tmp/l4_d128_polished_45M_64k.pt", None),
        ("./checkpoints/l4_d128_polished_45M_64k.pt", None),
    ],
)
def test_parse_hf_ckpt_spec(spec, expected):
    assert launcher.parse_hf_ckpt_spec(spec) == expected


def test_effective_expected_sha256_defaults_to_canonical():
    assert (
        launcher.effective_expected_sha256("zky233/PreSA-Qwen3.8-27B", verify_sha256=None)
        == launcher.CANONICAL_CKPT_SHA256
    )
    assert (
        launcher.effective_expected_sha256("/tmp/l4_d128_polished_45M_64k.pt", verify_sha256=None)
        == launcher.CANONICAL_CKPT_SHA256
    )
    assert (
        launcher.effective_expected_sha256(
            "zky233/PreSA-Qwen3.8-27B", verify_sha256=None, no_verify_sha256=True
        )
        is None
    )
    assert (
        launcher.effective_expected_sha256("/tmp/custom_ckpt.pt", verify_sha256=None)
        is None
    )
    assert (
        launcher.effective_expected_sha256("/tmp/custom_ckpt.pt", verify_sha256="ABCD")
        == "abcd"
    )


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
        "hf://zky233/PreSA-Qwen3.8-27B/l4_d128_polished_45M_64k.pt",
        revision="main",
        expected_sha256=digest,
        download_fn=fake_download,
    )
    assert resolved == ckpt.resolve()
    assert calls == [
        {
            "repo_id": "zky233/PreSA-Qwen3.8-27B",
            "filename": "l4_d128_polished_45M_64k.pt",
            "revision": "main",
        }
    ]

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        launcher.resolve_indexer_checkpoint(str(ckpt), expected_sha256="0" * 64)


def test_build_launch_plan_matches_d128_s4_and_archived_extra_env(tmp_path):
    ckpt = tmp_path / "l4_d128_polished_45M_64k.pt"
    ckpt.write_bytes(b"ok")
    hook_dir = tmp_path / "hook"
    hook_dir.mkdir()

    parser = launcher.build_parser()
    # EAGLE speculative decoding is ON by default (q=4).
    args = parser.parse_args(
        [
            "--model-path",
            "Qwen/Qwen3.8-27B-FP8",
            "--sparse-ckpt",
            str(ckpt),
            "--sglang-mode",
            "1.0",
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
    assert env["SGLANG_QWEN38_SPARSE_K"] == "3072"
    assert env["SGLANG_SPARSE_SINK_TOKENS"] == "4"
    assert env["SGLANG_SPARSE_LOCAL_WINDOW"] == "124"
    assert env["SGLANG_SPARSE_DENSE_ABOVE_LEN"] == "0"
    assert env["SGLANG_SPARSE_PREDICTIVE_SHIFT"] == "4"
    assert env["SGLANG_SPARSE_SYNC_ONLY_SLICE"] == "1"
    assert env["SGLANG_SPARSE_PREFILL_K_OVERLAP"] == "0"
    assert env["SGLANG_SPARSE_W7_BALANCED"] == "1"
    assert env["SGLANG_SPARSE_IK_FP8"] == "1"
    assert env["SGLANG_SPARSE_IK_INT4_HAD"] == "1"
    assert env["PYTHONPATH"].startswith(f"{hook_dir}:{REPO_ROOT}")

    # Every non-legacy sparse env key in SPARSE_ARCH_ENV["d128_s4"] and the archived
    # 32x128K decode receipt must match exactly.
    archived = json.loads(
        (REPO_ROOT / "results/decode_speed/sparse_c32_128k.json").read_text()
    )["extra_env"]
    for k, v in SPARSE_ARCH_ENV["d128_s4"].items():
        if k.startswith(("SGLANG_FASTPATH_", "SGLANG_GDN_")):
            assert k not in env
            continue
        assert env[k] == v, f"Mismatch vs SPARSE_ARCH_ENV[d128_s4] for {k}"
        if k in archived:
            assert env[k] == archived[k], f"Mismatch vs archived extra_env for {k}"

    # Verify --no-eagle disables speculative flags.
    no_eagle_args = parser.parse_args(
        ["--model-path", "Qwen/Qwen3.8-27B-FP8", "--sparse-ckpt", str(ckpt), "--no-eagle"]
    )
    no_eagle_cmd, _ = launcher.build_launch_plan(
        no_eagle_args,
        resolved_ckpt=ckpt,
        sglang_mode="1.0",
        hook_dir=hook_dir,
        base_env={"PATH": "/usr/bin"},
    )
    assert "--speculative-algorithm" not in no_eagle_cmd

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
            "zky233/PreSA-Qwen3.8-27B",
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
    assert data["expected_sha256"] == launcher.CANONICAL_CKPT_SHA256
    assert data["env"]["SGLANG_SPARSE_PREDICTIVE_SHIFT"] == "4"
    assert data["env"]["SGLANG_SPARSE_SYNC_ONLY_SLICE"] == "1"
    assert data["env"]["SGLANG_SPARSE_IK_INT4_HAD"] == "1"
    assert (hook_dir / "sitecustomize.py").is_file()
