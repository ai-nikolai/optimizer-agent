"""GPU-free guards for the Slurm launchers and the platform helper.

These tests do not import torch; they only parse the shell scripts and exercise
``benchmarking/scripts/slurm_env.sh`` in a subprocess. Run with:

    python -m pytest tests -q
"""

import subprocess
import unittest
from pathlib import Path


class LauncherTests(unittest.TestCase):
    REPO_ROOT = Path(__file__).resolve().parents[1]
    SLURM_ENV = REPO_ROOT / "benchmarking" / "scripts" / "slurm_env.sh"

    def test_shell_syntax(self):
        scripts = sorted((self.REPO_ROOT / "benchmarking").rglob("*.sh"))
        self.assertTrue(scripts)
        for script in scripts:
            with self.subTest(script=str(script)):
                proc = subprocess.run(
                    ["bash", "-n", str(script)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_backend_detection_override(self):
        out = subprocess.check_output(
            [
                "bash",
                "-c",
                f'source "{self.SLURM_ENV}"; '
                "OA_BACKEND=amd oa_platform; OA_BACKEND=nvidia oa_platform",
            ],
            text=True,
        )
        self.assertEqual(out.split(), ["amd", "nvidia"])

    def test_gpu_env_amd(self):
        out = subprocess.check_output(
            [
                "bash",
                "-c",
                f'source "{self.SLURM_ENV}"; '
                "OA_BACKEND=amd ROCM_HOME=/opt/rocm oa_export_gpu_env 2; "
                'printf "%s|%s|%s|%s" "$HIP_VISIBLE_DEVICES" '
                '"$CUDA_VISIBLE_DEVICES" "${CUDA_HOME:-unset}" '
                '"$PYTORCH_ROCM_ARCH"',
            ],
            text=True,
        )
        self.assertEqual(out, "2|2|unset|gfx942")

    def test_gpu_env_nvidia(self):
        out = subprocess.check_output(
            [
                "bash",
                "-c",
                f'source "{self.SLURM_ENV}"; '
                "OA_BACKEND=nvidia CUDA_HOME=/usr/local/cuda oa_export_gpu_env 1; "
                'printf "%s|%s" "$CUDA_VISIBLE_DEVICES" "$CUDA_HOME"',
            ],
            text=True,
        )
        self.assertEqual(out, "1|/usr/local/cuda")

    def test_hide_gpus(self):
        out = subprocess.check_output(
            [
                "bash",
                "-c",
                f'source "{self.SLURM_ENV}"; oa_hide_gpus; '
                'printf "[%s][%s]" "$CUDA_VISIBLE_DEVICES" "$HIP_VISIBLE_DEVICES"',
            ],
            text=True,
        )
        self.assertEqual(out, "[][]")

    def test_external_server_detection(self):
        out = subprocess.check_output(
            [
                "bash",
                "-c",
                f'source "{self.SLURM_ENV}"; '
                "if oa_server_is_external; then echo external; else echo local; fi; "
                "MODEL_URL=http://example:8000; "
                "if oa_server_is_external; then echo external; else echo local; fi",
            ],
            text=True,
        )
        self.assertEqual(out.split(), ["local", "external"])


if __name__ == "__main__":
    unittest.main()
