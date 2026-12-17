"""Tests for the OpenEvolve KernelBench CUDA-implementation gate."""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = (
    ROOT
    / "benchmarking"
    / "agents"
    / "openevolve"
    / "kernelbench"
    / "evaluator_template.py"
)
spec = importlib.util.spec_from_file_location("oe_kb_evaluator_template", TEMPLATE)
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


class CudaHeuristicTests(unittest.TestCase):
    def test_cuda_kernel_with_launch_is_accepted(self):
        source = '''
#include <cuda_runtime.h>
__global__ void add(float* x, int n) { }
torch::Tensor add_cuda(torch::Tensor x) {
    add<<<1, 1>>>(x.data_ptr<float>(), 1);
    return x;
}
'''
        result = evaluator.detect_cuda_implementation(source)
        self.assertTrue(result["has_cuda"])
        self.assertIn("__global__", result["evidence"])
        self.assertIn("kernel_launch", result["evidence"])

    def test_reference_wrapper_is_rejected(self):
        source = '''
class ModelNew(nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)
'''
        result = evaluator.detect_cuda_implementation(source)
        self.assertFalse(result["has_cuda"])
        self.assertEqual(result["evidence"], "none")

    def test_triton_only_is_rejected(self):
        source = '''
import triton
@triton.jit
def kernel(x):
    pass
'''
        result = evaluator.detect_cuda_implementation(source)
        self.assertFalse(result["has_cuda"])
        self.assertIn("triton", result["evidence"])

    def test_placeholder_kernel_without_launch_is_rejected(self):
        source = '''
#include <cuda_runtime.h>
__global__ void custom_kernel(const float* input, float* output, int size) { }
'''
        result = evaluator.detect_cuda_implementation(source)
        self.assertFalse(result["has_cuda"])

    def test_cuda_launch_api_is_accepted(self):
        source = '''
__global__ void add(float* x) { }
void launch(float* x) { cudaLaunchKernel((void*)add, dim3(1), dim3(1), args); }
'''
        result = evaluator.detect_cuda_implementation(source)
        self.assertTrue(result["has_cuda"])
        self.assertIn("kernel_launch", result["evidence"])


if __name__ == "__main__":
    unittest.main()
