"""Numerical checks for the packed TabICLv2 dual FlashAttention variants."""

import importlib.util
import unittest
from pathlib import Path

import torch

# Load just the kernel adapter so the numerical tests also work without the
# optional estimator and pretraining dependencies.
spec = importlib.util.spec_from_file_location(
    "tabicl_dual_flash", Path(__file__).resolve().parents[1] / "src/tabicl/_model/dual_flash.py"
)
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)


def _reference(q, k, v, scale):
    q0, q1 = q.chunk(2, -1)
    k0, k1 = k.chunk(2, -1)
    v0, v1 = v.chunk(2, -1)
    p = ((q0 @ k0.transpose(-1, -2)) * scale).softmax(-1)
    ds = (q1 @ k0.transpose(-1, -2) + q0 @ k1.transpose(-1, -2)) * scale
    dp = p * (ds - (p * ds).sum(-1, keepdim=True))
    return torch.cat((p @ v0, p @ v1 + dp @ v0), -1)


def _ordinary_attention(q, k, v, *, softmax_scale):
    # Same layout and scale as the public Dao API. Round just the kernel output
    # in the low precision test. The high precision test also checks autograd.
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k = (x.transpose(1, 2).to(dtype) for x in (q, k))
    scores = (q @ k.transpose(-2, -1)) * softmax_scale
    return (scores.softmax(-1) @ v.transpose(1, 2).to(dtype)).transpose(1, 2).to(v.dtype)


class TestDualFlash(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def setUp(self):
        torch.manual_seed(609)

    def test_exact_outputs_and_all_input_gradients(self):
        for dim in (3, 16, 32, 65):
            with self.subTest(component_width=dim):
                inputs = tuple(torch.randn(2, n, 3, 2 * dim, dtype=torch.float64)
                               .transpose(1, 2).requires_grad_() for n in (3, 11, 11))
                scale = (2 * dim) ** -0.5
                actual = backend._dual_moments(*inputs, scale, _ordinary_attention)
                expected = _reference(*inputs, scale)
                grad = torch.randn_like(actual)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                                           torch.autograd.grad(expected, inputs, grad))

    def test_low_precision_and_cache_chunking(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                q, k, v = (torch.randn(2, 2, n, 64).to(dtype) for n in (7, 17, 17))
                scale = 0.125
                actual = backend._dual_moments(q, k, v, scale, _ordinary_attention)
                expected = _reference(q.float(), k.float(), v.float(), scale)
                rel_error = (actual.float() - expected).norm() / expected.norm()
                self.assertLess(rel_error.item(), .015)
                chunks = [backend._dual_moments(x, k, v, scale, _ordinary_attention)
                          for x in q.split(2, dim=2)]
                torch.testing.assert_close(torch.cat(chunks, 2), actual)

    def test_constant_tangent_scores_cancel_before_low_precision_products(self):
        # With constant K0 and K1 every tangent score is constant in its row.
        q = torch.randn(1, 2, 5, 32).half()
        k = torch.full((1, 2, 9, 32), 400., dtype=q.dtype)
        v = (1000 * torch.randn_like(k)).clamp(-4000, 4000)
        output = backend._dual_moments(q, k, v, .25, _ordinary_attention)
        expected = v.float().mean(2, keepdim=True).expand_as(output)
        torch.testing.assert_close(output.float(), expected, rtol=.003, atol=.5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for the Dao kernel")
    def test_installed_cuda_packages_against_dense_reference(self):
        inputs = tuple(torch.randn(2, 2, n, 64, device="cuda", dtype=torch.bfloat16,
                                   requires_grad=True) for n in (17, 41, 41))
        scale = 0.125
        expected = _reference(*(x.float() for x in inputs), scale)
        grad = torch.randn_like(expected)
        expected_grads = torch.autograd.grad(expected, inputs, grad)
        for version in (3, 4):
            with self.subTest(version=version):
                # The FA4 b43 release provides only forward on A100.
                training = version == 3 or torch.cuda.get_device_capability()[0] >= 9
                try:
                    with torch.set_grad_enabled(training):
                        actual = backend.dual_flash_attention(*inputs, scale=scale, version=version)
                except ImportError as error:
                    if not isinstance(error.__cause__, ModuleNotFoundError):
                        raise
                    self.skipTest(str(error))
                comparisons = [(actual, expected)]
                if training:
                    grads = torch.autograd.grad(actual, inputs, grad.to(actual.dtype))
                    comparisons.extend(zip(grads, expected_grads))
                for result, reference in comparisons:
                    error = (result.float() - reference.float()).norm() / reference.float().norm()
                    self.assertLess(error.item(), .05)
