"""Attention integration tests without importing optional sklearn estimators.

Run from the ComplexAttention workspace with:
python -m unittest discover -s tabicl/tests -p test_attention_variants.py
"""

import importlib
import importlib.util
import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F


def _private_module(name):
    package_name = "_tabicl_attention_variant_tests"
    root = Path(__file__).resolve().parents[1] / "src/tabicl"
    for package, path in ((package_name, root), (package_name + "._model", root / "_model")):
        if package not in sys.modules:
            module = types.ModuleType(package)
            module.__path__ = [str(path)]
            module.__package__ = package
            sys.modules[package] = module
    return importlib.import_module(package_name + "._model." + name)


class TestExplicitFlashAttentionVariants(unittest.TestCase):
    def test_selects_version_after_full_head_scaling_and_flattens_batches(self):
        attention = _private_module("attention")
        query = torch.randn(2, 3, 2, 5, 16, dtype=torch.bfloat16)
        key = torch.randn(2, 3, 2, 7, 16, dtype=torch.bfloat16)
        value = torch.randn_like(key)
        for variant, version in (("dual_fa3", 3), ("dual_fa4", 4)):
            flash = Mock(side_effect=lambda q, k, v, **kwargs: q)
            scale_query = Mock(side_effect=lambda q, length: q.float() * length)
            modules = {
                attention.__package__ + ".dual_flash": types.SimpleNamespace(dual_flash_attention=flash),
                "complex_attention": None,
            }
            with self.subTest(variant=variant), patch.dict(sys.modules, modules), torch.autocast("cpu"):
                result = attention.sdpa_with_flattened_batch(
                    query, key, value, ssmax_layer=scale_query, attention_variant=variant
                )
                scale_query.assert_called_once()
                q, k, v = flash.call_args.args
                self.assertEqual(flash.call_args.kwargs, {"scale": 16 ** -0.5, "version": version})
                self.assertEqual(q.shape, (6, 2, 5, 16))
                torch.testing.assert_close(k, key.flatten(0, 1))
                torch.testing.assert_close(v, value.flatten(0, 1))
                torch.testing.assert_close(result, (query.float() * 7).bfloat16())

    def test_rejects_masks_and_attention_dropout(self):
        attention = _private_module("attention")
        packed = torch.randn(1, 2, 4, 16)
        for variant in ("dual_fa3", "dual_fa4"):
            for kwargs in ({"attn_mask": torch.ones(4, 4, dtype=torch.bool)}, {"dropout_p": 0.1}):
                with self.subTest(variant=variant, kwargs=kwargs), self.assertRaisesRegex(
                    ValueError, "masks or nonzero dropout"
                ):
                    attention.sdpa_with_flattened_batch(packed, packed, packed, attention_variant=variant, **kwargs)


@unittest.skipUnless(importlib.util.find_spec("complex_attention") is not None, "Requires ComplexAttention")
class TestAttentionVariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layers = _private_module("layers")
        cls.encoders = _private_module("encoders")
        cls.cache = _private_module("kv_cache")
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(132288)

    def _reference(self, layer, query, context, mask=None):
        from complex_attention import dual_reference_attention

        width, heads = layer.embed_dim, layer.num_heads
        projected = [
            F.linear(value, layer.in_proj_weight[index * width : (index + 1) * width],
                     layer.in_proj_bias[index * width : (index + 1) * width])
            .reshape(value.size(0), value.size(1), heads, width // heads).transpose(1, 2)
            for index, value in enumerate((query, context, context))
        ]
        q, k, v = projected
        q = layer.ssmax_layer(q, k.size(-2))
        # The independent reference uses the projection's AMP dtype after
        # full-head scaling, including SSMax's FP32 learned scale parameters.
        q, k, v = (value.to(v.dtype) for value in (q, k, v))
        output, _ = dual_reference_attention(
            *q.chunk(2, -1), *k.chunk(2, -1), *v.chunk(2, -1),
            scale=(width // heads) ** -0.5,
            attn_mask=mask,
            dropout_p=layer.dropout if layer.training else 0.0,
        )
        packed = torch.cat(output, -1).transpose(1, 2).reshape(query.shape)
        return F.linear(packed, layer.out_proj.weight, layer.out_proj.bias)

    def test_dual_qassmax_projections_and_all_gradients_match_reference(self):
        layer = self.layers.MultiheadAttention(32, 2, ssmax=True, attention_variant="dual")
        with torch.no_grad():
            layer.ssmax_layer.query_mlp[-1].weight.normal_(std=.01)
        query = torch.randn(2, 5, 32, requires_grad=True)
        context = torch.randn(2, 7, 32, requires_grad=True)
        requested = (query, context, *layer.parameters())
        cotangent = torch.randn_like(query)
        actual = layer(query, context, context)
        expected = self._reference(layer, query, context)
        actual_grad = torch.autograd.grad(actual, requested, cotangent)
        expected_grad = torch.autograd.grad(expected, requested, cotangent)
        for value, reference in zip((actual, *actual_grad), (expected, *expected_grad)):
            torch.testing.assert_close(value, reference, rtol=2e-5, atol=2e-5)

    def test_mask_and_dropout_fallback_keep_dual_algebra(self):
        layer = self.layers.MultiheadAttention(32, 2, dropout=.25, ssmax=True, attention_variant="dual")
        query, context = torch.randn(2, 5, 32), torch.randn(2, 7, 32)
        mask = torch.zeros(5, 7)
        mask[:, -2:] = -float("inf")
        mask[-1] = -float("inf")
        torch.manual_seed(123)
        actual = layer(query, context, context, attn_mask=mask)
        torch.manual_seed(123)
        expected = self._reference(layer, query, context, mask)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
        self.assertTrue(torch.isfinite(actual).all())

    def test_train_only_context_and_cached_query_chunks_are_equivalent(self):
        encoder = self.encoders.Encoder(
            num_blocks=2, d_model=32, nhead=2, dim_feedforward=64,
            ssmax=True, zero_init=False, attention_variant="dual",
        ).eval()
        src, train_size = torch.randn(2, 11, 32), 7
        with torch.inference_mode():
            expected = encoder(src, train_size=train_size)
            perturbed = src.clone()
            perturbed[:, train_size + 1 :] += 100 * torch.randn_like(perturbed[:, train_size + 1 :])
            changed = encoder(perturbed, train_size=train_size)
            torch.testing.assert_close(changed[:, :train_size + 1], expected[:, :train_size + 1])
            cache = self.cache.KVCache()
            encoder.forward_with_cache(src[:, :train_size], cache, train_size=train_size)
            actual = torch.cat([
                encoder.forward_with_cache(chunk, cache, use_cache=True, store_cache=False)
                for chunk in src[:, train_size:].split(2, dim=1)
            ], dim=1)
            torch.testing.assert_close(actual, expected[:, train_size:], rtol=2e-5, atol=2e-5)
            self.assertTrue(all(entry.key.size(-2) == train_size for entry in cache.kv.values()))

    def test_checkpoint_config_preserves_variant_and_projection_shapes(self):
        TabICL = _private_module("tabicl").TabICL
        config = dict(embed_dim=16, col_num_blocks=1, col_nhead=2, col_num_inds=4,
                      row_num_blocks=1, row_nhead=2, row_num_cls=2,
                      icl_num_blocks=1, icl_nhead=2)
        real = TabICL(**config)
        self.assertEqual(real.icl_attention_variant, "real")
        for variant in _private_module("attention").ATTENTION_VARIANTS:
            with self.subTest(variant=variant):
                variant_config = dict(config, icl_attention_variant=variant)
                model = TabICL(**variant_config)
                model.load_state_dict(real.state_dict(), strict=True)
                self.assertEqual({key: value.shape for key, value in real.state_dict().items()},
                                 {key: value.shape for key, value in model.state_dict().items()})
                stream = io.BytesIO()
                torch.save({"config": variant_config, "state_dict": model.state_dict()}, stream)
                stream.seek(0)
                checkpoint = torch.load(stream, weights_only=True)
                restored = TabICL(**checkpoint["config"])
                restored.load_state_dict(checkpoint["state_dict"], strict=True)
                self.assertEqual(restored.icl_attention_variant, variant)
                for name, module in restored.named_modules():
                    if isinstance(module, self.layers.MultiheadAttention):
                        expected = variant if name.startswith("icl_predictor.") else "real"
                        self.assertEqual(module.attention_variant, expected)

    def test_experimental_presets_reject_masks_and_dropout(self):
        query, context = torch.randn(1, 3, 32), torch.randn(1, 7, 32)
        for variant in ("dual_retrieval", "dual_int8_kv", "dual_int8_tangent"):
            with self.subTest(variant=variant):
                layer = self.layers.MultiheadAttention(32, 2, dropout=.2, attention_variant=variant)
                with self.assertRaisesRegex(ValueError, "nonzero dropout"):
                    layer(query, context, context)
                layer.eval()
                with self.assertRaisesRegex(ValueError, "masks"):
                    layer(query, context, context, attn_mask=torch.ones(3, 7, dtype=torch.bool))

    def test_experimental_presets_preserve_cached_query_chunk_independence(self):
        modules = ("complex_attention._dual_retrieval", "complex_attention.experimental.dual_quantized")
        if any(importlib.util.find_spec(name) is None for name in modules):
            self.skipTest("Experimental ComplexAttention backends are unavailable")
        query, context = torch.randn(1, 5, 32), torch.randn(1, 769, 32)
        for variant in ("dual_retrieval", "dual_int8_kv", "dual_int8_tangent"):
            with self.subTest(variant=variant), torch.inference_mode():
                layer = self.layers.MultiheadAttention(32, 2, ssmax=True, attention_variant=variant).eval()
                expected, key, value = layer(query, context, context, need_kv=True)
                cache = self.cache.KVCacheEntry(key=key, value=value)
                actual = torch.cat([
                    layer(chunk, cached_kv=cache) for chunk in query.split(2, dim=1)
                ], dim=1)
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    def test_invalid_variant_and_odd_dual_head_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "variant"):
            self.layers.MultiheadAttention(32, 2, attention_variant="unknown")
        with self.assertRaisesRegex(ValueError, "even head"):
            self.layers.MultiheadAttention(24, 8, attention_variant="dual")

    def test_training_parser_exposes_real_default_and_dual_opt_in(self):
        root = Path(__file__).resolve().parents[1] / "src/tabicl"
        # Load the actual parser and its dataclass dependency, bypassing only
        # optional package initializers in this minimal test environment.
        packages = {}
        for name, path in (("tabicl", root), ("tabicl.prior", root / "prior"),
                           ("tabicl.prior.graph_lib", root / "prior/graph_lib")):
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            packages[name] = module
        with patch.dict(sys.modules, packages):
            module_name = "tabicl.prior.graph_lib._config"
            spec = importlib.util.spec_from_file_location(module_name, root / "prior/graph_lib/_config.py")
            prior_config = importlib.util.module_from_spec(spec)
            with patch.dict(sys.modules, {module_name: prior_config}):
                spec.loader.exec_module(prior_config)
                spec = importlib.util.spec_from_file_location("_attention_test_parser", root / "train/_train_config.py")
                config = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(config)
                parser = config.build_parser()
                self.assertEqual(parser.parse_args([]).icl_attention_variant, "real")
                for variant in _private_module("attention").ATTENTION_VARIANTS:
                    self.assertEqual(parser.parse_args(["--icl_attention_variant", variant]).icl_attention_variant, variant)

    def _require_fused_cuda(self):
        if torch.cuda.get_device_capability()[0] < 8 or importlib.util.find_spec("triton") is None:
            self.skipTest("Fused dual attention requires SM80+ and Triton")

    def _cuda_dual_layer(self):
        self._require_fused_cuda()
        return self.layers.MultiheadAttention(
            512, 8, ssmax=True, attention_variant="dual"
        ).cuda().bfloat16()

    def _assert_bf16_relative_close(self, actual, expected, tolerance=.05):
        self.assertTrue(torch.isfinite(actual).all())
        difference = actual.float() - expected.float()
        relative = difference.norm() / expected.float().norm().clamp_min(1e-12)
        self.assertTrue(
            relative.item() < tolerance or difference.abs().max().item() < 2e-5,
            f"relative L2 error {relative.item()}, max error {difference.abs().max().item()}",
        )

    @unittest.skipUnless(torch.cuda.is_available(), "Fused layer test requires a GPU")
    def test_cuda_dual_layer_output_and_all_gradients_match_reference(self):
        layer = self._cuda_dual_layer()
        with torch.no_grad():
            layer.ssmax_layer.query_mlp[-1].weight.normal_(std=.01)
        query = torch.randn(1, 65, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        context = torch.randn(1, 97, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        named = [("query", query), ("context", context), *layer.named_parameters()]
        cotangent = torch.randn_like(query) * .2
        actual = layer(query, context, context)
        expected = self._reference(layer, query, context)
        requested = tuple(tensor for _, tensor in named)
        gradients = torch.autograd.grad(actual, requested, cotangent)
        reference_gradients = torch.autograd.grad(expected, requested, cotangent)
        self._assert_bf16_relative_close(actual, expected)
        for (name, _), value, reference in zip(named, gradients, reference_gradients):
            with self.subTest(parameter=name):
                self._assert_bf16_relative_close(value, reference)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA AMP test requires a GPU")
    def test_cuda_amp_fp32_master_weights_with_ssmax_variants(self):
        self._require_fused_cuda()
        for ssmax in ("ssmax", True):
            with self.subTest(ssmax=ssmax):
                layer = self.layers.MultiheadAttention(
                    512, 8, ssmax=ssmax, attention_variant="dual"
                ).cuda()
                query = torch.randn(1, 33, 512, device="cuda", requires_grad=True)
                context = torch.randn(1, 65, 512, device="cuda", requires_grad=True)
                requested = (query, context, *layer.parameters())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    actual = layer(query, context, context)
                    expected = self._reference(layer, query, context)
                self.assertEqual(actual.dtype, torch.bfloat16)
                cotangent = torch.randn_like(actual) * .2
                gradients = torch.autograd.grad(actual, requested, cotangent)
                reference_gradients = torch.autograd.grad(expected, requested, cotangent)
                for value, reference in zip((actual, *gradients), (expected, *reference_gradients)):
                    self._assert_bf16_relative_close(value, reference)
                self.assertTrue(all(parameter.dtype == torch.float32 for parameter in layer.parameters()))
                self.assertTrue(all(gradient.dtype == torch.float32 for gradient in gradients))
                # Leaving AMP must preserve actual FP32 execution semantics.
                full_precision = layer(query[:, :1], context[:, :3], context[:, :3])
                self.assertEqual(full_precision.dtype, torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "Cached split-KV layer test requires a GPU")
    def test_cuda_cached_long_context_and_query_chunks_match_reference(self):
        layer = self._cuda_dual_layer().eval()
        query = torch.randn(1, 33, 512, device="cuda", dtype=torch.bfloat16)
        context = torch.randn(1, 8193, 512, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            expected = self._reference(layer, query, context)
            uncached, key, value = layer(query, context, context, need_kv=True)
            cache = self.cache.KVCacheEntry(key=key, value=value)
            cached = layer(query, cached_kv=cache)
            chunks = torch.cat([
                layer(chunk, cached_kv=cache) for chunk in query.split(17, dim=1)
            ], dim=1)
            self.assertEqual(key.shape, (1, 8, 8193, 64))
            for name, result in (("uncached", uncached), ("cached", cached), ("chunks", chunks)):
                with self.subTest(mode=name):
                    self._assert_bf16_relative_close(result, expected, tolerance=.025)
            self._assert_bf16_relative_close(chunks, cached, tolerance=.01)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph test requires a GPU")
    def test_cuda_dual_qassmax_forward_can_be_captured(self):
        layer = self._cuda_dual_layer().eval()
        query = torch.randn(1, 5, 512, device="cuda", dtype=torch.bfloat16)
        context = torch.randn(1, 7, 512, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            warmup_stream = torch.cuda.Stream()
            warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup_stream):
                for _ in range(3):
                    expected = layer(query, context, context)
            torch.cuda.current_stream().wait_stream(warmup_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = layer(query, context, context)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
