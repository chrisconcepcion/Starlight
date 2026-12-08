#!/usr/bin/env python3
import hashlib
import json
import os
import sys
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ggml_quants_ref as ref

DATA = os.path.normpath(os.path.join(HERE, "..", "..", "..", "tests", "data", "flash_next"))


def load_manifest():
    with open(os.path.join(DATA, "MANIFEST.json")) as f:
        return json.load(f)["samples"]


def read(label, ext):
    with open(os.path.join(DATA, label + ext), "rb") as f:
        return f.read()


def decode_sample(s):
    raw = read(s["label"], ".blocks")
    return ref.dequantize(s["type"], raw, s["rows"] * s["row_elements"])


def golden(s):
    return np.frombuffer(read(s["label"], ".f32"), dtype="<f4")


def flagged(types, patch_target, replacement):
    with mock.patch.object(ref, patch_target, replacement):
        for s in load_manifest():
            if s["type"] in types:
                if not np.array_equal(decode_sample(s).view(np.uint32), golden(s).view(np.uint32)):
                    return True
    return False


class Goldens(unittest.TestCase):
    def test_hashes(self):
        for s in load_manifest():
            self.assertEqual(hashlib.sha256(read(s["label"], ".blocks")).hexdigest(), s["blocks_sha256"], s["label"])
            self.assertEqual(hashlib.sha256(read(s["label"], ".f32")).hexdigest(), s["f32_sha256"], s["label"])

    def test_decode_is_bit_exact(self):
        for s in load_manifest():
            got = decode_sample(s)
            self.assertTrue(np.array_equal(got.view(np.uint32), golden(s).view(np.uint32)), s["label"])

    def test_gguf_py_agrees_where_it_implements_the_type(self):
        try:
            from gguf import GGMLQuantizationType, quants as gq
        except ImportError:
            self.skipTest("gguf-py not importable (pip install --target <dir> gguf; PYTHONPATH=<dir>)")
        checked = 0
        for s in load_manifest():
            if s["type"] in ("F32", "F16", "BF16", "Q2_0"):
                continue
            raw = np.frombuffer(read(s["label"], ".blocks"), dtype=np.uint8).reshape(s["rows"], -1)
            theirs = np.asarray(gq.dequantize(raw, getattr(GGMLQuantizationType, s["type"])), dtype=np.float32).reshape(-1)
            self.assertTrue(np.array_equal(theirs.view(np.uint32), golden(s).view(np.uint32)), s["label"])
            checked += 1
        self.assertGreaterEqual(checked, 9)

    def test_every_type_the_artifact_stores_has_a_sample(self):
        have = {s["type"] for s in load_manifest()}
        for t in ("IQ4_NL", "IQ3_XXS", "IQ2_S", "IQ3_S", "Q2_0", "IQ4_XS", "Q6_K", "Q8_0", "Q5_K", "Q4_K", "BF16", "F16", "F32"):
            self.assertIn(t, have)


class SabotageIsCaught(unittest.TestCase):

    def test_sign_mask_order(self):
        self.assertTrue(flagged({"IQ3_XXS", "IQ3_S", "IQ2_S"}, "_KMASK", ref._KMASK[::-1].copy()))

    def test_ksigns_table_order(self):
        self.assertTrue(flagged({"IQ3_XXS"}, "_KSIGNS", np.roll(ref._KSIGNS, 1)))

    def test_iq4_value_table_order(self):
        self.assertTrue(flagged({"IQ4_NL", "IQ4_XS"}, "_KVALUES", np.roll(ref._KVALUES, 1)))

    def test_iq3xxs_grid_order(self):
        self.assertTrue(flagged({"IQ3_XXS"}, "_IQ3XXS", np.roll(ref._IQ3XXS, 1)))

    def test_iq3s_grid_order(self):
        self.assertTrue(flagged({"IQ3_S"}, "_IQ3S", np.roll(ref._IQ3S, 1)))

    def test_iq2s_grid_order(self):
        self.assertTrue(flagged({"IQ2_S"}, "_IQ2S", np.roll(ref._IQ2S, 1)))

    def test_q2_0_code_map(self):
        s = next(x for x in load_manifest() if x["type"] == "Q2_0")
        raw = np.frombuffer(read(s["label"], ".blocks"), dtype=np.uint8).reshape(-1, 18)
        d = ref._half(raw[:, 0:2])
        shifts = np.arange(4, dtype=np.uint8) * 2
        codes = ((raw[:, 2:18][:, :, None] >> shifts) & 3).reshape(raw.shape[0], 64).astype(np.float32)
        for name, table in (("unsigned", (0, 1, 2, 3)), ("minus2", (-2, -1, 0, 1)), ("clamp", (-1, 0, 1, 0))):
            wrong = (d[:, None] * np.array(table, dtype=np.float32)[codes.astype(np.int64)]).reshape(-1)
            self.assertFalse(np.array_equal(wrong.view(np.uint32), golden(s).view(np.uint32)), name)

    def test_q2_0_code_order_within_byte(self):
        s = next(x for x in load_manifest() if x["type"] == "Q2_0")
        raw = np.frombuffer(read(s["label"], ".blocks"), dtype=np.uint8).reshape(-1, 18)
        d = ref._half(raw[:, 0:2])
        shifts = (3 - np.arange(4, dtype=np.uint8)) * 2
        codes = ((raw[:, 2:18][:, :, None] >> shifts) & 3).reshape(raw.shape[0], 64).astype(np.float32)
        wrong = (d[:, None] * (codes - 1.0)).reshape(-1)
        self.assertFalse(np.array_equal(wrong.view(np.uint32), golden(s).view(np.uint32)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
