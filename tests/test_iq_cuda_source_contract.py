#!/usr/bin/env python3
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = Path(os.environ.get("STARLIGHT_IQ_SOURCE_ROOT", ROOT))
GUARD = ROOT / "cmake/CheckCudaIqSources.cmake"
FILES = ("iq_linear.cu", "iq_gemv.cuh", "iq_mma.cuh", "iq_wide.cuh", "iq_tables.h", "iq_verify_nv.cu")


class CudaIqSourceContract(unittest.TestCase):
    def run_guard(self, root):
        return subprocess.run(
            ["cmake", "-DIQ_SOURCE_ROOT=" + str(root), "-P", str(GUARD)],
            text=True, capture_output=True, check=False,
        )

    def fixture(self, root):
        dst = root / "src/ops/linear/iq"
        dst.mkdir(parents=True)
        for name in FILES:
            shutil.copyfile(ROOT / "src/ops/linear/iq" / name, dst / name)
        return dst

    def test_real_source_set(self):
        result = self.run_guard(SOURCE_ROOT)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_empty_member_is_rejected(self):
        for name in FILES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                dst = self.fixture(Path(tmp))
                (dst / name).write_bytes(b"")
                result = self.run_guard(Path(tmp))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("CUDA IQ source set incomplete: empty", result.stderr)
                self.assertIn(name, result.stderr)

    def test_every_missing_member_is_rejected(self):
        for name in FILES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                dst = self.fixture(Path(tmp))
                (dst / name).unlink()
                result = self.run_guard(Path(tmp))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("CUDA IQ source set incomplete: missing", result.stderr)
                self.assertIn(name, result.stderr)

    def test_gate_is_wired_before_cuda_archive(self):
        source = (SOURCE_ROOT / "src/CMakeLists.txt").read_text()
        gate = source.index('starlight_check_cuda_iq_sources("${PROJECT_SOURCE_DIR}")')
        archive = source.index("add_library(starlight_iq_linear STATIC")
        self.assertLess(gate, archive)
        self.assertIn("cmake/CheckCudaIqSources.cmake", source)
        self.assertIn("PRIVATE starlight_nvfp4_tma starlight_iq_linear", source)

    def test_cuda_cannot_select_refusal_translation_unit(self):
        source = (SOURCE_ROOT / "src/CMakeLists.txt").read_text()
        self.assertNotIn("ops/linear/iq/iq_unsupported.cpp", source)

    def test_cuda_cell_builder_does_not_link_sources_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            compiler = Path(tmp) / "nvcc"
            compiler.write_text(
                "#!/usr/bin/env python3\n"
                "import json,sys\nfrom pathlib import Path\n"
                "args=sys.argv[1:]\n"
                "src=[a for a in args if a.endswith(('.cpp','.cu'))]\n"
                "if len(src)!=len(set(src)):sys.exit(9)\n"
                "Path(args[args.index('-o')+1]).write_text(json.dumps(args))\n"
            )
            compiler.chmod(0o755)
            output = Path(tmp) / "link-command.json"
            env = dict(os.environ, NVCC=str(compiler), STARLIGHT_IQ_CELL_BACKEND="cuda")
            result = subprocess.run(
                ["bash", str(SOURCE_ROOT / "tools/test/build_iq_cell.sh"), str(output)],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output.exists())

    def test_adapter_does_not_replace_native_kernels(self):
        source = (SOURCE_ROOT / "src/ops/linear/iq/iq_verify_nv.cu").read_text()
        self.assertIn('#include "ops/linear/iq/iq_linear.cu"', source)
        self.assertIn('#define launch_mma launch_verify_aware_mma', source)
        self.assertIn('#undef launch_mma', source)
        self.assertNotIn('__global__', source)
        self.assertIn('mma_shape(FMT, NS, ntiles, 1)', source)
        self.assertIn('!::starlight::ops::iq_verify_canonical_k() || tokpad <= 16', source)
        self.assertIn('ops/linear/iq/iq_verify_nv.cu', (SOURCE_ROOT / "src/CMakeLists.txt").read_text())

    def test_explicit_scope_is_bound_only_at_target_verification(self):
        source = (SOURCE_ROOT / "src/runtime/tp2/tp2_backend.cpp").read_text()
        self.assertEqual(source.count('const starlight::ops::IqVerifyCanonicalKScope '), 2)
        self.assertIn('IqVerifyCanonicalKScope d2_seed_iq_scope;\n                    st.text->target_verify_batch(', source)
        self.assertIn('IqVerifyCanonicalKScope d2_verify_iq_scope;', source)
        header = (SOURCE_ROOT / "src/ops/common/iq_verify_scope.h").read_text()
        self.assertNotIn('getenv', header)
        self.assertNotIn('SmallTBandScope', header.split('namespace starlight::ops {', 1)[1])

    def test_stream_alias_stays_backend_owned(self):
        header = (SOURCE_ROOT / "src/ops/linear/iq/iq_format.h").read_text()
        self.assertIn('#include "core/gpu_runtime.h"', header)
        self.assertNotIn("using GpuStream = cudaStream_t", header)
        self.assertIn("void iq_set_wide_slabs(int slabs);", header)


if __name__ == "__main__":
    unittest.main()
