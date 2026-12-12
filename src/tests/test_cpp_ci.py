"""Test C++ package selection against real Git trees without compiling any programs."""

from contextlib import chdir
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from tools.plan_cpp_ci import TARGETS, WORKERS, build_matrix


class CppCI(unittest.TestCase):
    def setUp(self):
        # Use the shipping matrix but a tiny include graph. git write-tree also covers
        # deleted inputs and renames without creating commits or touching the user's index.
        targets = Path(TARGETS).read_text()
        self.targets = json.loads(targets)
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(directory))
        subprocess.run(["git", "init", "-q"], check=True)
        self.write(TARGETS, targets)
        for path in (
            "src/cpp/CMakeLists.txt",
            "src/cpp/llama.patch",
            "src/cpp/ci/build.py",
            "src/cpp/ci/windows/action.yml",
            *WORKERS,
        ):
            self.write(path)
        for row in self.targets.values():
            if "sdk" in row:
                self.write("src/cpp/ci/" + row["sdk"])
        self.write(WORKERS[0], '#include "audio.h"')
        self.write("src/cpp/src/audio.h", '#include "nested.h"')
        self.write("src/cpp/src/nested.h")
        self.base = self.tree()

    def write(self, name, content="initial"):
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def tree(self):
        subprocess.run(["git", "add", "-A"], check=True)
        return subprocess.check_output(["git", "write-tree"], text=True).strip()

    def selected(self):
        return {row["package"] for row in build_matrix(self.tree(), self.base)["include"]}

    def test_non_build_inputs(self):
        for path in (
            "README.md",
            "src/cpp/convert/model.py",
            "src/cpp/src/profile.h",
            "src/cpp/src/acestep.cpp.LICENSE",
            "src/cpp/tools/acemusic-decode.cpp",
            "acemusic/backend/cpp/worker.py",
            "src/tests/test_cpp_programs.py",
            "src/tools/package_cpp_backend.py",
            ".github/workflows/cpp.yml",
        ):
            self.write(path)
        self.assertEqual(self.selected(), set())

    def test_transitive_header_and_rename(self):
        self.write("src/cpp/src/nested.h", "changed")
        self.assertEqual(self.selected(), set(self.targets))
        Path("src/cpp/src/nested.h").rename("src/cpp/src/new.h")
        self.write("src/cpp/src/audio.h", '#include "new.h"')
        self.assertEqual(self.selected(), set(self.targets))

    def test_independent_device_changes(self):
        self.write("src/cpp/ci/linux-x64-vulkan.sh", "changed SDK")
        self.assertEqual(self.selected(), {"linux-x64-vulkan"})
        self.write("src/cpp/ci/windows-x64-vulkan.ps1", "changed Windows SDK")
        self.assertEqual(self.selected(), {"linux-x64-vulkan", "windows-x64-vulkan"})
        self.targets["macos-arm64-metal"]["flags"].append("-DNEW_OPTION=ON")
        self.write(TARGETS, json.dumps(self.targets))
        self.assertEqual(
            self.selected(),
            {"linux-x64-vulkan", "windows-x64-vulkan", "macos-arm64-metal"},
        )
        self.write("src/cpp/ci/windows/action.yml", "changed compiler setup")
        self.assertEqual(
            self.selected(),
            {
                "linux-x64-vulkan",
                "macos-arm64-metal",
                "windows-x64-cpu",
                "windows-x64-vulkan",
            },
        )

    def test_markov_gpu_changes_select_all_targets(self):
        self.write("src/cpp/tools/markov_gpu.cu", "added")
        self.assertEqual(self.selected(), set(self.targets))
        base_with_cu = self.tree()
        self.write("src/cpp/tools/markov_gpu.cu", '#include "markov.h"')
        self.write("src/cpp/src/markov.h")
        self.assertEqual(
            {row["package"] for row in build_matrix(self.tree(), base_with_cu)["include"]},
            set(self.targets),
        )
        base_with_header = self.tree()
        self.write("src/cpp/src/markov.h", "changed")
        self.assertEqual(
            {row["package"] for row in build_matrix(self.tree(), base_with_header)["include"]},
            set(self.targets),
        )

    def test_release_uses_the_same_cache_keys_as_the_matching_source_tree(self):
        rows = build_matrix(self.base)["include"]
        self.assertEqual({row["package"] for row in rows}, set(self.targets))
        self.write("src/tools/package_cpp_backend.py", "updated archive format")
        self.assertEqual(build_matrix(self.tree())["include"], rows)
