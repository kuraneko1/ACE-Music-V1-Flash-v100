"""Compare the inputs of each shipped C++ package across two Git trees."""

import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import subprocess


TARGETS = "src/cpp/ci/targets.json"
WORKERS = ("src/cpp/tools/acemusic-audio.cpp", "src/cpp/tools/acemusic-lm.cpp")
INCLUDE = re.compile(rb'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


def git(*args):
    return subprocess.check_output(["git", *args])


def native_packages(revision):
    """Use Git blobs so a rename, deletion or change in a nested header affects the key."""
    tree = {}
    for entry in git("ls-tree", "-rz", revision, "--", "src/cpp", ".gitattributes").split(b"\0"):
        if entry:
            info, path = entry.split(b"\t", 1)
            tree[os.fsdecode(path)] = info.decode()

    if TARGETS not in tree:  # The base may predate native packaging.
        return {}
    # A base from before the workers were renamed has no package to compare with, so
    # every package counts as changed.
    if any(worker not in tree for worker in WORKERS):
        return {}

    def contents(path):
        return git("cat-file", "blob", tree[path].split()[-1])

    # Follow the project's quoted includes using the same local include directories as CMake.
    # The upstream headers are covered by the pinned archive and patch.
    common = {"src/cpp/CMakeLists.txt", "src/cpp/llama.patch", "src/cpp/ci/build.py"}
    if ".gitattributes" in tree:
        common.add(".gitattributes")
    pending = list(WORKERS)
    if "src/cpp/tools/markov_gpu.cu" in tree:
        pending.append("src/cpp/tools/markov_gpu.cu")
    while pending:
        path = pending.pop()
        if path in common:
            continue
        common.add(path)
        for header in INCLUDE.findall(contents(path)):
            for directory in (posixpath.dirname(path), "src/cpp/src"):
                candidate = posixpath.normpath(posixpath.join(directory, os.fsdecode(header)))
                if candidate in tree:
                    pending.append(candidate)
                    break

    packages = {}
    for name, config in json.loads(contents(TARGETS)).items():
        inputs = common.copy()
        if config["os"].startswith("windows-"):
            inputs.add("src/cpp/ci/windows/action.yml")
        sdk = config.get("sdk", "")
        if sdk:
            inputs.add(f"src/cpp/ci/{sdk}")
        files = {path: tree[path] for path in inputs}
        payload = json.dumps([name, config, files], sort_keys=True).encode()
        key = hashlib.sha256(payload).hexdigest()
        packages[name] = dict(package=name, os=config["os"], sdk=sdk, key=key)
    return packages


def build_matrix(head, base=None):
    current = native_packages(head)
    previous = native_packages(base) if base else {}
    return {"include": [row for name, row in current.items() if previous.get(name) != row]}


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    kind = os.environ["GITHUB_EVENT_NAME"]
    # Compare the PR merge result (the tree Actions builds) with its first parent.
    # A release or manual run needs every package, even if it can restore all binaries.
    base = None
    if kind == "pull_request":
        base = "HEAD^1"
    elif kind == "push" and not os.environ.get("GITHUB_REF", "").startswith("refs/tags/"):
        before = event["before"]
        if before != "0" * 40 and subprocess.run(["git", "cat-file", "-e", before]).returncode == 0:
            base = before
    matrix = build_matrix("HEAD", base)
    targets = [row["package"] for row in matrix["include"]]
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        if not targets:
            print("No C++ build inputs changed.", file=summary)
        elif kind == "pull_request":
            print("Targets to build after merge: " + ", ".join(targets), file=summary)
        else:
            print("Targets to restore or build: " + ", ".join(targets), file=summary)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        print("matrix=" + json.dumps(matrix), file=out)
        print("has_work=" + str(bool(matrix["include"])).lower(), file=out)


if __name__ == "__main__":
    main()
