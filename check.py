"""Run Nocklayer's integer training on the CPU and compare weight fingerprints
with the ones its author published. Nocklayer's own files are not modified.

usage: python check.py NOCKLAYER_DIR PUBLISHED_JSON [--expect-different] [train_small_lm options]

--expect-different is for the control run: it passes only if every trained
fingerprint differs, which shows that the check can fail.
"""
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

repo, published = Path(sys.argv[1]), Path(sys.argv[2])
options = sys.argv[3:]
expect_different = "--expect-different" in options
options = [o for o in options if o != "--expect-different"]
sys.argv = ["train_small_lm.py"] + options


class Fake(types.ModuleType):
    """Stands in for the vulkan package, which needs a GPU driver to import."""

    __path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return MagicMock(name=name)


for name in ("vulkan", "vulkan._vulkan", "vulkan._vulkancache"):
    sys.modules[name] = Fake(name)
for name in ("_vulkan", "_vulkancache"):
    setattr(sys.modules["vulkan"], name, sys.modules["vulkan." + name])

sys.path.insert(0, str(repo))
import train_small_lm as t  # noqa: E402

t.enumerate_gpus = lambda *a, **k: []

pub = json.loads(published.read_text(encoding="utf-8"))
want = {i + 1: h for i, h in enumerate(pub["determinism"]["step_weight_sha256"])}
want.update({c["step"]: c["weights_sha256"] for c in pub["curve"]})
start = want.pop(0)
same, different, count = [], [], 0
original_step = t.Q32AdamW.step


def step(self, *args, **kwargs):
    global count
    result = original_step(self, *args, **kwargs)
    count += 1
    if count in want:
        got = self.weights_sha256()
        match = got == want[count]
        (same if match else different).append(count)
        print(f"CHECK step {count}: {'MATCH' if match else 'DIFFERENT'} got={got} published={want[count]}", flush=True)
    return result


t.Q32AdamW.step = step
report_path = Path("report.json")
if "--report-path" in options:
    report_path = Path(options[options.index("--report-path") + 1])
else:
    sys.argv += ["--report-path", str(report_path)]
t.main()

report = json.loads(report_path.read_text(encoding="utf-8"))
start_ok = report["curve"][0]["weights_sha256"] == start
sample_ok = report["sample_generation"] == pub["sample_generation"]
print(f"starting weights match: {start_ok}")
print(f"generated sample matches: {sample_ok}")
print(f"steps matching: {same}")
print(f"steps different: {different}")

if expect_different:
    ok = start_ok and bool(different) and not same
else:
    ok = start_ok and sample_ok and sorted(same) == sorted(want) and not different
print("RESULT:", "PASS" if ok else "FAIL", "(control run)" if expect_different else "")
sys.exit(0 if ok else 1)
