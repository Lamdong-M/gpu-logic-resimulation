"""Run a checked simulation or collect balanced process timings."""
import csv
from itertools import permutations
import json
import os
from statistics import median
import subprocess
import sys
from time import perf_counter

from check_saif import compare
from datasets import ROOT, fixture, digest, NVDLA_FILES

BUILD = ROOT / "build"
OUTPUT_HASH = {"nvdla": NVDLA_FILES["result.saif"],
               "rocket": "e07ae303c269fb766d9e085192116079de32610970eccd3a71a4bfd65bba6eba"}
SWITCHES = ("VECTOR", "LIFETIME", "ADAPT", "HOST")
OFF = {"no_" + key.lower(): {"WAVE_" + key: "0"} for key in SWITCHES}
OFF["all_off"] = {"WAVE_" + key: "0" for key in SWITCHES}


def simulate(case, data, key, *, timed=False, verify=True):
    folder, start, stop, reference, count = data
    variant = key if key in ("b0", "b12") else "b13"
    out = BUILD / (case + ".saif")
    out.unlink(missing_ok=True)
    cmd = [BUILD / variant, folder / "intermediate.file", folder / "input.vcd",
           str(start), str(stop), out]
    env = dict(os.environ)
    if timed:
        env = {k: v for k, v in env.items() if not k.startswith("WAVE_")}
        env.update(OFF.get(key, {}))
    before = perf_counter()
    subprocess.run(cmd, env=env, check=True, cwd=BUILD, stdout=subprocess.DEVNULL)
    elapsed = perf_counter() - before
    if verify:
        result = compare(reference, out)
        if not result["ok"] or result["matched"] != count:
            raise ValueError(json.dumps(result, indent=2))
        print(f"PASS {case}  {count}/{count} signals  T0, T1, TX+TZ  "
              f"reference={reference.relative_to(ROOT)}  output={out.relative_to(ROOT)}", flush=True)
    if timed and digest(out) != OUTPUT_HASH[case]:
        raise ValueError(f"Unexpected SAIF for {case} {key}")
    return elapsed


def schedule(mode):
    if mode == "bench":
        keys = ("b0", "b12", "b13")
        return keys, list(permutations(keys))
    if mode == "pairs":
        keys = ("b12", "b13")
        return keys, [keys, keys[::-1]] * 5
    if mode != "ablation":
        raise ValueError(mode)
    keys = ("b13", *OFF)
    # Balance position and the immediately preceding configuration.
    return keys, [tuple(keys[(i + j) % 6] for j in (0, 1, 5, 2, 4, 3)) for i in range(6)]


def benchmark(mode):
    keys, orders = schedule(mode)
    datasets = {case: fixture(case) for case in ("nvdla", "rocket")}
    path = BUILD / (mode + ".csv")
    with path.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("design", "round", "position", "configuration", "seconds"))
        for case, data in datasets.items():
            samples = {key: [] for key in keys}
            for index, order in enumerate([keys, *orders]):
                print(f"{case}  " + (f"round {index}/{len(orders)}" if index else "warmup"), flush=True)
                for position, key in enumerate(order, 1):
                    t = simulate(case, data, key, timed=True, verify=(index == 0 and key == "b13"))
                    if index:
                        samples[key].append(t)
                        writer.writerow((case, index, position, key, f"{t:.7f}"))
                        stream.flush()
            baseline = median(samples["b13"])
            for key in keys:
                t = median(samples[key])
                print(f"{case} {key:12} median {t:.5f} s   "
                      f"speedup (time / B13) {t/baseline:.2f}x", flush=True)
    path.with_suffix(".tmp").replace(path)
    print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("bench", "pairs", "ablation"):
        benchmark(mode)
    else:
        simulate(mode, fixture(mode), "b13")
