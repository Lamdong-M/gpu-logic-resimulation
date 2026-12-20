"""Prepare the three supported fixtures with pinned inputs and references."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import fetch_golden
import rocket

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
UPSTREAM = "ce6e389168646c295c5fd9616a8fddc889e178f8"
URL = f"https://codeload.github.com/ceKyleLee/cad20-tgls/tar.gz/{UPSTREAM}"
ARCHIVE_HASH = "2f112a80f221d90c715145a63de627fbb0f5a1c1a77f255d19a670acfd9353a8"
NVDLA = WORK / "nvdla"
NVDLA_FILES = {
    "intermediate.file": "17cceb26f2bd2a0728b99e35b3e01a664f84674b18765f494008fec56121e803",
    "input.vcd": "0f5642f1c58fe2ab23c967090f4819bedfa3b3731b3710eaed27889a2b1f69b1",
    "result.saif": "1b929b2b7f72b3cf402687bcabab6b68aa22e83a06783168d84a88beca05a2bf",
}
ROCKET_FILES = {"intermediate.file": rocket.IR, "input.vcd": rocket.INPUTS["input.vcd"],
                "golden.saif": rocket.GOLD}


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(folder, files):
    for name, expected in files.items():
        if digest(folder / name) != expected:
            raise ValueError(f"SHA-256 mismatch for {folder / name}")


def prepare_upstream():
    archive = WORK / "dist/upstream.tgz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print("Downloading cad20-tgls inputs and cell reader ...", flush=True)
        part = archive.with_suffix(".part")
        subprocess.run(["curl", "-fL", "--retry", "2", URL, "-o", part], check=True)
        verify(part.parent, {part.name: ARCHIVE_HASH})
        part.replace(archive)
    verify(archive.parent, {archive.name: ARCHIVE_HASH})
    # Only read the three NVDLA members and the Python cell library reader.
    targets = {"Simulation/toy/intermediate.file": NVDLA / "intermediate.file",
               "Simulation/toy/result.saif": NVDLA / "result.saif",
               f"Simulation/toy/{fetch_golden.CASE}_input.vcd": NVDLA / "input.vcd"}
    for module in ("VLIB/Cell", "VLIB/Evaluation", "VLIB/__init__", "VLIB/libraryParser",
                   "util/Syntax", "util/__init__", "util/util", "SDF/Delaytable", "SDF/__init__"):
        targets[f"Preprocess/{module}.py"] = rocket.UPSTREAM / f"{module}.py"
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            name = member.name.partition("/")[2]
            if name in targets and member.isfile():
                dst = targets.pop(name)
                dst.parent.mkdir(exist_ok=True, parents=True)
                with bundle.extractfile(member) as src, dst.open("wb") as out:
                    shutil.copyfileobj(src, out)
    if targets:
        raise ValueError(f"Missing archive members: {list(targets)}")


def fixture(case):
    if case == "demo":
        folder = ROOT / "example"
        return folder, 0, 10240, folder / "golden.saif", 48
    if case == "nvdla":
        if not all((NVDLA / name).is_file() for name in NVDLA_FILES):
            prepare_upstream()
        verify(NVDLA, NVDLA_FILES)
        ref = fetch_golden.REFERENCE
        if ref.exists():
            verify(ref.parent, {ref.name: fetch_golden.GOLD_HASH})
        else:
            ref = NVDLA / "result.saif"
        return NVDLA, 0, 2972036001, ref, 140371
    if case != "rocket":
        raise ValueError(case)
    if not all((rocket.OUT / name).is_file() for name in ROCKET_FILES):
        try:
            import pyparsing  # noqa: F401
        except ImportError:
            raise SystemExit("Rocket needs pyparsing. See README.md for installation.")
        prepare_upstream()
        print("Preparing Rocket IR and VCS reference ...", flush=True)
        subprocess.run([sys.executable, rocket.__file__], check=True, stdout=subprocess.DEVNULL)
    verify(rocket.OUT, ROCKET_FILES)
    return rocket.OUT, 10000, 20000001, rocket.OUT / "golden.saif", 160498
