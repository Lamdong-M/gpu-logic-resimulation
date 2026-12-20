#!/usr/bin/env python3
"""Rebuild ExampleRocketSystem default-rando IR from a pinned third-party mirror.

Requires pyparsing for cad20-tgls's library reader.
The generator only supports this fixed, flat netlist and its matching SDF.
The simulation window for the supplied VCS reference is [10000, 20000001) ps.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import re
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
UPSTREAM = WORK / "upstream/Preprocess"
OUT = WORK / "rocket"
REV = "fe7c36bf9187ce021bb014272b5fa55482c5e5c1"
URL = f"https://codeload.github.com/YiwiSun/gate-level-simulator/tar.gz/{REV}"
ARCHIVE_HASH = "cd0ee5cb566ab97c13190d907c6981e2f9bac4536657a8fd71eda8535bc18e8d"
RAW = {
    "GENERIC_STD_CELL.vlib": "fb64159904a79e9a16757618882a42802d17d5830e445a4304529e3cdd756953",
    "ExampleRocketSystem_GEN.gv": "d01514a10ad9a45525dc08fdf7c74c02c93c4f383933dedc79921a3c903ab815",
    "ExampleRocketSystem_GEN.sdf": "c75f2da7873ffdec845efa67025bc6fa517d1c908bedc723e99d5f88dac26535",
    "ExampleRocketSystem_rando_input.vcd": "aa5a2f22e19dbb9ff74d2cb745d630661a004d1bc4656cda317ac66ea34c1453",
    "ExampleRocketSystem_rando.saif": "5c59093dd96f62cb914448b287979047bc9deaeaff961a57c03a37a8d3908289",
}
INPUTS = {
    "cells.vlib": RAW["GENERIC_STD_CELL.vlib"],
    "design.gv": "60c672e485aba086400697c59b386b655206a40c9a8b936747207d2833eb6832",
    "design.sdf": "e43b99bfa30411e439e434fcc2d9d900f5220964c2daaa28ef279227b3934f17",
    "input.vcd": "5922e1925603115986a4f7414462cb0f7ea4ab08e66a6a0e18e9bee4fd7181df",
}
GOLD = "e318cd4fa4748d62bbcbd2e1315cf3d0dd67fbc3a2209e0b585c1377b9ef6fe8"
IR = "ba8c127ec53f73bd86f98da548c12245eb746e9cc4ddc749ab8957bd009512b2"
BATCH = 10000


def require(condition, label):
    if not condition:
        raise ValueError(label)


def check_hash(data, expected, name):
    actual = sha256(data).hexdigest()
    require(actual == expected, f"{name} SHA-256 mismatch: {actual}")


def get_archive(path):
    cache = OUT / "rocket.tgz"
    if path is not None or cache.is_file():
        data = (path or cache).read_bytes()
    else:
        with urlopen(URL, timeout=180) as response:
            data = response.read(29071106)
    check_hash(data, ARCHIVE_HASH, URL)
    if not cache.exists() or cache.read_bytes() != data:
        tmp = cache.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(cache)
    return data


def reference(raw):
    # This one member is stored as text with the tar header and space padding.
    # The mirror lacks the two SAIF escapes around each of 45,500 bit indices.
    # Restore only these escapes. No names, ticks or nets are dropped.
    size = int(raw[124:136].strip(), 8)
    body = raw[512:].rstrip(b" ")
    require(body.endswith(b")\n") and b"\\" not in body, "unexpected SAIF formatting")
    escaped, count = re.subn(rb"\[([0-9]+)\]", rb"\\[\1\\]", body)
    require(count == 45500 and len(escaped) == size, "unexpected SAIF bit indices")
    check_hash(escaped, GOLD, "golden.saif")
    return escaped


def unpack(archive, folder):
    prefix = f"gate-level-simulator-{REV}/examples/"
    names = {prefix + ("" if name.endswith(".vlib") else "default-rando/") + name: name
             for name in RAW}
    with tarfile.open(fileobj=BytesIO(archive), mode="r|gz") as outer:
        for item in outer:
            if item.name not in names:
                continue
            name = names.pop(item.name)
            require(item.isfile(), name)
            raw = outer.extractfile(item).read()
            check_hash(raw, RAW[name], name)
            if name.endswith(".saif"):
                (folder / "golden.saif").write_bytes(reference(raw))
                continue
            if name.endswith(".vlib"):
                target, data = "cells.vlib", raw
            else:
                # The .gv, .sdf and .vcd files each contain a one-member tar.
                with tarfile.open(fileobj=BytesIO(raw), mode="r:") as inner:
                    member, = inner.getmembers()
                    require(member.isfile() and member.name == name, name)
                    data = inner.extractfile(member).read()
                target = "input.vcd" if name.endswith(".vcd") else "design" + Path(name).suffix
            check_hash(data, INPUTS[target], target)
            (folder / target).write_bytes(data)
    require(not names, f"missing files: {names}")


def declarations(rows, vcd):
    dimensions, aliases = {}, {}
    for row in rows:
        kind, text = row.strip().split(maxsplit=1)
        if kind in ("input", "output", "wire"):
            dims = ()
            if text.startswith("["):
                bounds, text = text.split("]", 1)
                dims = tuple(map(int, bounds[1:].split(":")))
            for name in map(str.strip, text.split(",")):
                require(re.fullmatch(r"\w+", name) and dimensions.setdefault(name, dims) == dims, name)
        elif kind == "assign":
            left, right = map(str.strip, text.split("="))
            require(left not in aliases, left)
            aliases[left] = right
        else:
            require(kind.startswith("GEN_"), kind)

    def bit_names(name):
        if not dimensions[name]:
            return [name]
        msb, lsb = dimensions[name]
        step = 1 if msb < lsb else -1
        return [f"{name}[{i}]" for i in range(msb, lsb + step, step)]

    inputs = set()
    with vcd.open() as stream:
        for row in stream:
            if row.startswith("$enddefinitions"):
                break
            if row.startswith("$var "):
                _, kind, width, symbol, name, *tail = row.split()
                require(name not in inputs and kind == "wire" and int(width) == len(bit_names(name)), name)
                if dimensions[name]:
                    require(tail[0] == "[%d:%d]" % dimensions[name], name)
                inputs.add(name)
    ordered = sorted(dimensions, key=lambda name: name not in inputs)
    ids = {pin: i for i, pin in enumerate((b for n in ordered for b in bit_names(n)), start=4)}
    alias = {ids[a]: ids[b] for a, b in aliases.items()}
    require(not alias.keys() & set(alias.values()), "non-flat assignments")
    primary = {ids[b] for n in inputs for b in bit_names(n)}
    wires = [(len(bit_names(n)), n, *dimensions[n]) for n in ordered]
    return ids, alias, primary, wires, len(inputs)


def read_sdf(path):
    from SDF.Delaytable import dTableElem
    arcs, types = {}, {}
    count = 0
    with path.open() as stream:
        for line in map(str.strip, stream):
            if line.startswith("(TIMESCALE"):
                require(line == "(TIMESCALE 1ns)", line)
            elif line.startswith('(CELLTYPE "'):
                kind = line.split('"')[1]
            elif line.startswith("(INSTANCE "):
                instance = line[10:-1]
                require(instance not in types, instance)
                types[instance] = kind
            elif line.startswith("(INTERCONNECT"):
                require("(0.000:0.000:0.000)" in line, line)
            elif line.startswith("(iopath "):
                count += 1
                row = line[8:-1].replace("(", "").replace(")", "").split()
                edges = (0, 1)
                if row[0] in ("posedge", "negedge"):
                    edges = (0,) if row.pop(0) == "posedge" else (1,)
                pin, out, *values = row
                # The fixed file uses three decimals of ns. Read the typical delay.
                ps = []
                for token in values:
                    low, typical, high = token.split(":")
                    require(re.fullmatch(r"0\.\d{3}", typical), token)
                    ps.append(int(typical[2:]))
                require(len(ps) in (1, 2), line)
                entry = tuple(dTableElem(ps).getTable())
                pair = arcs.setdefault((instance, pin, out), [None, None])
                for edge in edges:
                    require(pair[edge] is None, line)
                    pair[edge] = entry
    require(count == 388408 and len(arcs) == 381323, "IOPATH count")
    return types, arcs, count


def connectivity(rows, lib, ids, alias, types, arcs):
    def wire(name):
        if name in ("1'b0", "1'b1"):
            return int(name[-1])
        pin = ids[name]
        return alias.get(pin, pin)

    comb = {}
    used = 0
    pins = re.compile(r"\.(\w+)\s*\(\s*([^()]*)\s*\)")
    for row in map(str.strip, rows):
        if not row.startswith("GEN_"):
            continue
        kind, inst, rest = row.split(maxsplit=2)
        cells = lib.getCell(kind)
        if all(c.isSeq() for c in cells):
            continue  # Flops, latch and RAM outputs are supplied in the VCD.
        require(types[inst] == kind and not pins.sub("", rest).strip(" \r\n(),"), inst)
        ports = {pin: wire(name.strip()) for pin, name in pins.findall(rest)}
        for cell in cells:
            outpin = cell.oPname()
            if outpin not in ports:
                continue  # Unconnected cell output, no signal name in this netlist.
            out = ports[outpin]
            require(out not in comb and not cell.isSeq(), inst)
            inputs, delays = [], []
            for pin in cell.iPname():
                inputs.append(ports[pin])
                rising, falling = arcs[inst, pin, outpin]
                delays.append(rising + falling)
                used += 1
            comb[out] = cell.funcSer(), inputs, delays
    require(used == 381315 and len(comb) == 131895, "combinational gate count")
    return comb, used


def schedule(comb, primary, undriven, tables):
    # Reserve IDs 0..3 for logic values 0, 1, X, Z. Fold constant-only
    # gates at t=0, as permitted for this benchmark by Problem C Q39.
    constants = {i: i for i in range(4)}
    constants.update({i: 3 for i in undriven})
    levels = {i: -1 for i in primary | constants.keys()}
    groups = defaultdict(list)

    @lru_cache(None)
    def reduce_table(func, mask):
        if max(mask) < 0:
            return func
        arity, *table = tables[func]
        require(len(mask) == arity, "arity mismatch")
        result = []
        for row in product(*[range(4) if m < 0 else (m,) for m in mask]):
            index = 0
            for x in row:
                index = index * 4 + x
            result.append(table[index])
        if len(result) == 1:
            return -1 - result[0]
        tables.append([mask.count(-1), *result])
        return len(tables) - 1

    def stage(out):
        if out in levels:
            return levels[out]
        func, inputs, delays = comb[out]
        level = 1 + max(stage(pin) for pin in inputs)
        func = reduce_table(func, tuple(constants.get(pin, -1) for pin in inputs))
        if func < 0:
            constants[out] = -1 - func
            level = -1
        else:
            delay = [v for pin, vals in zip(inputs, delays) if pin not in constants for v in vals]
            active = [pin for pin in inputs if pin not in constants]
            require(len(active) == tables[func][0], "reduced arity")
            groups[level].append((func, active, out, delay))
        levels[out] = level
        return level

    for out in comb:
        stage(out)
    batches = []
    for level in sorted(groups):
        group = sorted(groups[level], key=lambda g: g[2])
        batches.extend(group[i:i+BATCH] for i in range(0, len(group), BATCH))
    return constants, batches, len(groups)


def write_ir(target, tables, ids, alias, wires, count, primary, batches, constants):
    assignments = {a: constants.get(b, b) for a, b in alias.items()}
    assignments.update({i: v for i, v in constants.items() if i >= 4})
    require(not assignments.keys() & set(assignments.values()), "alias chain")
    # Upload external inputs at first read and pop after final device use.
    # Retain host histories until output to avoid early retirement of aliases.
    last, adds, pops = {}, defaultdict(list), defaultdict(list)
    for i, batch in enumerate(batches):
        for func, pins, out, delay in batch:
            for pin in pins:
                if pin in primary and pin not in last:
                    adds[i].append(pin)
                require(pin not in assignments, "unresolved gate input")
                last[pin] = i
            last.setdefault(out, i)
    for pin, pos in last.items():
        pops[pos + 1].append(pin)

    with target.open("w", encoding="ascii", newline="\n") as stream:
        def emit(*values):
            stream.write(" ".join(map(str, values)) + "\n")
        emit(len(ids), count, len(wires)-count, len(assignments), len(tables), len(batches), len(batches))
        for arity, *table in tables:
            require(len(table) == 4**arity and set(table) <= {0, 1, 2}, "invalid truth table")
            emit(arity, "".join(map(str, table)))
        for a, b in sorted(assignments.items()):
            emit(a, b)
        for signal in wires:
            emit(*signal)
        for i, batch in enumerate(batches):
            emit(len(pops[i]), *sorted(pops[i]))
            emit(0)
            emit(len(adds[i]), *sorted(adds[i]))
            for func, pins, out, delay in batch:
                emit(func, *pins, out, *delay)
            stream.write((str(len(tables)) + "\n") * (BATCH - len(batch)))


def generate(folder):
    from VLIB.libraryParser import libraryParser
    lib = libraryParser(str(folder / "cells.vlib")).parseFile()
    tables = list(lib.getEvalFunc())
    rows = (folder / "design.gv").read_text().split(";")[1:-1]
    ids, alias, primary, wires, count = declarations(rows, folder / "input.vcd")
    types, arcs, paths = read_sdf(folder / "design.sdf")
    comb, used = connectivity(rows, lib, ids, alias, types, arcs)
    # Mixed buses (Q35). A bit driven by a combinational cell must only be
    # evaluated by that cell. Do not enqueue its VCD copy as an input.
    mixed = primary & comb.keys()
    primary -= mixed
    undriven = set(ids.values()) - comb.keys() - primary - alias.keys()
    require(len(mixed) == 230 and len(undriven) == 211, "unexpected bit assignments")
    require(not undriven & {v for _, pins, _ in comb.values() for v in pins}, "undriven input")
    require(all("[" in n for n, v in ids.items() if v in undriven), "unassigned scalar")
    constants, batches, depth = schedule(comb, primary, undriven, tables)
    target = folder / "intermediate.file"
    write_ir(target, tables, ids, alias, wires, count, primary, batches, constants)
    check_hash(target.read_bytes(), IR, target.name)
    return dict(signals=len(ids), vcd_variables=count, vcd_bits=len(primary)+len(mixed),
                mixed_bus_bits=len(mixed), unconnected_bus_bits=len(undriven), aliases=len(alias),
                iopaths=paths, arcs=len(arcs), used_arcs=used, gate_outputs=len(comb),
                folded=len(comb)-sum(map(len, batches)), gates=sum(map(len, batches)),
                levels=depth, batches=len(batches), tables=len(tables))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="local copy of the pinned GitHub tar.gz")
    args = parser.parse_args()
    if not (UPSTREAM / "VLIB/libraryParser.py").is_file():
        parser.error("run bash run.sh rocket")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(UPSTREAM))
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        unpack(get_archive(args.archive), folder)
        metrics = generate(folder)
        files = {"intermediate.file": IR, "input.vcd": INPUTS["input.vcd"], "golden.saif": GOLD}
        meta = dict(source=URL, archive_sha256=ARCHIVE_HASH, mirror_sha256=RAW,
                    extracted_inputs_sha256=INPUTS, reference="Synopsys VCS, third-party mirror",
                    reference_escapes_restored=45500, on_ps=10000, off_ps=20000001,
                    duration_ps=19990001, files=files, **metrics)
        (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        for name in [*files, "meta.json"]:
            (folder / name).replace(OUT / name)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
