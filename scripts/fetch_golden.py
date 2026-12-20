#!/usr/bin/env python3
"""Fetch and authenticate the complete first SAIF in ICCAD's partial tarball."""
import argparse
from hashlib import sha256
import gzip
import io
from pathlib import Path
import re
import tarfile
from urllib.parse import urlencode
from urllib.request import urlopen

WORK = Path(__file__).resolve().parents[1] / ".work" / "golden"
DRIVE_ID = "1w-fP-AYGZ_ONChWjpugt_urpX4o7yBen"
CASE = "NV_NVDLA_partition_o_dc_24x33x55_5x5x55x25_int8"
ARCHIVE = WORK / "ICCAD2020_Benchmarks_August2020.gz"
REFERENCE = WORK / "toy.saif"
ARCHIVE_HASH = "dee92bbe4fb5eedd9d7e8ce821038d538b7eb124a655f45683b023e9571c2bae"
INNER_HASH = "8e62f0069a49a7a767f9b7440e9db737954b8c29dae46be4a324bc3d42519781"
GOLD_HASH = "69e85d4a2c8d820821a646fdcae9532ee0b7257680aad47c444aee95c817ca3b"


def checked(data, expected, name):
    digest = sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"{name}: expected {expected}, got {digest}")
    return data


def download():
    # Use only the published public file and Google's large-file confirmation page.
    params = {"export": "download", "id": DRIVE_ID}
    url = "https://drive.google.com/uc?" + urlencode(params)
    with urlopen(url, timeout=60) as r:
        data = r.read(16669677)
    if not data.startswith(b"\x1f\x8b"):
        page = data.decode(errors="replace")
        uid = re.search(r'name="uuid" value="([a-zA-Z0-9-]+)"', page)
        if 'id="download-form"' not in page or not uid:
            raise RuntimeError("Expected Google Drive confirmation page or a gzip archive")
        params.update(confirm="t", uuid=uid.group(1))
        with urlopen("https://drive.usercontent.google.com/download?" + urlencode(params),
                     timeout=60) as r:
            data = r.read(16669677)
    checked(data, ARCHIVE_HASH, ARCHIVE.name)
    ARCHIVE.write_bytes(data)
    return data


def extract(data):
    # The outer file ends DURING the next VCD. Stop at the exact SAIF member.
    path = f"ICCAD2020_Benchmarks_August2020_compressed/{CASE}/{CASE}.saif.gz"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|gz") as archive:
        entry = next(m for m in archive if m.isfile() and m.name == path)
        inner = checked(archive.extractfile(entry).read(), INNER_HASH, path)
    # Fully decompress the inner gzip, which checks its CRC and length.
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(inner)), mode="r:") as archive:
        member = archive.getmember(CASE + ".saif")
        return checked(archive.extractfile(member).read(), GOLD_HASH, member.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE,
                        help="local copy of the official August archive")
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    if args.archive.is_file() or args.archive != ARCHIVE:
        data = checked(args.archive.read_bytes(), ARCHIVE_HASH, args.archive.name)
    elif REFERENCE.is_file():
        checked(REFERENCE.read_bytes(), GOLD_HASH, REFERENCE.name)
        print(f"{GOLD_HASH}  {REFERENCE}")
        return
    else:
        data = download()
    golden = extract(data)
    if not REFERENCE.exists() or REFERENCE.read_bytes() != golden:
        temp = REFERENCE.with_suffix(".tmp")
        temp.write_bytes(golden)
        temp.replace(REFERENCE)
    print(f"{GOLD_HASH}  {REFERENCE}")


if __name__ == "__main__":
    main()
