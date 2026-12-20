"""Install a pinned, local CUDA and GCC toolchain for Ubuntu 26.04 x86-64."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

scripts = Path(__file__).resolve().parent
work = scripts.parent / '.work'
dist = work/'dist'


def verify(path, expected):
    with path.open('rb') as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    if digest != expected:
        raise ValueError(f'{path}: sha256 mismatch: {digest}')


def fetch(name, entry):
    path = dist/name
    if not path.is_file():
        tmp = path.with_suffix(path.suffix+'.part')
        subprocess.run(['curl', '-fsSL', '--retry', '2', '--max-time', '600',
                        entry['url'], '-o', tmp], check=True)
        verify(tmp, entry['sha256'])
        tmp.replace(path)
    verify(path, entry['sha256'])
    print('verified', name, flush=True)
    if name.endswith('.deb'):
        subprocess.run(['dpkg-deb', '-x', path, work/'host'], check=True)
    else:
        dest = work/'cuda'
        dest.mkdir(exist_ok=True)
        subprocess.run(['tar', '-xf', path, '--strip-components=1', '-C', dest], check=True)


def main():
    dist.mkdir(parents=True, exist_ok=True)
    for name, entry in json.loads((scripts/'toolchain.json').read_text()).items():
        fetch(name, entry)
    # glibc 2.41+ declares six functions with noexcept, unlike CUDA 12.6.
    # Restrict the compatibility change to this unpacked toolkit.
    header = work/'cuda/include/crt/math_functions.h'
    fixed, n = re.subn(r'^(extern .* (?:cospi|sinpi|rsqrt)f?\((?:double|float) x\));$',
                       r'\1 noexcept;', header.read_text(), flags=re.M)
    if n != 6:
        raise RuntimeError(f'Expected 6 math header declarations, got {n}')
    header.write_text(fixed)
    subprocess.run([work/'cuda/bin/nvcc', '--version'], check=True)
    subprocess.run([work/'host/usr/bin/x86_64-linux-gnu-g++-13', '--version'], check=True)


if __name__ == '__main__':
    main()
