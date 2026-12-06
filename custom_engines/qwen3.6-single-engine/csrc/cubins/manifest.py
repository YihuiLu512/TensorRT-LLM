#!/usr/bin/env python3
"""Kernel manifest of the cubins built by csrc/cubins/build.sh.

Reads every kernel (entry function) of each <out>/<name>.cubin with `cuobjdump -elf`, demangles it with `c++filt`
and writes <out>/manifest.tsv, one line per kernel:

    <cubin name> TAB <key> TAB <mangled name> TAB <param sizes, comma separated, by ordinal> TAB <demangled>

<key> is the stable name: the demangled name without "(anonymous namespace)::" qualifiers and without the parameter
list, e.g. "rmsnorm_kernel<Cfg<128, 2, 1>>". The mangled names of kernels in anonymous namespaces carry a hash of the
source path (_GLOBAL__N__<hash>_<n>_<file>_cu_<hash>), so only the key is stable across checkouts. Lines are in cubin
order, then symbol-table order. The consumer checks the kernel set against its own list (crates/q36k/kernels.tsv).
"""
import argparse
import os
import re
import subprocess


def kernels_of(cubin):
    """[(mangled, [param sizes by ordinal])] of the entry functions of one cubin."""
    elf = subprocess.run(["cuobjdump", "-elf", cubin], check=True, capture_output=True, text=True).stdout
    out = []
    cur = None
    params = {}

    def flush():
        if cur is not None:
            sizes = [params.get(i) for i in range(len(params))]
            if None in sizes:
                raise SystemExit(f"{cubin}: {cur}: parameter ordinals are not 0..n-1")
            out.append((cur, sizes))

    for line in elf.splitlines():
        if line.startswith("."):
            flush()
            cur = None
            m = re.match(r"^\.nv\.info\.(\S+)$", line)
            if m:
                cur, params = m.group(1), {}
            continue
        if cur is not None:
            m = re.search(r"Ordinal : 0x([0-9a-f]+)\s+Offset\s+: 0x([0-9a-f]+)\s+Size\s+: 0x([0-9a-f]+)", line)
            if m:
                params[int(m.group(1), 16)] = int(m.group(3), 16)
    flush()
    return out


def demangle(names):
    r = subprocess.run(["c++filt"], input="\n".join(names) + "\n", check=True, capture_output=True, text=True)
    return r.stdout.splitlines()


def key_of(demangled):
    s = demangled.replace("(anonymous namespace)::", "")
    # Drop the parameter list (the last top-level "(...)") and, for templates, the return type c++filt prints first;
    # close nested template argument lists as C++11 does (">>", not "> >").
    depth = 0
    for i in range(len(s) - 1, -1, -1):
        c = s[i]
        if c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth == 0:
                s = s[:i]
                break
    else:
        raise SystemExit(f"cannot strip the parameter list of {demangled}")
    if s.startswith("void "):
        s = s[len("void "):]
    while "> >" in s:
        s = s.replace("> >", ">>")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="manifest.tsv to write")
    ap.add_argument("cubins", nargs="+")
    a = ap.parse_args()
    rows = []
    for path in a.cubins:
        name = os.path.splitext(os.path.basename(path))[0]
        ks = kernels_of(path)
        for (mangled, sizes), dem in zip(ks, demangle([m for m, _ in ks])):
            rows.append((name, key_of(dem), mangled, sizes, dem))
    seen = {}
    for r in rows:
        if (r[0], r[1]) in seen:
            raise SystemExit(f"two kernels with key {r[1]!r} in {r[0]}.cubin: {seen[(r[0], r[1])]} and {r[2]}")
        seen[(r[0], r[1])] = r[2]
    with open(a.out, "w") as f:
        for name, key, mangled, sizes, dem in rows:
            f.write(f"{name}\t{key}\t{mangled}\t{','.join(map(str, sizes))}\t{dem}\n")


if __name__ == "__main__":
    main()
