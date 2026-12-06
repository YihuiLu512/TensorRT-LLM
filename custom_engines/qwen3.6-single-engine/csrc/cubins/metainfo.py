#!/usr/bin/env python3
"""Machine-readable form (JSON) of a trtllm-gen kernel metainfo header (flashInferMetaInfo.h).

    metainfo.py --header <flashInferMetaInfo.h> --struct-header <header defining the entry struct> --struct <name>
                --blob-prefix <prefix> [--cubin-asm <fmha_cubins.cpp>] [--symbols-from <header>...] --blob-dir <dir>

Reads the header's one `static const <Struct> <list>[] = { {...}, ... };` initializer and writes JSON to stdout:

    {"source": <header>, "struct": <name>, "fields": [<member names in declaration order>],
     "symbols": {<identifier>: <value>}, "entries": [{<member>: <value>, ..., "blob": <blob name>}]}

Values: string literals -> strings, nullptr -> null, true/false -> booleans, integer / float literals -> numbers,
functional casts `ns::Type(<number>)` -> the number, brace lists with `/* mName */` tags -> objects (other brace
lists -> arrays), plain identifiers (enumerators, constexpr ints such as DATA_TYPE_E4M3, kSM_100f) -> their integer
value looked up in --symbols-from headers (listed under "symbols"), qualified enumerators such as
gemm::SmVersion::Sm107a -> the string. "blob" names the entry's cubin among the collected blobs: FMHA entries point at
an embedded symbol q36k_fmha_cubin_<i> (--cubin-asm maps it to its file), trtllm-gen GEMM / BMM entries at
<prefix><FunctionName with the first letter upper-cased>.cubin (GemmOptions.h loadCubinData). Every blob must exist
in --blob-dir. Preprocessor lines (#ifndef EXCLUDE_SM_100 ...) are ignored: all entries are kept.
"""
import argparse
import json
import os
import re
import sys


def fail(msg):
    sys.stderr.write(f"metainfo.py: {msg}\n")
    sys.exit(1)


def strip_preprocessor(text):
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def tokens(text):
    """Tokens: ('str', s) | ('tag', name) | ('{',) | ('}',) | (',',) | ('atom', s)."""
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif text.startswith("//", i):
            i = text.find("\n", i)
            i = n if i < 0 else i
        elif text.startswith("/*", i):
            j = text.find("*/", i)
            body = text[i + 2:j].strip()
            if re.fullmatch(r"m\w+", body):
                yield ("tag", body)
            i = j + 2
        elif c == '"':
            j = i + 1
            s = []
            while text[j] != '"':
                if text[j] == "\\":
                    s.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(text[j + 1], text[j + 1]))
                    j += 2
                else:
                    s.append(text[j])
                    j += 1
            yield ("str", "".join(s))
            i = j + 1
        elif c in "{},":
            yield (c,)
            i += 1
        else:
            j, depth = i, 0
            while j < n:
                d = text[j]
                if d == "(":
                    depth += 1
                elif d == ")":
                    depth -= 1
                elif depth == 0 and (d in "{},\"" or text.startswith("/*", j) or text.startswith("//", j)):
                    break
                j += 1
            yield ("atom", text[i:j].strip())
            i = j


class Parser:
    def __init__(self, toks, symbols):
        self.t = list(toks)
        self.i = 0
        self.symbols = symbols
        self.used = {}

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        tok = self.t[self.i]
        self.i += 1
        return tok

    def value(self):
        tok = self.next()
        if tok[0] == "{":
            return self.brace()
        if tok[0] == "str":
            s = tok[1]
            while self.peek() and self.peek()[0] == "str":  # adjacent literals concatenate
                s += self.next()[1]
            return s
        if tok[0] == "atom":
            return self.atom(tok[1])
        fail(f"unexpected token {tok}")

    def brace(self):
        items, tags = [], []
        while True:
            tok = self.peek()
            if tok[0] == "}":
                self.next()
                break
            tag = None
            if tok[0] == "tag":
                tag = self.next()[1]
            if self.peek()[0] == "}":  # trailing comma before }
                continue
            items.append(self.value())
            tags.append(tag)
            tok = self.next()
            if tok[0] == "}":
                break
            if tok[0] != ",":
                fail(f"expected , or }} got {tok}")
        if items and all(tags):
            return dict(zip(tags, items))
        if any(tags):
            fail(f"brace list with some tagged items: {tags}")
        return items

    def atom(self, a):
        if a == "nullptr":
            return None
        if a in ("true", "false"):
            return a == "true"
        m = re.fullmatch(r"(-?(?:0x[0-9a-fA-F]+|\d+))[uUlL]*", a)
        if m:
            return int(m.group(1), 0)
        m = re.fullmatch(r"(-?\d+\.\d*(?:[eE][-+]?\d+)?)[fF]?", a)
        if m:
            return float(m.group(1))
        m = re.fullmatch(r"[\w:]+\(\s*(-?\d+)\s*\)", a)  # functional cast, e.g. trtllm::gen::Dtype(1056776)
        if m:
            return int(m.group(1))
        if re.fullmatch(r"\w+", a):
            if a in self.symbols:
                self.used[a] = self.symbols[a]
                return self.symbols[a]
            return ("ident", a)
        if re.fullmatch(r"\w+(::\w+)+", a):
            return a
        fail(f"cannot parse value {a!r}")


def struct_fields(text, name):
    m = re.search(r"\bstruct\s+" + re.escape(name) + r"\s*\{", text)
    if not m:
        fail(f"struct {name} not found")
    i, depth = m.end(), 1
    j = i
    while depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", text[i:j - 1], flags=re.S)
    fields = []
    for decl in body.split(";"):
        decl = re.sub(r"\{[^{}]*\}", "", decl).strip()  # default member initializers
        if not decl or "(" in decl:
            continue
        decl = decl.split("=")[0].strip()
        fields.append(re.findall(r"\w+", decl)[-1])
    return fields


def symbols_from(paths):
    """Plain-identifier integer constants: `constexpr <int type> NAME = N;` and unscoped enums."""
    syms = {}
    for p in paths:
        text = re.sub(r"//[^\n]*|/\*.*?\*/", "", open(p).read(), flags=re.S)
        for m in re.finditer(r"constexpr\s+(?:u?int\d+_t|int|unsigned)\s+(\w+)\s*=\s*(-?\d+)\s*;", text):
            syms[m.group(1)] = int(m.group(2))
        for m in re.finditer(r"\benum\s+(?!class\b)\w*\s*(?::\s*\w+\s*)?\{([^}]*)\}", text):
            v = -1
            for item in m.group(1).split(","):
                item = item.strip()
                if not item:
                    continue
                if "=" in item:
                    k, e = (x.strip() for x in item.split("=", 1))
                    v = int(e, 0) if re.fullmatch(r"-?(0x[0-9a-fA-F]+|\d+)", e) else syms.get(e)
                    if v is None:
                        break
                else:
                    k, v = item, v + 1
                syms[k] = v
    return syms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--header", required=True)
    ap.add_argument("--struct-header", required=True)
    ap.add_argument("--struct", required=True)
    ap.add_argument("--blob-prefix", required=True)
    ap.add_argument("--blob-dir", required=True)
    ap.add_argument("--cubin-asm")
    ap.add_argument("--symbols-from", nargs="*", default=[])
    ap.add_argument("--source-name", help="header path to record (default: --header)")
    a = ap.parse_args()

    fields = struct_fields(open(a.struct_header).read(), a.struct)
    text = strip_preprocessor(open(a.header).read())
    m = re.search(r"static\s+const\s+[\w:]+\s+\w+\s*\[\s*\]\s*=\s*\{", text)
    if not m:
        fail(f"no static const <struct> <name>[] = {{ initializer in {a.header}")
    p = Parser(tokens(text[m.end():]), symbols_from(a.symbols_from))
    entries = p.brace()

    cubin_of = {}
    if a.cubin_asm:
        asm = open(a.cubin_asm).read()
        for sym, path in re.findall(r'"(q36k_fmha_cubin_\d+):\\n"\s*"\.incbin \\"" \w+ "/([^"\\]+)\\"', asm):
            cubin_of[sym] = path
    out = []
    for e in entries:
        if not isinstance(e, list) or len(e) != len(fields):
            fail(f"entry with {len(e) if isinstance(e, list) else '?'} values, struct {a.struct} has {len(fields)}")
        d = dict(zip(fields, e))
        blob = None
        for k, v in list(d.items()):
            if isinstance(v, tuple):  # unresolved identifier: an embedded cubin symbol, or an error
                if v[1] in cubin_of:
                    blob = a.blob_prefix + cubin_of[v[1]]
                    d[k] = None
                else:
                    fail(f"unresolved identifier {v[1]} (field {k})")
        if blob is None:
            fn = d.get("mFunctionName")
            if not fn:
                fail(f"entry without a cubin symbol or mFunctionName: {d}")
            blob = a.blob_prefix + fn[0].upper() + fn[1:] + ".cubin"
        if not os.path.isfile(os.path.join(a.blob_dir, blob)):
            fail(f"blob {blob} of entry {d.get('mFuncName') or d.get('mFunctionName')} not collected")
        d["blob"] = blob
        out.append(d)
    json.dump({"source": a.source_name or a.header, "struct": a.struct, "fields": fields, "symbols": p.used,
               "entries": out}, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
