# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reference walker for the D1 pickle subset: canonical JSON of a pickle stream, nothing executed.

It replays the stream on a symbolic stack with ``pickletools.genops`` (no ``find_class``, no
``__reduce__``), builds the same object graph as the C++ ``pkl::Decoder``
(cpp/tensorrt_llm/openengine_host/pickle/README.md) and prints it in the same canonical JSON form,
so the two can be compared byte for byte.
"""

import pickletools
import struct

# The D-11 opcode subset accepted by the C++ decoder.
SUPPORTED_OPCODES = (
    "PROTO FRAME STOP MARK POP POP_MARK DUP NONE NEWTRUE NEWFALSE BININT BININT1 BININT2 LONG1 LONG4 "
    "BINFLOAT SHORT_BINUNICODE BINUNICODE BINUNICODE8 SHORT_BINBYTES BINBYTES BINBYTES8 BYTEARRAY8 "
    "EMPTY_TUPLE TUPLE1 TUPLE2 TUPLE3 TUPLE EMPTY_LIST APPEND APPENDS LIST EMPTY_DICT SETITEM SETITEMS "
    "DICT EMPTY_SET ADDITEMS FROZENSET GLOBAL STACK_GLOBAL REDUCE NEWOBJ NEWOBJ_EX BUILD MEMOIZE BINPUT "
    "LONG_BINPUT BINGET LONG_BINGET"
).split()


class WalkError(Exception):
    """The stream is outside the subset or malformed for it."""


class Node:
    __slots__ = ("kind", "v")

    def __init__(self, kind, v=None):
        self.kind = kind
        self.v = v


def _raw_sized(data, pos, width):
    n = int.from_bytes(data[pos + 1 : pos + 1 + width], "little")
    start = pos + 1 + width
    return bytes(data[start : start + n])


def _check_utf8(raw):
    try:
        raw.decode("utf-8", "surrogatepass")
    except UnicodeDecodeError as e:
        raise WalkError(f"str is not UTF-8: {e}") from None


def walk(data):
    """Decodes ``data`` to a Node graph; returns (root, opcode_names)."""
    stack, marks, memo = [], [], {}
    names = []
    stopped_at = None

    def fence():
        return marks[-1] if marks else 0

    def pop():
        if len(stack) <= fence():
            raise WalkError("stack underflow")
        return stack.pop()

    def top():
        if len(stack) <= fence():
            raise WalkError("stack underflow")
        return stack[-1]

    def pop_mark():
        if not marks:
            raise WalkError("no MARK")
        m = marks.pop()
        items = stack[m:]
        del stack[m:]
        return items

    def pairs(items):
        if len(items) % 2:
            raise WalkError("odd dict items")
        return [[items[i], items[i + 1]] for i in range(0, len(items), 2)]

    def new_obj(op, callable_, args, kwargs=None):
        return Node(
            "obj",
            {
                "op": op,
                "callable": callable_,
                "args": args,
                "kwargs": kwargs,
                "appended": [],
                "setitems": [],
                "state": None,
            },
        )

    for opcode, arg, pos in pickletools.genops(data):
        name = opcode.name
        names.append(name)
        if name not in SUPPORTED_OPCODES:
            raise WalkError(f"unsupported opcode {name}")
        if name == "PROTO":
            if not 2 <= arg <= 5:
                raise WalkError("protocol outside 2..5")
        elif name == "FRAME":
            pass
        elif name == "STOP":
            if len(stack) != 1 or marks:
                raise WalkError("STOP needs exactly one value and no MARK")
            stopped_at = pos
        elif name == "MARK":
            marks.append(len(stack))
        elif name == "POP":
            if marks and marks[-1] == len(stack):
                marks.pop()
            else:
                pop()
        elif name == "POP_MARK":
            pop_mark()
        elif name == "DUP":
            stack.append(top())
        elif name == "NONE":
            stack.append(Node("none"))
        elif name in ("NEWTRUE", "NEWFALSE"):
            stack.append(Node("bool", name == "NEWTRUE"))
        elif name in ("BININT", "BININT1", "BININT2", "LONG1", "LONG4"):
            stack.append(Node("int", arg))
        elif name == "BINFLOAT":
            stack.append(Node("float", bytes(data[pos + 1 : pos + 9])))
        elif name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"):
            raw = _raw_sized(
                data, pos, {"SHORT_BINUNICODE": 1, "BINUNICODE": 4, "BINUNICODE8": 8}[name]
            )
            _check_utf8(raw)
            stack.append(Node("str", raw))
        elif name in ("SHORT_BINBYTES", "BINBYTES", "BINBYTES8"):
            raw = _raw_sized(data, pos, {"SHORT_BINBYTES": 1, "BINBYTES": 4, "BINBYTES8": 8}[name])
            stack.append(Node("bytes", raw))
        elif name == "BYTEARRAY8":
            stack.append(Node("bytearray", _raw_sized(data, pos, 8)))
        elif name == "EMPTY_TUPLE":
            stack.append(Node("tuple", []))
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            n = int(name[-1])
            items = [pop() for _ in range(n)][::-1]
            stack.append(Node("tuple", items))
        elif name == "TUPLE":
            stack.append(Node("tuple", pop_mark()))
        elif name == "EMPTY_LIST":
            stack.append(Node("list", []))
        elif name == "LIST":
            stack.append(Node("list", pop_mark()))
        elif name == "EMPTY_DICT":
            stack.append(Node("dict", []))
        elif name == "DICT":
            stack.append(Node("dict", pairs(pop_mark())))
        elif name == "EMPTY_SET":
            stack.append(Node("set", []))
        elif name == "FROZENSET":
            stack.append(Node("frozenset", pop_mark()))
        elif name in ("APPEND", "APPENDS"):
            items = [pop()] if name == "APPEND" else pop_mark()
            t = top()
            if t.kind == "list":
                t.v.extend(items)
            elif t.kind == "obj":
                t.v["appended"].extend(items)
            else:
                raise WalkError(f"{name} to {t.kind}")
        elif name in ("SETITEM", "SETITEMS"):
            if name == "SETITEM":
                v = pop()
                k = pop()
                items = [[k, v]]
            else:
                items = pairs(pop_mark())
            t = top()
            if t.kind == "dict":
                t.v.extend(items)
            elif t.kind == "obj":
                t.v["setitems"].extend(items)
            else:
                raise WalkError(f"{name} on {t.kind}")
        elif name == "ADDITEMS":
            items = pop_mark()
            t = top()
            if t.kind != "set":
                raise WalkError(f"ADDITEMS on {t.kind}")
            t.v.extend(items)
        elif name == "GLOBAL":
            end1 = data.index(b"\n", pos + 1)
            end2 = data.index(b"\n", end1 + 1)
            module, gname = bytes(data[pos + 1 : end1]), bytes(data[end1 + 1 : end2])
            _check_utf8(module)
            _check_utf8(gname)
            stack.append(Node("global", (module, gname)))
        elif name == "STACK_GLOBAL":
            gname = pop()
            module = pop()
            if gname.kind != "str" or module.kind != "str":
                raise WalkError("STACK_GLOBAL needs two str")
            stack.append(Node("global", (module.v, gname.v)))
        elif name == "REDUCE":
            args = pop()
            callable_ = pop()
            if args.kind != "tuple":
                raise WalkError("REDUCE args not a tuple")
            stack.append(new_obj("reduce", callable_, args))
        elif name == "NEWOBJ":
            args = pop()
            cls = pop()
            if args.kind != "tuple":
                raise WalkError("NEWOBJ args not a tuple")
            stack.append(new_obj("newobj", cls, args))
        elif name == "NEWOBJ_EX":
            kwargs = pop()
            args = pop()
            cls = pop()
            if args.kind != "tuple" or kwargs.kind != "dict":
                raise WalkError("NEWOBJ_EX needs a tuple and a dict")
            stack.append(new_obj("newobj_ex", cls, args, kwargs))
        elif name == "BUILD":
            state = pop()
            t = top()
            if t.kind != "obj":
                raise WalkError(f"BUILD on {t.kind}")
            if t.v["state"] is not None:
                raise WalkError("second BUILD")
            t.v["state"] = state
        elif name == "MEMOIZE":
            memo[len(memo)] = top()
        elif name in ("BINPUT", "LONG_BINPUT"):
            memo[arg] = top()
        elif name in ("BINGET", "LONG_BINGET"):
            if arg not in memo:
                raise WalkError(f"memo {arg} not set")
            stack.append(memo[arg])
        else:  # pragma: no cover - SUPPORTED_OPCODES and this chain are kept in step
            raise WalkError(f"unhandled opcode {name}")
    if stopped_at is None:
        raise WalkError("no STOP")
    if stopped_at + 1 != len(data):
        raise WalkError("trailing bytes after STOP")
    return stack[-1], names


def _esc(raw):
    out = ['"']
    for b in raw:
        if 0x20 <= b < 0x7F and b not in (0x22, 0x5C):
            out.append(chr(b))
        else:
            out.append("\\u00%02x" % b)
    out.append('"')
    return "".join(out)


def to_canonical_json(root):
    """Canonical JSON of a Node graph (same text as pkl::toCanonicalJson)."""
    out = []
    on_path = set()

    def items(seq):
        out.append("[")
        for i, c in enumerate(seq):
            if i:
                out.append(",")
            emit(c)
        out.append("]")

    def item_pairs(seq):
        out.append("[")
        for i, (k, v) in enumerate(seq):
            out.append(",[" if i else "[")
            emit(k)
            out.append(",")
            emit(v)
            out.append("]")
        out.append("]")

    def emit(n):
        if n is None:
            out.append("null")
            return
        if id(n) in on_path:
            out.append('["cycle"]')
            return
        on_path.add(id(n))
        k, v = n.kind, n.v
        if k == "none":
            out.append('["none"]')
        elif k == "bool":
            out.append('["bool",true]' if v else '["bool",false]')
        elif k == "int":
            out.append('["int","%s"]' % hex(v))
        elif k == "float":
            out.append('["float","%s"]' % v.hex())
        elif k in ("str", "bytes", "bytearray"):
            out.append('["%s",' % k)
            out.append(_esc(v))
            out.append("]")
        elif k == "global":
            out.append('["global",')
            out.append(_esc(v[0]))
            out.append(",")
            out.append(_esc(v[1]))
            out.append("]")
        elif k == "dict":
            out.append('["dict",')
            item_pairs(v)
            out.append("]")
        elif k == "obj":
            out.append('["obj","%s",' % v["op"])
            emit(v["callable"])
            out.append(",")
            emit(v["args"])
            out.append(",")
            emit(v["kwargs"])
            out.append(",")
            items(v["appended"])
            out.append(",")
            item_pairs(v["setitems"])
            out.append(",")
            emit(v["state"])
            out.append("]")
        else:
            out.append('["%s",' % k)
            items(v)
            out.append("]")
        on_path.discard(id(n))

    emit(root)
    return "".join(out)


def canonical_json(data):
    """(canonical JSON text, opcode names) of one pickle stream; raises WalkError outside the subset."""
    root, names = walk(data)
    return to_canonical_json(root), names


def opcode_names(data):
    """Names of every opcode in ``data`` (no subset check)."""
    return [op.name for op, _, _ in pickletools.genops(data)]


def float_bits(value):
    """Big-endian IEEE-754 bytes of a Python float, as BINFLOAT stores it."""
    return struct.pack(">d", value)
