# pkl: pickle subset for trtllm-openengine-host

`pkl` reads and writes the pickle frames that TRT-LLM executor processes exchange over ZeroMQ
(`tensorrt_llm/executor/ipc.py`: `pickle.dumps(obj)` followed by a 32-byte HMAC-SHA256, see
`../hmacFrame.h`). It never runs Python code: `GLOBAL`, `REDUCE`, `NEWOBJ` and `BUILD` only become
nodes of a tree. Frames are decoded only after their HMAC has been verified.

Headers: `ast.h` (tree, paths, clone, equality, canonical JSON), `decoder.h`, `encoder.h`.
`opcodes.h` and `treeWalk.h` are internal. Namespace `tensorrt_llm::oehost::pkl`; every error is a
`PickleError` with a `Code`.

**The API in these three headers is frozen.** Code built on it (RequestBuilder, ResponseDecoder,
the S-ZR replay stub) may rely on everything documented here. An API change must be recorded in
the change log at the end of this file in the same commit.

## Tree

- `Document` owns nodes (`make`, `makeNone`, `makeInt`, `makeStr`, `makeTuple`, `makeDict`,
  `makeGlobal`, `makeReduce`, `makeNewObj`, ...). Nodes are `Node*`; addresses stay valid for the
  lifetime of the Document, also after it is moved. A node may point into another Document as long
  as that Document lives longer (a per-request tree can share the unchanged parts of a template).
  The Document has a root (`getRoot` / `setRoot`); `Decoder::decode` sets it.
- `Node::value` is a `std::variant` of `None`, `bool`, `Int`, `double`, `Str`, `Bytes`, `ByteArray`,
  `Tuple`, `List`, `Dict`, `Set`, `FrozenSet`, `Global`, `Object`. `kind()` gives the `Kind`,
  `is<T>()` tests, `as<T>()` returns a reference or throws `kTypeMismatch`.
- `Int` keeps any Python int as its minimal two's complement little-endian bytes (`encode_long`);
  `fromInt64`, `fromUint64`, `toInt64`, `toUint64` (empty optional when it does not fit), `toHex`.
- `Str::utf8` holds the bytes exactly as on the wire (UTF-8, surrogates allowed as CPython's
  `surrogatepass` writes them). `Bytes` and `ByteArray` hold raw bytes.
- `Dict`, `Set` and `FrozenSet` keep stream order and do not deduplicate.
- `Global{module, name}`; the name may be dotted (`PyResult.Diff`).
- `Object` is the result of `REDUCE` (`op = kReduce`, `callable`), `NEWOBJ` (`kNewObj`, `callable`
  is the class) or `NEWOBJ_EX` (`kNewObjEx`, plus `kwargs`). `args` is always a `Tuple`. Later
  opcodes applied to it are recorded: `appended` (`APPEND(S)`), `setItems` (`SETITEM(S)`) and
  `state` (`BUILD`, at most once; `nullptr` without `BUILD`).
- Memo references and `DUP` are shared `Node*`; cycles are possible (a list or dict containing
  itself, an object whose state refers to it).

How executor objects look (protocol 4, baseline `2f22a98d6e`; W1 inventory section 2.3 and 5.4):

| Python object | Tree |
|---|---|
| `GenerationRequest` | `Object{kNewObj, Global("tensorrt_llm.executor.request", "GenerationRequest"), (), state = Dict}`; the state dict keys are the instance `__dict__` keys; `_prompt_token_ids` is `Tuple(Str("\x00i32be"), Bytes(int32 values in host byte order, little-endian on x86_64 / aarch64))` |
| `SamplingParams` | `Object{kReduce, Global("tensorrt_llm.sampling_params", "_restore_sampling_params"), (Tuple(field values in dataclasses.fields order),)}` - positional, so index tables must come from the running launcher |
| `CancellingRequest` | `Object{kNewObj, Global(..., "CancellingRequest"), (), state = {"id": Int}}` |
| `LlmResponse` / `LlmResult` | `Object{kNewObj, ...}` with a state dict; `LlmResult` state `_result` is `Bytes` (executor::Result serialization) |
| `ErrorResponse` | `Object{kNewObj, Global(..., "ErrorResponse"), (client_id, error_msg, request_id)}` (NamedTuple); `error_msg` may be an `Object` of `RequestError` |
| lane sentinel | `List[None]` |

Check a concrete stream with `toCanonicalJson` before relying on a shape.

## Paths, patching, cloning, equality

- `Path` text form, steps concatenated: `[N]` (item of Tuple / List / Set / FrozenSet), `['key']`
  (first Dict entry whose key is a `Str` equal to key; `\` escapes `'` and `\`), `.state`, `.args`,
  `.kwargs`, `.callable` (Object fields). Example: `.state['sampling_params'].args[0][3]`.
  `Path::parse` throws `kMalformed`; `toString` is its inverse; builder methods `index`, `key`,
  `state`, `args`, `kwargs`, `callable`. Parse paths once, not per request.
- `find(start, path)` returns `nullptr` for a missing index, key or unset Object field and throws
  `kTypeMismatch` when a step does not apply; `resolve` throws `kPathNotFound` instead of returning
  `nullptr`; `dictGet(dict, key)` is the one-step shortcut.
- `replaceCopyOnWrite(out, start, path, value)`: copies only the nodes on the path into `out`,
  points the last slot at `value` and returns the new root. The input tree is unchanged and
  everything off the path is shared, so a read-only template can be patched concurrently from
  several threads, each with its own `out`. Sharing that ran through a copied node is not
  preserved for the copy (other references keep pointing at the template node).
- `replaceInPlace(start, path, value)` mutates; use it on a `deepClone`.
- `deepClone(out, root)` copies every reachable node, preserving sharing and cycles.
- `deepEqual(a, b)`: structural equality (same kinds and values, children in order); sharing is
  ignored, cycles are handled, floats compare by bit pattern.

Typical request build (W5): keep the decoded template Document alive for the process, pre-parse the
field paths, then per request `Document req; Node* r = tmpl.getRoot(); r = replaceCopyOnWrite(req,
r, kIdPath, req.makeInt(Int::fromUint64(clientId))); ...; std::string bytes = encode(r);`.

## Decoder

`Decoder(DecodeLimits).decode(bytes, &stats)` returns a `Document`. The stream must end exactly at
`STOP` with one value on the stack and no open `MARK`; trailing bytes are an error. Limits
(`DecodeLimits`, all raise `kLimitExceeded`): input size 64 MiB, depth 64 (longest root-to-leaf
chain, a lone scalar has depth 1), 4 Mi nodes created, memo indices below 1 Mi. `DecodeStats`
reports protocol, nodes, memo size, depth and opcode count.

### Opcodes

Accepted (protocols 2 to 5): `PROTO` (2..5) `FRAME` `STOP` `MARK` `POP` `POP_MARK` `DUP` `NONE`
`NEWTRUE` `NEWFALSE` `BININT` `BININT1` `BININT2` `LONG1` `LONG4` `BINFLOAT` `SHORT_BINUNICODE`
`BINUNICODE` `BINUNICODE8` `SHORT_BINBYTES` `BINBYTES` `BINBYTES8` `BYTEARRAY8` `EMPTY_TUPLE`
`TUPLE1` `TUPLE2` `TUPLE3` `TUPLE` `EMPTY_LIST` `APPEND` `APPENDS` `LIST` `EMPTY_DICT` `SETITEM`
`SETITEMS` `DICT` `EMPTY_SET` `ADDITEMS` `FROZENSET` `GLOBAL` `STACK_GLOBAL` `REDUCE` `NEWOBJ`
`NEWOBJ_EX` `BUILD` `MEMOIZE` `BINPUT` `LONG_BINPUT` `BINGET` `LONG_BINGET`.

Everything else (`PERSID`, `BINPERSID`, `INST`, `OBJ`, `EXT1/2/4`, `NEXT_BUFFER`,
`READONLY_BUFFER`, the protocol 0/1 text and string opcodes, ...) raises `kUnsupportedOpcode`.
Mark, memo and `POP` semantics follow CPython's C unpickler (`MEMOIZE` uses the number of memo
entries; `POP` drops the top mark when the mark is at the stack top). Stricter than CPython:
`REDUCE` / `NEWOBJ` arguments must be a tuple, `NEWOBJ_EX` kwargs a dict, `BUILD` must target an
Object and only once, `ADDITEMS` a set, `APPEND(S)` a list or Object, `SETITEM(S)` a dict or
Object, `STACK_GLOBAL` two str, str payloads valid UTF-8 (`surrogatepass`).

## Encoder

`encode(root, EncodeOptions)` writes `PROTO 4 ... STOP` without `FRAME`, with CPython's opcode
choice for ints (`BININT1/2`, `BININT`, `LONG1/4`), strings, bytes and containers (batches of
1000). Nodes reachable more than once are memoized (`MEMOIZE` / `BINGET`), so sharing and cycles
through List / Dict / Set / Object state survive; a cycle through a Tuple, FrozenSet or an
Object's callable / args / kwargs raises `kUnsupportedGraph`. `ByteArray` is written as
`builtins.bytearray(bytes)`. A `None` root raises `kUnsupportedGraph` unless
`allowNoneRoot = true`: rank0 treats a `None` request as the engine shutdown request (E-15).
Output is "loads in CPython to an equal object", not byte-identical to `pickle.dumps`.

## Canonical JSON

`toCanonicalJson(root, maxBytes, maxDepth)` is the comparison format of V-02; the Python reference
is `tests/unittest/grpc/openengine/d1_corpus/canonical.py`. Memo references are expanded; a node
already on the current print path prints as `["cycle"]`. Grammar (no whitespace):

```
None ["none"]        bool ["bool",true|false]      int ["int","<Python hex()>"]
float ["float","<16 hex digits of the big-endian IEEE-754 bits>"]
str / bytes / bytearray ["str"|"bytes"|"bytearray","<esc>"]
tuple / list / set / frozenset ["tuple"|...,[v,...]]    dict ["dict",[[k,v],...]]
global ["global","<esc module>","<esc name>"]
object ["obj","reduce"|"newobj"|"newobj_ex",callable,args,kwargs|null,[appended...],[[k,v]...],state|null]
<esc>: each byte 0x20..0x7e except " and \ as itself, every other byte as \u00XX (lowercase hex)
```

## Tests

`cpp/tests/unit_tests/openengine_host/`: `pickleTest.cpp` (unit), `pickleCorpusTest.cpp` (V-02,
V-03 against the corpus in `D1_CORPUS_DIR`), fuzz target `../fuzz/pickleDecoderFuzz.cpp` (V-21).
The corpus generator is `tests/unittest/grpc/openengine/d1_corpus/gen_corpus.py`.

## Change log

| Date | Change |
|---|---|
| 2026-11-19 | First frozen version (W4). |
