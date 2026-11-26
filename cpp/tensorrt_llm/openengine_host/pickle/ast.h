/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

//! Object tree of a pickle stream, without any Python semantics.
//!
//! The public API of this header is frozen; see pickle/README.md for the contract and the change log.
//! Nodes are owned by a Document and referenced by raw pointers, so a graph may share nodes (memo references) and
//! contain cycles without leaking. A node may point into another Document as long as that Document outlives it
//! (for example a per-request tree that shares the unchanged parts of a long-lived template).

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace tensorrt_llm::oehost::pkl
{

//! Error raised by every pickle component (decoder, encoder, paths, canonical JSON).
class PickleError : public std::runtime_error
{
public:
    enum class Code
    {
        kTruncated,         //!< Input ended in the middle of an opcode or before STOP.
        kUnsupportedOpcode, //!< Opcode outside the supported subset (README "Opcodes").
        kMalformed,         //!< Stack, mark, memo or argument shape that the subset does not accept.
        kLimitExceeded,     //!< One of DecodeLimits (or an encoder/printer bound) was exceeded.
        kTypeMismatch,      //!< Node::as<T>() or a path step applied to a node of another kind.
        kPathNotFound,      //!< A path step that names a missing index or key.
        kUnsupportedGraph,  //!< Graph the encoder cannot express (cycle through a tuple, object arguments, ...).
    };

    static constexpr std::size_t kNoOffset = SIZE_MAX;

    PickleError(Code code, std::string const& message, std::size_t offset = kNoOffset);

    [[nodiscard]] Code getCode() const noexcept;

    //! Byte offset of the failing opcode for decoder errors, kNoOffset otherwise.
    [[nodiscard]] std::size_t getOffset() const noexcept;

private:
    Code mCode;
    std::size_t mOffset;
};

[[nodiscard]] char const* toString(PickleError::Code code) noexcept;

//! Python int of any size, kept as its minimal little-endian two's complement bytes (pickle's encode_long form;
//! zero is the empty string).
class Int
{
public:
    Int() = default;
    [[nodiscard]] static Int fromInt64(std::int64_t value);
    [[nodiscard]] static Int fromUint64(std::uint64_t value);
    //! Any two's complement little-endian byte string; redundant sign bytes are dropped.
    [[nodiscard]] static Int fromTwosComplement(std::string_view littleEndian);

    [[nodiscard]] std::optional<std::int64_t> toInt64() const;
    [[nodiscard]] std::optional<std::uint64_t> toUint64() const;
    [[nodiscard]] bool isNegative() const noexcept;
    [[nodiscard]] std::string const& getTwosComplement() const noexcept;
    //! Same text as Python's hex(): "0x0", "0x1f", "-0x80".
    [[nodiscard]] std::string toHex() const;

    bool operator==(Int const& other) const = default;

private:
    std::string mBytes;
};

struct Node;

//! Python None.
struct None
{
    bool operator==(None const&) const = default;
};

//! str: the raw UTF-8 bytes as on the wire (pickle writes str with errors="surrogatepass").
struct Str
{
    std::string utf8;
};

//! bytes.
struct Bytes
{
    std::string data;
};

//! bytearray (protocol 5 BYTEARRAY8 only; protocol 4 writes bytearray as a REDUCE of builtins.bytearray).
struct ByteArray
{
    std::string data;
};

struct Tuple
{
    std::vector<Node*> items;
};

struct List
{
    std::vector<Node*> items;
};

//! dict in insertion order. Keys are not deduplicated: the tree keeps what the stream contains.
struct Dict
{
    std::vector<std::pair<Node*, Node*>> items;
};

//! set in insertion order, not deduplicated.
struct Set
{
    std::vector<Node*> items;
};

//! frozenset in stream order, not deduplicated.
struct FrozenSet
{
    std::vector<Node*> items;
};

//! A class or function named by GLOBAL or STACK_GLOBAL. The name may be dotted (for example "PyResult.Diff").
struct Global
{
    std::string module;
    std::string name;
};

//! How an Object was created.
enum class ObjectOp
{
    kReduce,   //!< callable(*args)
    kNewObj,   //!< cls.__new__(cls, *args)
    kNewObjEx, //!< cls.__new__(cls, *args, **kwargs)
};

//! Result of REDUCE / NEWOBJ / NEWOBJ_EX, plus what later opcodes applied to it. Nothing is executed.
struct Object
{
    ObjectOp op = ObjectOp::kReduce;
    Node* callable = nullptr;                      //!< REDUCE: the callable; NEWOBJ(_EX): the class.
    Node* args = nullptr;                          //!< Always a Tuple node.
    Node* kwargs = nullptr;                        //!< NEWOBJ_EX: a Dict node; nullptr otherwise.
    std::vector<Node*> appended;                   //!< APPEND / APPENDS applied to the object.
    std::vector<std::pair<Node*, Node*>> setItems; //!< SETITEM / SETITEMS applied to the object.
    Node* state = nullptr;                         //!< BUILD argument; nullptr when there was no BUILD.
};

//! Node kinds, in the order of the alternatives of Node::Value.
enum class Kind
{
    kNone,
    kBool,
    kInt,
    kFloat,
    kStr,
    kBytes,
    kByteArray,
    kTuple,
    kList,
    kDict,
    kSet,
    kFrozenSet,
    kGlobal,
    kObject,
};

[[nodiscard]] char const* toString(Kind kind) noexcept;

//! One node of the tree. Children are raw pointers owned by some Document.
struct Node
{
    using Value = std::variant<None, bool, Int, double, Str, Bytes, ByteArray, Tuple, List, Dict, Set, FrozenSet,
        Global, Object>;

    Value value;
    //! Position in the owning Document (0, 1, 2, ... in allocation order); lets tree walks keep per-node state in a
    //! vector instead of a hash map.
    std::size_t index = 0;

    [[nodiscard]] Kind kind() const noexcept
    {
        return static_cast<Kind>(value.index());
    }

    template <typename T>
    [[nodiscard]] bool is() const noexcept
    {
        return std::holds_alternative<T>(value);
    }

    //! Throws PickleError(kTypeMismatch) when the node holds another alternative.
    template <typename T>
    [[nodiscard]] T& as()
    {
        if (auto* p = std::get_if<T>(&value))
        {
            return *p;
        }
        throwKindMismatch(Node::Value(T{}).index());
    }

    template <typename T>
    [[nodiscard]] T const& as() const
    {
        if (auto const* p = std::get_if<T>(&value))
        {
            return *p;
        }
        throwKindMismatch(Node::Value(T{}).index());
    }

private:
    [[noreturn]] void throwKindMismatch(std::size_t wantedIndex) const;
};

//! Owns nodes. Addresses stay valid for the lifetime of the Document, including across moves.
class Document
{
public:
    Document() = default;
    Document(Document const&) = delete;
    Document& operator=(Document const&) = delete;
    Document(Document&&) noexcept = default;
    Document& operator=(Document&&) noexcept = default;
    ~Document() = default;

    //! Allocates a node owned by this Document.
    Node* make(Node::Value value);

    Node* makeNone();
    Node* makeBool(bool value);
    Node* makeInt(std::int64_t value);
    Node* makeInt(Int value);
    Node* makeFloat(double value);
    Node* makeStr(std::string utf8);
    Node* makeBytes(std::string data);
    Node* makeTuple(std::vector<Node*> items);
    Node* makeList(std::vector<Node*> items);
    Node* makeDict(std::vector<std::pair<Node*, Node*>> items);
    Node* makeGlobal(std::string module, std::string name);
    //! Object{op = kReduce, callable, args}; args must be a Tuple node.
    Node* makeReduce(Node* callable, Node* args);
    //! Object{op = kNewObj, cls, args}; args must be a Tuple node.
    Node* makeNewObj(Node* cls, Node* args);

    [[nodiscard]] Node* getRoot() const noexcept;
    void setRoot(Node* root) noexcept;

    //! Number of nodes allocated by this Document.
    [[nodiscard]] std::size_t size() const noexcept;

    //! Every Global node of this Document, in allocation order.
    [[nodiscard]] std::vector<Node const*> const& getGlobals() const noexcept;

private:
    std::deque<Node> mNodes;
    std::vector<Node const*> mGlobals;
    Node* mRoot = nullptr;
};

//! A path from a node to one of its descendants.
//!
//! Text form, steps concatenated without separators:
//!   [N]        item N of a Tuple / List / Set / FrozenSet (N >= 0, decimal)
//!   ['key']    value of the first Dict entry whose key is a Str equal to key ('\\' escapes ' and \)
//!   .state .args .kwargs .callable   the matching field of an Object
//! Example: ".state['sampling_params'].args[0][3]". The empty path names the start node.
class Path
{
public:
    struct Step
    {
        enum class Kind
        {
            kIndex,
            kKey,
            kState,
            kArgs,
            kKwargs,
            kCallable,
        };

        Kind kind = Kind::kIndex;
        std::size_t index = 0; //!< kIndex only.
        std::string key;       //!< kKey only.
    };

    Path() = default;

    //! Throws PickleError(kMalformed) on a syntax error.
    [[nodiscard]] static Path parse(std::string_view text);

    Path& index(std::size_t i);
    Path& key(std::string k);
    Path& state();
    Path& args();
    Path& kwargs();
    Path& callable();

    [[nodiscard]] std::vector<Step> const& getSteps() const noexcept;
    //! Inverse of parse().
    [[nodiscard]] std::string toString() const;

private:
    std::vector<Step> mSteps;
};

//! The node at path, or nullptr when a step names a missing index / key / unset Object field.
//! Throws PickleError(kTypeMismatch) when a step does not apply to the node kind.
[[nodiscard]] Node* find(Node* start, Path const& path);
[[nodiscard]] Node const* find(Node const* start, Path const& path);

//! Like find() but throws PickleError(kPathNotFound) instead of returning nullptr.
[[nodiscard]] Node* resolve(Node* start, Path const& path);

//! Value of the first entry of a Dict node whose key is a Str equal to key; nullptr if absent.
//! Throws PickleError(kTypeMismatch) when dict is not a Dict.
[[nodiscard]] Node const* dictGet(Node const* dict, std::string_view key);

//! Points the parent slot named by path at value (mutates the tree in place). The path must not be empty.
void replaceInPlace(Node* start, Path const& path, Node* value);

//! Copy-on-write replacement: copies (shallowly, into out) every node on the path from start to the parent slot,
//! points the copied slot at value and returns the copied start node. Nodes off the path are shared with the input,
//! which is left unchanged. An empty path returns value.
[[nodiscard]] Node* replaceCopyOnWrite(Document& out, Node* start, Path const& path, Node* value);

//! Copies every node reachable from root into out, preserving sharing and cycles; returns the copy of root.
[[nodiscard]] Node* deepClone(Document& out, Node const* root);

//! Structural equality: same kinds, same scalars, same children in the same order. Sharing is ignored; cycles are
//! handled (a pair of nodes already under comparison is assumed equal).
[[nodiscard]] bool deepEqual(Node const* a, Node const* b);

//! Canonical JSON text of the tree (README "Canonical JSON"); memo references are expanded and a node that is
//! already being printed on the current path prints as ["cycle"]. Throws PickleError(kLimitExceeded) when the
//! output would exceed maxBytes or the tree is deeper than maxDepth.
[[nodiscard]] std::string toCanonicalJson(
    Node const* root, std::size_t maxBytes = std::size_t{256} << 20, std::size_t maxDepth = 1024);

} // namespace tensorrt_llm::oehost::pkl
