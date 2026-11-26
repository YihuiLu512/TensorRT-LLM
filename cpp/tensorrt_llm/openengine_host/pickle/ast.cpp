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

#include "tensorrt_llm/openengine_host/pickle/ast.h"
#include "tensorrt_llm/openengine_host/pickle/treeWalk.h"

#include <array>
#include <cstring>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace tensorrt_llm::oehost::pkl
{

PickleError::PickleError(Code code, std::string const& message, std::size_t offset)
    : std::runtime_error(offset == kNoOffset
            ? std::string(toString(code)) + ": " + message
            : std::string(toString(code)) + " at byte " + std::to_string(offset) + ": " + message)
    , mCode(code)
    , mOffset(offset)
{
}

PickleError::Code PickleError::getCode() const noexcept
{
    return mCode;
}

std::size_t PickleError::getOffset() const noexcept
{
    return mOffset;
}

char const* toString(PickleError::Code code) noexcept
{
    switch (code)
    {
    case PickleError::Code::kTruncated: return "truncated";
    case PickleError::Code::kUnsupportedOpcode: return "unsupported_opcode";
    case PickleError::Code::kMalformed: return "malformed";
    case PickleError::Code::kLimitExceeded: return "limit_exceeded";
    case PickleError::Code::kTypeMismatch: return "type_mismatch";
    case PickleError::Code::kPathNotFound: return "path_not_found";
    case PickleError::Code::kUnsupportedGraph: return "unsupported_graph";
    }
    return "unknown";
}

char const* toString(Kind kind) noexcept
{
    switch (kind)
    {
    case Kind::kNone: return "none";
    case Kind::kBool: return "bool";
    case Kind::kInt: return "int";
    case Kind::kFloat: return "float";
    case Kind::kStr: return "str";
    case Kind::kBytes: return "bytes";
    case Kind::kByteArray: return "bytearray";
    case Kind::kTuple: return "tuple";
    case Kind::kList: return "list";
    case Kind::kDict: return "dict";
    case Kind::kSet: return "set";
    case Kind::kFrozenSet: return "frozenset";
    case Kind::kGlobal: return "global";
    case Kind::kObject: return "obj";
    }
    return "unknown";
}

void Node::throwKindMismatch(std::size_t wantedIndex) const
{
    throw PickleError(PickleError::Code::kTypeMismatch,
        std::string("expected ") + toString(static_cast<Kind>(wantedIndex)) + ", got " + toString(kind()));
}

// ---------------------------------------------------------------------------------------------------------------- Int

namespace
{

constexpr unsigned kByteBits = 8;
constexpr unsigned char kSignBit = 0x80;
constexpr unsigned char kAllOnes = 0xff;

std::string normalizeTwosComplement(std::string bytes)
{
    while (!bytes.empty())
    {
        auto const last = static_cast<unsigned char>(bytes.back());
        if (bytes.size() == 1)
        {
            if (last == 0)
            {
                bytes.pop_back();
            }
            break;
        }
        auto const prevNegative = (static_cast<unsigned char>(bytes[bytes.size() - 2]) & kSignBit) != 0;
        if ((last == 0 && !prevNegative) || (last == kAllOnes && prevNegative))
        {
            bytes.pop_back();
            continue;
        }
        break;
    }
    return bytes;
}

std::string littleEndian64(std::uint64_t value)
{
    std::string out(sizeof(value), '\0');
    for (std::size_t i = 0; i < sizeof(value); ++i)
    {
        out[i] = static_cast<char>((value >> (kByteBits * i)) & kAllOnes);
    }
    return out;
}

} // namespace

Int Int::fromInt64(std::int64_t value)
{
    Int r;
    r.mBytes = normalizeTwosComplement(littleEndian64(static_cast<std::uint64_t>(value)));
    return r;
}

Int Int::fromUint64(std::uint64_t value)
{
    Int r;
    auto bytes = littleEndian64(value);
    bytes.push_back('\0'); // keep it non-negative
    r.mBytes = normalizeTwosComplement(std::move(bytes));
    return r;
}

Int Int::fromTwosComplement(std::string_view littleEndian)
{
    Int r;
    r.mBytes = normalizeTwosComplement(std::string(littleEndian));
    return r;
}

bool Int::isNegative() const noexcept
{
    return !mBytes.empty() && (static_cast<unsigned char>(mBytes.back()) & kSignBit) != 0;
}

std::string const& Int::getTwosComplement() const noexcept
{
    return mBytes;
}

std::optional<std::int64_t> Int::toInt64() const
{
    if (mBytes.size() > sizeof(std::int64_t))
    {
        return std::nullopt;
    }
    std::uint64_t v = isNegative() ? ~std::uint64_t{0} : 0;
    for (std::size_t i = 0; i < mBytes.size(); ++i)
    {
        v &= ~(std::uint64_t{kAllOnes} << (kByteBits * i));
        v |= std::uint64_t{static_cast<unsigned char>(mBytes[i])} << (kByteBits * i);
    }
    return static_cast<std::int64_t>(v);
}

std::optional<std::uint64_t> Int::toUint64() const
{
    if (isNegative())
    {
        return std::nullopt;
    }
    std::size_t n = mBytes.size();
    if (n == sizeof(std::uint64_t) + 1 && mBytes.back() == '\0')
    {
        n = sizeof(std::uint64_t);
    }
    if (n > sizeof(std::uint64_t))
    {
        return std::nullopt;
    }
    std::uint64_t v = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        v |= std::uint64_t{static_cast<unsigned char>(mBytes[i])} << (kByteBits * i);
    }
    return v;
}

std::string Int::toHex() const
{
    if (mBytes.empty())
    {
        return "0x0";
    }
    std::string magnitude = mBytes;
    bool const negative = isNegative();
    if (negative)
    {
        unsigned carry = 1;
        for (auto& c : magnitude)
        {
            unsigned const v = static_cast<unsigned char>(~static_cast<unsigned char>(c)) + carry;
            c = static_cast<char>(v & kAllOnes);
            carry = v >> kByteBits;
        }
    }
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string out = negative ? "-0x" : "0x";
    bool leading = true;
    for (auto it = magnitude.rbegin(); it != magnitude.rend(); ++it)
    {
        auto const b = static_cast<unsigned char>(*it);
        for (unsigned const nibble : {static_cast<unsigned>(b >> 4U), static_cast<unsigned>(b & 0x0fU)})
        {
            if (leading && nibble == 0)
            {
                continue;
            }
            leading = false;
            out.push_back(kDigits[nibble]);
        }
    }
    if (leading)
    {
        out.push_back('0');
    }
    return out;
}

// ----------------------------------------------------------------------------------------------------------- Document

Node* Document::make(Node::Value value)
{
    auto& n = mNodes.emplace_back(Node{std::move(value), mNodes.size()});
    if (n.is<Global>())
    {
        mGlobals.push_back(&n);
    }
    return &n;
}

Node* Document::makeNone()
{
    return make(None{});
}

Node* Document::makeBool(bool value)
{
    return make(value);
}

Node* Document::makeInt(std::int64_t value)
{
    return make(Int::fromInt64(value));
}

Node* Document::makeInt(Int value)
{
    return make(std::move(value));
}

Node* Document::makeFloat(double value)
{
    return make(value);
}

Node* Document::makeStr(std::string utf8)
{
    return make(Str{std::move(utf8)});
}

Node* Document::makeBytes(std::string data)
{
    return make(Bytes{std::move(data)});
}

Node* Document::makeTuple(std::vector<Node*> items)
{
    return make(Tuple{std::move(items)});
}

Node* Document::makeList(std::vector<Node*> items)
{
    return make(List{std::move(items)});
}

Node* Document::makeDict(std::vector<std::pair<Node*, Node*>> items)
{
    return make(Dict{std::move(items)});
}

Node* Document::makeGlobal(std::string module, std::string name)
{
    return make(Global{std::move(module), std::move(name)});
}

Node* Document::makeReduce(Node* callable, Node* args)
{
    (void) args->as<Tuple>();
    return make(Object{.op = ObjectOp::kReduce, .callable = callable, .args = args});
}

Node* Document::makeNewObj(Node* cls, Node* args)
{
    (void) args->as<Tuple>();
    return make(Object{.op = ObjectOp::kNewObj, .callable = cls, .args = args});
}

Node* Document::getRoot() const noexcept
{
    return mRoot;
}

std::vector<Node const*> const& Document::getGlobals() const noexcept
{
    return mGlobals;
}

void Document::setRoot(Node* root) noexcept
{
    mRoot = root;
}

std::size_t Document::size() const noexcept
{
    return mNodes.size();
}

// --------------------------------------------------------------------------------------------------------------- Path

namespace
{

[[noreturn]] void throwPathSyntax(std::string_view text, std::size_t pos, char const* what)
{
    throw PickleError(
        PickleError::Code::kMalformed, "path '" + std::string(text) + "' at " + std::to_string(pos) + ": " + what);
}

} // namespace

Path Path::parse(std::string_view text)
{
    Path p;
    std::size_t i = 0;
    auto const consume = [&](std::string_view word)
    {
        if (text.substr(i, word.size()) == word)
        {
            i += word.size();
            return true;
        }
        return false;
    };
    while (i < text.size())
    {
        if (text[i] == '.')
        {
            if (consume(".state"))
            {
                p.state();
            }
            else if (consume(".args"))
            {
                p.args();
            }
            else if (consume(".kwargs"))
            {
                p.kwargs();
            }
            else if (consume(".callable"))
            {
                p.callable();
            }
            else
            {
                throwPathSyntax(text, i, "unknown field");
            }
            continue;
        }
        if (text[i] != '[' || i + 1 >= text.size())
        {
            throwPathSyntax(text, i, "expected '[' or '.'");
        }
        ++i;
        if (text[i] == '\'')
        {
            ++i;
            std::string k;
            bool closed = false;
            while (i < text.size())
            {
                char c = text[i++];
                if (c == '\\')
                {
                    if (i >= text.size() || (text[i] != '\'' && text[i] != '\\'))
                    {
                        throwPathSyntax(text, i, "bad escape");
                    }
                    c = text[i++];
                }
                else if (c == '\'')
                {
                    closed = true;
                    break;
                }
                k.push_back(c);
            }
            if (!closed || i >= text.size() || text[i] != ']')
            {
                throwPathSyntax(text, i, "unterminated key");
            }
            ++i;
            p.key(std::move(k));
            continue;
        }
        std::size_t n = 0;
        std::size_t digits = 0;
        constexpr std::size_t kMaxDigits = 18;
        constexpr std::size_t kDecimal = 10;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9')
        {
            if (++digits > kMaxDigits)
            {
                throwPathSyntax(text, i, "index too large");
            }
            n = n * kDecimal + static_cast<std::size_t>(text[i] - '0');
            ++i;
        }
        if (digits == 0 || i >= text.size() || text[i] != ']')
        {
            throwPathSyntax(text, i, "bad index");
        }
        ++i;
        p.index(n);
    }
    return p;
}

Path& Path::index(std::size_t i)
{
    mSteps.push_back(Step{.kind = Step::Kind::kIndex, .index = i});
    return *this;
}

Path& Path::key(std::string k)
{
    mSteps.push_back(Step{.kind = Step::Kind::kKey, .key = std::move(k)});
    return *this;
}

Path& Path::state()
{
    mSteps.push_back(Step{.kind = Step::Kind::kState});
    return *this;
}

Path& Path::args()
{
    mSteps.push_back(Step{.kind = Step::Kind::kArgs});
    return *this;
}

Path& Path::kwargs()
{
    mSteps.push_back(Step{.kind = Step::Kind::kKwargs});
    return *this;
}

Path& Path::callable()
{
    mSteps.push_back(Step{.kind = Step::Kind::kCallable});
    return *this;
}

std::vector<Path::Step> const& Path::getSteps() const noexcept
{
    return mSteps;
}

std::string Path::toString() const
{
    std::string out;
    for (auto const& s : mSteps)
    {
        switch (s.kind)
        {
        case Step::Kind::kIndex: out += "[" + std::to_string(s.index) + "]"; break;
        case Step::Kind::kKey:
        {
            out += "['";
            for (char const c : s.key)
            {
                if (c == '\'' || c == '\\')
                {
                    out.push_back('\\');
                }
                out.push_back(c);
            }
            out += "']";
            break;
        }
        case Step::Kind::kState: out += ".state"; break;
        case Step::Kind::kArgs: out += ".args"; break;
        case Step::Kind::kKwargs: out += ".kwargs"; break;
        case Step::Kind::kCallable: out += ".callable"; break;
        }
    }
    return out;
}

// --------------------------------------------------------------------------------------------------- Tree navigation

namespace
{

//! Slot of node named by step; nullptr when the index / key does not exist. Throws on a kind mismatch.
Node** slotOf(Node* node, Path::Step const& step)
{
    using SK = Path::Step::Kind;
    switch (step.kind)
    {
    case SK::kIndex:
    {
        std::vector<Node*>* items = nullptr;
        if (auto* t = std::get_if<Tuple>(&node->value))
        {
            items = &t->items;
        }
        else if (auto* l = std::get_if<List>(&node->value))
        {
            items = &l->items;
        }
        else if (auto* s = std::get_if<Set>(&node->value))
        {
            items = &s->items;
        }
        else if (auto* f = std::get_if<FrozenSet>(&node->value))
        {
            items = &f->items;
        }
        else
        {
            throw PickleError(PickleError::Code::kTypeMismatch, std::string("index step on ") + toString(node->kind()));
        }
        return step.index < items->size() ? &(*items)[step.index] : nullptr;
    }
    case SK::kKey:
    {
        for (auto& [k, v] : node->as<Dict>().items)
        {
            if (k != nullptr && k->is<Str>() && k->as<Str>().utf8 == step.key)
            {
                return &v;
            }
        }
        return nullptr;
    }
    case SK::kState: return &node->as<Object>().state;
    case SK::kArgs: return &node->as<Object>().args;
    case SK::kKwargs: return &node->as<Object>().kwargs;
    case SK::kCallable: return &node->as<Object>().callable;
    }
    return nullptr;
}

} // namespace

Node* find(Node* start, Path const& path)
{
    Node* cur = start;
    for (auto const& step : path.getSteps())
    {
        if (cur == nullptr)
        {
            return nullptr;
        }
        Node** slot = slotOf(cur, step);
        cur = slot == nullptr ? nullptr : *slot;
    }
    return cur;
}

Node const* find(Node const* start, Path const& path)
{
    // slotOf never writes through the pointer it returns here.
    return find(const_cast<Node*>(start), path);
}

Node* resolve(Node* start, Path const& path)
{
    Node* n = find(start, path);
    if (n == nullptr)
    {
        throw PickleError(PickleError::Code::kPathNotFound, "path '" + path.toString() + "' not found");
    }
    return n;
}

Node const* dictGet(Node const* dict, std::string_view key)
{
    for (auto const& [k, v] : dict->as<Dict>().items)
    {
        if (k != nullptr && k->is<Str>() && k->as<Str>().utf8 == key)
        {
            return v;
        }
    }
    return nullptr;
}

void replaceInPlace(Node* start, Path const& path, Node* value)
{
    auto const& steps = path.getSteps();
    if (steps.empty())
    {
        throw PickleError(PickleError::Code::kPathNotFound, "replaceInPlace needs a non-empty path");
    }
    Node* cur = start;
    for (std::size_t i = 0; i < steps.size(); ++i)
    {
        Node** slot = cur == nullptr ? nullptr : slotOf(cur, steps[i]);
        if (slot == nullptr || (i + 1 < steps.size() && *slot == nullptr))
        {
            throw PickleError(PickleError::Code::kPathNotFound, "path '" + path.toString() + "' not found");
        }
        if (i + 1 == steps.size())
        {
            *slot = value;
            return;
        }
        cur = *slot;
    }
}

Node* replaceCopyOnWrite(Document& out, Node* start, Path const& path, Node* value)
{
    auto const& steps = path.getSteps();
    if (steps.empty())
    {
        return value;
    }
    Node* const root = out.make(start->value);
    Node* cur = root;
    for (std::size_t i = 0; i < steps.size(); ++i)
    {
        Node** slot = slotOf(cur, steps[i]);
        if (slot == nullptr || (i + 1 < steps.size() && *slot == nullptr))
        {
            throw PickleError(PickleError::Code::kPathNotFound, "path '" + path.toString() + "' not found");
        }
        if (i + 1 == steps.size())
        {
            *slot = value;
            break;
        }
        Node* copy = out.make((*slot)->value);
        *slot = copy;
        cur = copy;
    }
    return root;
}

Node* deepClone(Document& out, Node const* root)
{
    if (root == nullptr)
    {
        return nullptr;
    }
    std::unordered_map<Node const*, Node*> copies;
    std::vector<Node*> pending;
    auto const copyOf = [&](Node const* src)
    {
        auto [it, inserted] = copies.try_emplace(src, nullptr);
        if (inserted)
        {
            it->second = out.make(src->value);
            pending.push_back(it->second);
        }
        return it->second;
    };
    Node* const result = copyOf(root);
    while (!pending.empty())
    {
        Node* n = pending.back();
        pending.pop_back();
        detail::forEachChildSlot(*n,
            [&](Node*& slot)
            {
                if (slot != nullptr)
                {
                    slot = copyOf(slot);
                }
            });
    }
    return result;
}

// ---------------------------------------------------------------------------------------------------------- deepEqual

namespace
{

class EqualityChecker
{
public:
    bool equal(Node const* a, Node const* b, std::size_t depth)
    {
        constexpr std::size_t kMaxDepth = 4096;
        if (a == b)
        {
            return true;
        }
        if (a == nullptr || b == nullptr || a->kind() != b->kind())
        {
            return false;
        }
        if (depth > kMaxDepth)
        {
            throw PickleError(PickleError::Code::kLimitExceeded, "deepEqual: tree too deep");
        }
        if (!mInProgress.insert({a, b}).second)
        {
            return true; // already being compared further up: a cycle that matches so far
        }
        bool const r = std::visit([&](auto const& va) { return equalValue(va, *b, depth); }, a->value);
        mInProgress.erase({a, b});
        return r;
    }

private:
    bool equalItems(std::vector<Node*> const& x, std::vector<Node*> const& y, std::size_t depth)
    {
        if (x.size() != y.size())
        {
            return false;
        }
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            if (!equal(x[i], y[i], depth + 1))
            {
                return false;
            }
        }
        return true;
    }

    bool equalPairs(
        std::vector<std::pair<Node*, Node*>> const& x, std::vector<std::pair<Node*, Node*>> const& y, std::size_t depth)
    {
        if (x.size() != y.size())
        {
            return false;
        }
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            if (!equal(x[i].first, y[i].first, depth + 1) || !equal(x[i].second, y[i].second, depth + 1))
            {
                return false;
            }
        }
        return true;
    }

    template <typename T>
    bool equalValue(T const& va, Node const& b, std::size_t depth)
    {
        T const& vb = std::get<T>(b.value);
        if constexpr (std::is_same_v<T, None>)
        {
            return true;
        }
        else if constexpr (std::is_same_v<T, bool> || std::is_same_v<T, Int>)
        {
            return va == vb;
        }
        else if constexpr (std::is_same_v<T, double>)
        {
            return std::memcmp(&va, &vb, sizeof(double)) == 0;
        }
        else if constexpr (std::is_same_v<T, Str>)
        {
            return va.utf8 == vb.utf8;
        }
        else if constexpr (std::is_same_v<T, Bytes> || std::is_same_v<T, ByteArray>)
        {
            return va.data == vb.data;
        }
        else if constexpr (std::is_same_v<T, Global>)
        {
            return va.module == vb.module && va.name == vb.name;
        }
        else if constexpr (std::is_same_v<T, Dict>)
        {
            return equalPairs(va.items, vb.items, depth);
        }
        else if constexpr (std::is_same_v<T, Object>)
        {
            return va.op == vb.op && equal(va.callable, vb.callable, depth + 1) && equal(va.args, vb.args, depth + 1)
                && equal(va.kwargs, vb.kwargs, depth + 1) && equalItems(va.appended, vb.appended, depth)
                && equalPairs(va.setItems, vb.setItems, depth) && equal(va.state, vb.state, depth + 1);
        }
        else
        {
            return equalItems(va.items, vb.items, depth);
        }
    }

    std::set<std::pair<Node const*, Node const*>> mInProgress;
};

} // namespace

bool deepEqual(Node const* a, Node const* b)
{
    EqualityChecker checker;
    return checker.equal(a, b, 0);
}

// ------------------------------------------------------------------------------------------------- Canonical JSON

namespace
{

class CanonicalPrinter
{
public:
    CanonicalPrinter(std::size_t maxBytes, std::size_t maxDepth)
        : mMaxBytes(maxBytes)
        , mMaxDepth(maxDepth)
    {
    }

    std::string take()
    {
        return std::move(mOut);
    }

    void print(Node const* n, std::size_t depth)
    {
        if (n == nullptr)
        {
            put("null");
            return;
        }
        if (depth > mMaxDepth)
        {
            throw PickleError(PickleError::Code::kLimitExceeded, "canonical JSON: tree deeper than maxDepth");
        }
        if (!mOnPath.insert(n).second)
        {
            put("[\"cycle\"]");
            return;
        }
        std::visit([&](auto const& v) { printValue(v, depth); }, n->value);
        mOnPath.erase(n);
    }

private:
    void put(std::string_view s)
    {
        if (mOut.size() + s.size() > mMaxBytes)
        {
            throw PickleError(PickleError::Code::kLimitExceeded, "canonical JSON larger than maxBytes");
        }
        mOut.append(s);
    }

    //! Bytes 0x20..0x7e except '"' and '\' are literal; every other byte is \u00XX (lowercase hex).
    void putEscaped(std::string_view bytes)
    {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s;
        s.reserve(bytes.size() + 2);
        s.push_back('"');
        for (char const c : bytes)
        {
            auto const b = static_cast<unsigned char>(c);
            constexpr unsigned char kFirstPrintable = 0x20;
            constexpr unsigned char kDel = 0x7f;
            if (b >= kFirstPrintable && b < kDel && b != '"' && b != '\\')
            {
                s.push_back(c);
            }
            else
            {
                s += "\\u00";
                s.push_back(kHex[b >> 4U]);
                s.push_back(kHex[b & 0x0fU]);
            }
        }
        s.push_back('"');
        put(s);
    }

    void printItems(std::vector<Node*> const& items, std::size_t depth)
    {
        put("[");
        for (std::size_t i = 0; i < items.size(); ++i)
        {
            if (i > 0)
            {
                put(",");
            }
            print(items[i], depth + 1);
        }
        put("]");
    }

    void printPairs(std::vector<std::pair<Node*, Node*>> const& items, std::size_t depth)
    {
        put("[");
        for (std::size_t i = 0; i < items.size(); ++i)
        {
            put(i > 0 ? ",[" : "[");
            print(items[i].first, depth + 1);
            put(",");
            print(items[i].second, depth + 1);
            put("]");
        }
        put("]");
    }

    template <typename T>
    void printValue(T const& v, std::size_t depth)
    {
        if constexpr (std::is_same_v<T, None>)
        {
            put("[\"none\"]");
        }
        else if constexpr (std::is_same_v<T, bool>)
        {
            put(v ? "[\"bool\",true]" : "[\"bool\",false]");
        }
        else if constexpr (std::is_same_v<T, Int>)
        {
            put("[\"int\",\"" + v.toHex() + "\"]");
        }
        else if constexpr (std::is_same_v<T, double>)
        {
            static constexpr char kHex[] = "0123456789abcdef";
            std::uint64_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            std::string s = "[\"float\",\"";
            constexpr int kNibbles = 16;
            for (int i = kNibbles - 1; i >= 0; --i)
            {
                s.push_back(kHex[(bits >> (4U * static_cast<unsigned>(i))) & 0x0fU]);
            }
            put(s + "\"]");
        }
        else if constexpr (std::is_same_v<T, Str>)
        {
            put("[\"str\",");
            putEscaped(v.utf8);
            put("]");
        }
        else if constexpr (std::is_same_v<T, Bytes>)
        {
            put("[\"bytes\",");
            putEscaped(v.data);
            put("]");
        }
        else if constexpr (std::is_same_v<T, ByteArray>)
        {
            put("[\"bytearray\",");
            putEscaped(v.data);
            put("]");
        }
        else if constexpr (std::is_same_v<T, Global>)
        {
            put("[\"global\",");
            putEscaped(v.module);
            put(",");
            putEscaped(v.name);
            put("]");
        }
        else if constexpr (std::is_same_v<T, Dict>)
        {
            put("[\"dict\",");
            printPairs(v.items, depth);
            put("]");
        }
        else if constexpr (std::is_same_v<T, Object>)
        {
            put(v.op == ObjectOp::kReduce       ? "[\"obj\",\"reduce\","
                    : v.op == ObjectOp::kNewObj ? "[\"obj\",\"newobj\","
                                                : "[\"obj\",\"newobj_ex\",");
            print(v.callable, depth + 1);
            put(",");
            print(v.args, depth + 1);
            put(",");
            print(v.kwargs, depth + 1);
            put(",");
            printItems(v.appended, depth);
            put(",");
            printPairs(v.setItems, depth);
            put(",");
            print(v.state, depth + 1);
            put("]");
        }
        else
        {
            put(std::is_same_v<T, Tuple>      ? "[\"tuple\","
                    : std::is_same_v<T, List> ? "[\"list\","
                    : std::is_same_v<T, Set>  ? "[\"set\","
                                              : "[\"frozenset\",");
            printItems(v.items, depth);
            put("]");
        }
    }

    std::size_t mMaxBytes;
    std::size_t mMaxDepth;
    std::string mOut;
    std::unordered_set<Node const*> mOnPath;
};

} // namespace

std::string toCanonicalJson(Node const* root, std::size_t maxBytes, std::size_t maxDepth)
{
    CanonicalPrinter printer(maxBytes, maxDepth);
    printer.print(root, 0);
    return printer.take();
}

} // namespace tensorrt_llm::oehost::pkl
