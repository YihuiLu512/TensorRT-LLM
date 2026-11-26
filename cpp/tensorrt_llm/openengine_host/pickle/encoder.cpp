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

#include "tensorrt_llm/openengine_host/pickle/encoder.h"
#include "tensorrt_llm/openengine_host/pickle/opcodes.h"
#include "tensorrt_llm/openengine_host/pickle/treeWalk.h"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace tensorrt_llm::oehost::pkl
{

namespace
{

namespace op = detail::op;
using Code = PickleError::Code;

constexpr std::size_t kBatchSize = 1000; // same batching as CPython's pickler
constexpr std::uint64_t kUint8Max = 0xff;
constexpr std::uint64_t kUint16Max = 0xffff;
constexpr std::uint64_t kUint32Max = 0xffffffffULL;
constexpr int kProtocol = 4;

bool isScalar(Node const& n)
{
    return n.is<None>() || n.is<bool>() || n.is<Int>() || n.is<double>();
}

class Writer
{
public:
    Writer(Node const* root, EncodeOptions const& options)
        : mOptions(options)
    {
        countReferences(root);
    }

    std::string run(Node const* root)
    {
        mOut.push_back(static_cast<char>(op::kProto));
        mOut.push_back(static_cast<char>(kProtocol));
        emit(root, 0);
        mOut.push_back(static_cast<char>(op::kStop));
        return std::move(mOut);
    }

private:
    void countReferences(Node const* root)
    {
        std::vector<Node*> work;
        auto const visit = [&](Node* n)
        {
            if (n == nullptr || isScalar(*n))
            {
                return;
            }
            if (mRefs[n]++ == 0)
            {
                work.push_back(n);
            }
        };
        // countReferences only reads through the pointers; forEachChildSlot needs a mutable node.
        visit(const_cast<Node*>(root));
        while (!work.empty())
        {
            Node* n = work.back();
            work.pop_back();
            detail::forEachChildSlot(*n, [&](Node*& c) { visit(c); });
        }
    }

    void byte(std::uint8_t b)
    {
        mOut.push_back(static_cast<char>(b));
    }

    void unsignedLE(std::uint64_t v, std::size_t n)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            mOut.push_back(static_cast<char>((v >> (8U * i)) & kUint8Max));
        }
    }

    void sized(std::string_view data, std::uint8_t shortOp, std::uint8_t op4, std::uint8_t op8)
    {
        if (data.size() <= kUint8Max)
        {
            byte(shortOp);
            unsignedLE(data.size(), 1);
        }
        else if (data.size() <= kUint32Max)
        {
            byte(op4);
            unsignedLE(data.size(), 4);
        }
        else
        {
            byte(op8);
            unsignedLE(data.size(), 8);
        }
        mOut.append(data);
    }

    void str(std::string_view utf8)
    {
        sized(utf8, op::kShortBinUnicode, op::kBinUnicode, op::kBinUnicode8);
    }

    void integer(Int const& v)
    {
        if (auto const s = v.toInt64())
        {
            constexpr std::int64_t kInt32Min = -0x80000000LL;
            constexpr std::int64_t kInt32Max = 0x7fffffffLL;
            if (*s >= 0 && static_cast<std::uint64_t>(*s) <= kUint8Max)
            {
                byte(op::kBinInt1);
                unsignedLE(static_cast<std::uint64_t>(*s), 1);
                return;
            }
            if (*s >= 0 && static_cast<std::uint64_t>(*s) <= kUint16Max)
            {
                byte(op::kBinInt2);
                unsignedLE(static_cast<std::uint64_t>(*s), 2);
                return;
            }
            if (*s >= kInt32Min && *s <= kInt32Max)
            {
                byte(op::kBinInt);
                unsignedLE(static_cast<std::uint64_t>(*s) & kUint32Max, 4);
                return;
            }
        }
        auto const& bytes = v.getTwosComplement();
        if (bytes.size() <= kUint8Max)
        {
            byte(op::kLong1);
            unsignedLE(bytes.size(), 1);
        }
        else
        {
            if (bytes.size() > static_cast<std::size_t>(kUint32Max >> 1U))
            {
                throw PickleError(Code::kLimitExceeded, "int too large for LONG4");
            }
            byte(op::kLong4);
            unsignedLE(bytes.size(), 4);
        }
        mOut.append(bytes);
    }

    void memoize(Node const* n)
    {
        byte(op::kMemoize);
        mMemo.emplace(n, mMemo.size());
    }

    void maybeMemoize(Node const* n)
    {
        if (mRefs[n] > 1)
        {
            memoize(n);
        }
    }

    void memoGet(std::size_t index)
    {
        if (index <= kUint8Max)
        {
            byte(op::kBinGet);
            unsignedLE(index, 1);
        }
        else
        {
            byte(op::kLongBinGet);
            unsignedLE(index, 4);
        }
    }

    void batches(std::vector<Node*> const& items, std::uint8_t one, std::uint8_t many, std::size_t depth)
    {
        for (std::size_t start = 0; start < items.size(); start += kBatchSize)
        {
            std::size_t const end = std::min(items.size(), start + kBatchSize);
            if (end - start == 1 && one != 0)
            {
                emit(items[start], depth + 1);
                byte(one);
                continue;
            }
            byte(op::kMark);
            for (std::size_t i = start; i < end; ++i)
            {
                emit(items[i], depth + 1);
            }
            byte(many);
        }
    }

    void pairBatches(std::vector<std::pair<Node*, Node*>> const& items, std::size_t depth)
    {
        for (std::size_t start = 0; start < items.size(); start += kBatchSize)
        {
            std::size_t const end = std::min(items.size(), start + kBatchSize);
            if (end - start == 1)
            {
                emit(items[start].first, depth + 1);
                emit(items[start].second, depth + 1);
                byte(op::kSetItem);
                continue;
            }
            byte(op::kMark);
            for (std::size_t i = start; i < end; ++i)
            {
                emit(items[i].first, depth + 1);
                emit(items[i].second, depth + 1);
            }
            byte(op::kSetItems);
        }
    }

    //! Emits the children of a node that is only memoized after they are written (tuple, frozenset, object
    //! creation); a reference back to it from inside cannot be expressed.
    template <typename F>
    void sealed(Node const* n, F&& body)
    {
        mSealed.insert(n);
        body();
        mSealed.erase(n);
    }

    void emit(Node const* n, std::size_t depth)
    {
        if (n == nullptr)
        {
            throw PickleError(Code::kUnsupportedGraph, "null child");
        }
        if (depth > mOptions.maxDepth)
        {
            throw PickleError(Code::kLimitExceeded, "tree deeper than EncodeOptions::maxDepth");
        }
        if (auto const it = mMemo.find(n); it != mMemo.end())
        {
            memoGet(it->second);
            return;
        }
        if (mSealed.count(n) != 0)
        {
            throw PickleError(
                Code::kUnsupportedGraph, std::string("cycle through a ") + toString(n->kind()) + " is not encodable");
        }
        std::visit([&](auto const& v) { emitValue(n, v, depth); }, n->value);
    }

    template <typename T>
    void emitValue(Node const* n, T const& v, std::size_t depth)
    {
        if constexpr (std::is_same_v<T, None>)
        {
            byte(op::kNone);
        }
        else if constexpr (std::is_same_v<T, bool>)
        {
            byte(v ? op::kNewTrue : op::kNewFalse);
        }
        else if constexpr (std::is_same_v<T, Int>)
        {
            integer(v);
        }
        else if constexpr (std::is_same_v<T, double>)
        {
            std::uint64_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            byte(op::kBinFloat);
            for (int i = 7; i >= 0; --i)
            {
                mOut.push_back(static_cast<char>((bits >> (8U * static_cast<unsigned>(i))) & kUint8Max));
            }
        }
        else if constexpr (std::is_same_v<T, Str>)
        {
            str(v.utf8);
            maybeMemoize(n);
        }
        else if constexpr (std::is_same_v<T, Bytes>)
        {
            sized(v.data, op::kShortBinBytes, op::kBinBytes, op::kBinBytes8);
            maybeMemoize(n);
        }
        else if constexpr (std::is_same_v<T, ByteArray>)
        {
            str("builtins");
            str("bytearray");
            byte(op::kStackGlobal);
            sized(v.data, op::kShortBinBytes, op::kBinBytes, op::kBinBytes8);
            byte(op::kTuple1);
            byte(op::kReduce);
            maybeMemoize(n);
        }
        else if constexpr (std::is_same_v<T, Global>)
        {
            str(v.module);
            str(v.name);
            byte(op::kStackGlobal);
            maybeMemoize(n);
        }
        else if constexpr (std::is_same_v<T, Tuple>)
        {
            sealed(n,
                [&]
                {
                    std::size_t const size = v.items.size();
                    constexpr std::size_t kMaxShortTuple = 3;
                    if (size == 0)
                    {
                        byte(op::kEmptyTuple);
                        return;
                    }
                    if (size > kMaxShortTuple)
                    {
                        byte(op::kMark);
                    }
                    for (auto const* c : v.items)
                    {
                        emit(c, depth + 1);
                    }
                    byte(size > kMaxShortTuple ? op::kTuple : static_cast<std::uint8_t>(op::kTuple1 + size - 1));
                });
            maybeMemoize(n);
        }
        else if constexpr (std::is_same_v<T, FrozenSet>)
        {
            sealed(n,
                [&]
                {
                    byte(op::kMark);
                    for (auto const* c : v.items)
                    {
                        emit(c, depth + 1);
                    }
                    byte(op::kFrozenSet);
                });
            maybeMemoize(n);
        }
        else if constexpr (std::is_same_v<T, List>)
        {
            byte(op::kEmptyList);
            maybeMemoize(n);
            batches(v.items, op::kAppend, op::kAppends, depth);
        }
        else if constexpr (std::is_same_v<T, Set>)
        {
            byte(op::kEmptySet);
            maybeMemoize(n);
            batches(v.items, 0, op::kAddItems, depth);
        }
        else if constexpr (std::is_same_v<T, Dict>)
        {
            byte(op::kEmptyDict);
            maybeMemoize(n);
            pairBatches(v.items, depth);
        }
        else if constexpr (std::is_same_v<T, Object>)
        {
            emitObject(n, v, depth);
        }
    }

    void emitObject(Node const* n, Object const& v, std::size_t depth)
    {
        if (v.args == nullptr || !v.args->is<Tuple>() || v.callable == nullptr)
        {
            throw PickleError(Code::kUnsupportedGraph, "object without callable or tuple args");
        }
        sealed(n,
            [&]
            {
                emit(v.callable, depth + 1);
                emit(v.args, depth + 1);
                switch (v.op)
                {
                case ObjectOp::kReduce: byte(op::kReduce); break;
                case ObjectOp::kNewObj: byte(op::kNewObj); break;
                case ObjectOp::kNewObjEx:
                {
                    if (v.kwargs == nullptr || !v.kwargs->is<Dict>())
                    {
                        throw PickleError(Code::kUnsupportedGraph, "NEWOBJ_EX object without dict kwargs");
                    }
                    emit(v.kwargs, depth + 1);
                    byte(op::kNewObjEx);
                    break;
                }
                }
            });
        maybeMemoize(n);
        batches(v.appended, op::kAppend, op::kAppends, depth);
        pairBatches(v.setItems, depth);
        if (v.state != nullptr)
        {
            emit(v.state, depth + 1);
            byte(op::kBuild);
        }
    }

    EncodeOptions const& mOptions;
    std::string mOut;
    std::unordered_map<Node const*, std::size_t> mRefs;
    std::unordered_map<Node const*, std::size_t> mMemo;
    std::unordered_set<Node const*> mSealed;
};

} // namespace

std::string encode(Node const* root, EncodeOptions const& options)
{
    if (root == nullptr)
    {
        throw PickleError(Code::kUnsupportedGraph, "null root");
    }
    if (root->is<None>() && !options.allowNoneRoot)
    {
        throw PickleError(Code::kUnsupportedGraph, "refusing to encode a None root (rank0 shutdown sentinel)");
    }
    Writer w(root, options);
    return w.run(root);
}

} // namespace tensorrt_llm::oehost::pkl
