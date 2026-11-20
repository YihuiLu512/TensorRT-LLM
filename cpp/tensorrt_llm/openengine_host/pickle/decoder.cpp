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

#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/pickle/opcodes.h"
#include "tensorrt_llm/openengine_host/pickle/treeWalk.h"

#include <algorithm>
#include <cstring>

namespace tensorrt_llm::oehost::pkl
{

namespace
{

using Code = PickleError::Code;

//! True when bytes is UTF-8 as CPython's "surrogatepass" decoder accepts it (surrogate code points allowed;
//! overlong forms and code points above U+10FFFF rejected).
bool isUtf8SurrogatePass(std::string_view bytes)
{
    std::size_t i = 0;
    auto const cont = [&](std::size_t k) { return (static_cast<unsigned char>(bytes[k]) & 0xc0U) == 0x80U; };
    while (i < bytes.size())
    {
        auto const b0 = static_cast<unsigned char>(bytes[i]);
        if (b0 < 0x80U)
        {
            ++i;
            continue;
        }
        std::size_t n = 0;
        std::uint32_t cp = 0;
        std::uint32_t minCp = 0;
        if ((b0 & 0xe0U) == 0xc0U)
        {
            n = 2;
            cp = b0 & 0x1fU;
            minCp = 0x80U;
        }
        else if ((b0 & 0xf0U) == 0xe0U)
        {
            n = 3;
            cp = b0 & 0x0fU;
            minCp = 0x800U;
        }
        else if ((b0 & 0xf8U) == 0xf0U)
        {
            n = 4;
            cp = b0 & 0x07U;
            minCp = 0x10000U;
        }
        else
        {
            return false;
        }
        if (i + n > bytes.size())
        {
            return false;
        }
        for (std::size_t k = 1; k < n; ++k)
        {
            if (!cont(i + k))
            {
                return false;
            }
            cp = (cp << 6U) | (static_cast<unsigned char>(bytes[i + k]) & 0x3fU);
        }
        constexpr std::uint32_t kMaxCodePoint = 0x10ffffU;
        if (cp < minCp || cp > kMaxCodePoint)
        {
            return false;
        }
        i += n;
    }
    return true;
}

class Machine
{
public:
    Machine(std::string_view data, DecodeLimits const& limits)
        : mData(data)
        , mLimits(limits)
    {
    }

    Document run(DecodeStats* stats);

private:
    [[noreturn]] void fail(Code code, std::string const& what) const
    {
        throw PickleError(code, what, mOpStart);
    }

    std::string_view take(std::size_t n)
    {
        if (n > mData.size() - mPos)
        {
            fail(Code::kTruncated, "argument runs past the end of the stream");
        }
        auto s = mData.substr(mPos, n);
        mPos += n;
        return s;
    }

    std::uint64_t takeUnsignedLE(std::size_t n)
    {
        auto const s = take(n);
        std::uint64_t v = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            v |= std::uint64_t{static_cast<unsigned char>(s[i])} << (8U * i);
        }
        return v;
    }

    std::string_view takeLine()
    {
        auto const nl = mData.find('\n', mPos);
        if (nl == std::string_view::npos)
        {
            fail(Code::kTruncated, "GLOBAL argument without newline");
        }
        auto s = mData.substr(mPos, nl - mPos);
        mPos = nl + 1;
        return s;
    }

    void countNode()
    {
        if (mNodes >= mLimits.maxNodes)
        {
            fail(Code::kLimitExceeded, "more than maxNodes nodes");
        }
        ++mNodes;
    }

    Node* newNode(Node::Value v)
    {
        countNode();
        return mDoc.make(std::move(v));
    }

    //! None, True and False are immutable: one node each per Document, shared by every occurrence (each occurrence
    //! still counts against maxNodes).
    Node* sharedScalar(Node*& slot, Node::Value v)
    {
        countNode();
        if (slot == nullptr)
        {
            slot = mDoc.make(std::move(v));
        }
        return slot;
    }

    std::size_t fence() const
    {
        return mMarks.empty() ? 0 : mMarks.back();
    }

    void push(Node* n)
    {
        mStack.push_back(n);
    }

    Node* pop()
    {
        if (mStack.size() <= fence())
        {
            fail(Code::kMalformed, "stack underflow");
        }
        Node* n = mStack.back();
        mStack.pop_back();
        return n;
    }

    Node* top()
    {
        if (mStack.size() <= fence())
        {
            fail(Code::kMalformed, "stack underflow");
        }
        return mStack.back();
    }

    std::vector<Node*> popMark()
    {
        if (mMarks.empty())
        {
            fail(Code::kMalformed, "no MARK on the stack");
        }
        std::size_t const m = mMarks.back();
        mMarks.pop_back();
        std::vector<Node*> items(mStack.begin() + static_cast<std::ptrdiff_t>(m), mStack.end());
        mStack.resize(m);
        return items;
    }

    std::vector<std::pair<Node*, Node*>> toPairs(std::vector<Node*> const& items)
    {
        if (items.size() % 2 != 0)
        {
            fail(Code::kMalformed, "odd number of items for a dict");
        }
        std::vector<std::pair<Node*, Node*>> pairs;
        pairs.reserve(items.size() / 2);
        for (std::size_t i = 0; i < items.size(); i += 2)
        {
            pairs.emplace_back(items[i], items[i + 1]);
        }
        return pairs;
    }

    void memoPut(std::uint64_t index, Node* n)
    {
        if (index >= mLimits.maxMemo)
        {
            fail(Code::kLimitExceeded, "memo index at or above maxMemo");
        }
        if (index >= mMemo.size())
        {
            mMemo.resize(index + 1, nullptr);
        }
        if (mMemo[index] == nullptr)
        {
            ++mMemoCount;
        }
        mMemo[index] = n;
    }

    Node* memoGet(std::uint64_t index)
    {
        if (index >= mMemo.size() || mMemo[index] == nullptr)
        {
            fail(Code::kMalformed, "memo index " + std::to_string(index) + " not set");
        }
        return mMemo[index];
    }

    Node* stringNode(std::size_t n, bool unicode);
    void step(std::uint8_t op);
    std::size_t depthOf(Node* root);

    std::string_view mData;
    DecodeLimits const& mLimits;
    std::size_t mPos = 0;
    std::size_t mOpStart = 0;
    int mProtocol = 0;
    std::size_t mOpcodes = 0;
    bool mStopped = false;
    Document mDoc;
    std::vector<Node*> mStack;
    std::vector<std::size_t> mMarks;
    std::vector<Node*> mMemo;
    std::size_t mMemoCount = 0;
    std::size_t mNodes = 0; //!< Values created, shared scalars included (what maxNodes bounds).
    Node* mNone = nullptr;
    Node* mTrue = nullptr;
    Node* mFalse = nullptr;
};

Node* Machine::stringNode(std::size_t n, bool unicode)
{
    auto const s = take(n);
    if (unicode)
    {
        if (!isUtf8SurrogatePass(s))
        {
            fail(Code::kMalformed, "str argument is not UTF-8");
        }
        return newNode(Str{std::string(s)});
    }
    return newNode(Bytes{std::string(s)});
}

void Machine::step(std::uint8_t opcode)
{
    namespace op = detail::op;
    constexpr std::size_t k1 = 1;
    constexpr std::size_t k2 = 2;
    constexpr std::size_t k4 = 4;
    constexpr std::size_t k8 = 8;
    switch (opcode)
    {
    case op::kProto:
    {
        auto const v = static_cast<int>(takeUnsignedLE(k1));
        constexpr int kMinProtocol = 2;
        constexpr int kMaxProtocol = 5;
        if (v < kMinProtocol || v > kMaxProtocol)
        {
            fail(Code::kUnsupportedOpcode, "protocol " + std::to_string(v) + " outside 2..5");
        }
        mProtocol = v;
        break;
    }
    case op::kFrame:
    {
        auto const len = takeUnsignedLE(k8);
        if (len > mData.size() - mPos)
        {
            fail(Code::kTruncated, "FRAME longer than the rest of the stream");
        }
        break;
    }
    case op::kStop:
    {
        if (mStack.size() != 1 || !mMarks.empty())
        {
            fail(Code::kMalformed, "STOP needs exactly one value and no open MARK");
        }
        mStopped = true;
        break;
    }
    case op::kMark: mMarks.push_back(mStack.size()); break;
    case op::kPop:
    {
        if (!mMarks.empty() && mMarks.back() == mStack.size())
        {
            mMarks.pop_back();
        }
        else
        {
            (void) pop();
        }
        break;
    }
    case op::kPopMark: (void) popMark(); break;
    case op::kDup: push(top()); break;
    case op::kNone: push(sharedScalar(mNone, None{})); break;
    case op::kNewTrue: push(sharedScalar(mTrue, true)); break;
    case op::kNewFalse: push(sharedScalar(mFalse, false)); break;
    case op::kBinInt:
        push(newNode(Int::fromInt64(static_cast<std::int32_t>(static_cast<std::uint32_t>(takeUnsignedLE(k4))))));
        break;
    case op::kBinInt1: push(newNode(Int::fromInt64(static_cast<std::int64_t>(takeUnsignedLE(k1))))); break;
    case op::kBinInt2: push(newNode(Int::fromInt64(static_cast<std::int64_t>(takeUnsignedLE(k2))))); break;
    case op::kLong1: push(newNode(Int::fromTwosComplement(take(takeUnsignedLE(k1))))); break;
    case op::kLong4:
    {
        auto const n = static_cast<std::int32_t>(static_cast<std::uint32_t>(takeUnsignedLE(k4)));
        if (n < 0)
        {
            fail(Code::kMalformed, "LONG4 with negative length");
        }
        push(newNode(Int::fromTwosComplement(take(static_cast<std::size_t>(n)))));
        break;
    }
    case op::kBinFloat:
    {
        auto const s = take(k8);
        std::uint64_t bits = 0;
        for (char const c : s)
        {
            bits = (bits << 8U) | static_cast<unsigned char>(c);
        }
        double d = 0;
        std::memcpy(&d, &bits, sizeof(d));
        push(newNode(d));
        break;
    }
    case op::kShortBinUnicode: push(stringNode(takeUnsignedLE(k1), true)); break;
    case op::kBinUnicode: push(stringNode(takeUnsignedLE(k4), true)); break;
    case op::kBinUnicode8: push(stringNode(takeUnsignedLE(k8), true)); break;
    case op::kShortBinBytes: push(stringNode(takeUnsignedLE(k1), false)); break;
    case op::kBinBytes: push(stringNode(takeUnsignedLE(k4), false)); break;
    case op::kBinBytes8: push(stringNode(takeUnsignedLE(k8), false)); break;
    case op::kByteArray8: push(newNode(ByteArray{std::string(take(takeUnsignedLE(k8)))})); break;
    case op::kEmptyTuple: push(newNode(Tuple{})); break;
    case op::kTuple1:
    case op::kTuple2:
    case op::kTuple3:
    {
        std::size_t const n = opcode - op::kTuple1 + 1;
        std::vector<Node*> items(n);
        for (std::size_t i = n; i > 0; --i)
        {
            items[i - 1] = pop();
        }
        push(newNode(Tuple{std::move(items)}));
        break;
    }
    case op::kTuple: push(newNode(Tuple{popMark()})); break;
    case op::kEmptyList: push(newNode(List{})); break;
    case op::kList: push(newNode(List{popMark()})); break;
    case op::kEmptyDict: push(newNode(Dict{})); break;
    case op::kDict: push(newNode(Dict{toPairs(popMark())})); break;
    case op::kEmptySet: push(newNode(Set{})); break;
    case op::kFrozenSet: push(newNode(FrozenSet{popMark()})); break;
    case op::kAppend:
    {
        Node* const v = pop();
        Node* const target = top();
        if (auto* l = std::get_if<List>(&target->value))
        {
            l->items.push_back(v);
        }
        else if (auto* o = std::get_if<Object>(&target->value))
        {
            o->appended.push_back(v);
        }
        else
        {
            fail(Code::kMalformed, std::string("APPEND to ") + toString(target->kind()));
        }
        break;
    }
    case op::kAppends:
    {
        auto items = popMark();
        Node* const target = top();
        if (auto* l = std::get_if<List>(&target->value))
        {
            l->items.insert(l->items.end(), items.begin(), items.end());
        }
        else if (auto* o = std::get_if<Object>(&target->value))
        {
            o->appended.insert(o->appended.end(), items.begin(), items.end());
        }
        else
        {
            fail(Code::kMalformed, std::string("APPENDS to ") + toString(target->kind()));
        }
        break;
    }
    case op::kSetItem:
    case op::kSetItems:
    {
        std::vector<std::pair<Node*, Node*>> pairs;
        if (opcode == op::kSetItem)
        {
            Node* const v = pop();
            Node* const k = pop();
            pairs.emplace_back(k, v);
        }
        else
        {
            pairs = toPairs(popMark());
        }
        Node* const target = top();
        if (auto* d = std::get_if<Dict>(&target->value))
        {
            d->items.insert(d->items.end(), pairs.begin(), pairs.end());
        }
        else if (auto* o = std::get_if<Object>(&target->value))
        {
            o->setItems.insert(o->setItems.end(), pairs.begin(), pairs.end());
        }
        else
        {
            fail(Code::kMalformed, std::string("SETITEM(S) on ") + toString(target->kind()));
        }
        break;
    }
    case op::kAddItems:
    {
        auto items = popMark();
        Node* const target = top();
        auto* s = std::get_if<Set>(&target->value);
        if (s == nullptr)
        {
            fail(Code::kMalformed, std::string("ADDITEMS on ") + toString(target->kind()));
        }
        s->items.insert(s->items.end(), items.begin(), items.end());
        break;
    }
    case op::kGlobal:
    {
        auto const module = takeLine();
        auto const name = takeLine();
        if (!isUtf8SurrogatePass(module) || !isUtf8SurrogatePass(name))
        {
            fail(Code::kMalformed, "GLOBAL names are not UTF-8");
        }
        push(newNode(Global{std::string(module), std::string(name)}));
        break;
    }
    case op::kStackGlobal:
    {
        Node* const name = pop();
        Node* const module = pop();
        if (!name->is<Str>() || !module->is<Str>())
        {
            fail(Code::kMalformed, "STACK_GLOBAL needs two str");
        }
        push(newNode(Global{module->as<Str>().utf8, name->as<Str>().utf8}));
        break;
    }
    case op::kReduce:
    {
        Node* const args = pop();
        Node* const callable = pop();
        if (!args->is<Tuple>())
        {
            fail(Code::kMalformed, "REDUCE arguments are not a tuple");
        }
        push(newNode(Object{.op = ObjectOp::kReduce, .callable = callable, .args = args}));
        break;
    }
    case op::kNewObj:
    {
        Node* const args = pop();
        Node* const cls = pop();
        if (!args->is<Tuple>())
        {
            fail(Code::kMalformed, "NEWOBJ arguments are not a tuple");
        }
        push(newNode(Object{.op = ObjectOp::kNewObj, .callable = cls, .args = args}));
        break;
    }
    case op::kNewObjEx:
    {
        Node* const kwargs = pop();
        Node* const args = pop();
        Node* const cls = pop();
        if (!args->is<Tuple>() || !kwargs->is<Dict>())
        {
            fail(Code::kMalformed, "NEWOBJ_EX needs a tuple and a dict");
        }
        push(newNode(Object{.op = ObjectOp::kNewObjEx, .callable = cls, .args = args, .kwargs = kwargs}));
        break;
    }
    case op::kBuild:
    {
        Node* const state = pop();
        Node* const target = top();
        auto* o = std::get_if<Object>(&target->value);
        if (o == nullptr)
        {
            fail(Code::kMalformed, std::string("BUILD on ") + toString(target->kind()));
        }
        if (o->state != nullptr)
        {
            fail(Code::kMalformed, "second BUILD on one object");
        }
        o->state = state;
        break;
    }
    case op::kMemoize: memoPut(mMemoCount, top()); break;
    case op::kBinPut: memoPut(takeUnsignedLE(k1), top()); break;
    case op::kLongBinPut: memoPut(takeUnsignedLE(k4), top()); break;
    case op::kBinGet: push(memoGet(takeUnsignedLE(k1))); break;
    case op::kLongBinGet: push(memoGet(takeUnsignedLE(k4))); break;
    default:
    {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string name = "0x";
        name.push_back(kHex[opcode >> 4U]);
        name.push_back(kHex[opcode & 0x0fU]);
        fail(Code::kUnsupportedOpcode, "opcode " + name);
    }
    }
}

std::size_t Machine::depthOf(Node* root)
{
    // Per-node state indexed by Node::index (every node here belongs to mDoc): height 0 = not computed yet.
    std::vector<std::size_t> height(mDoc.size(), 0);
    std::vector<char> onPath(mDoc.size(), 0);
    std::vector<std::pair<Node*, bool>> work{{root, false}};
    while (!work.empty())
    {
        auto [n, expanded] = work.back();
        work.pop_back();
        if (!expanded)
        {
            if (height[n->index] != 0 || onPath[n->index] != 0)
            {
                continue;
            }
            onPath[n->index] = 1;
            work.emplace_back(n, true);
            detail::forEachChildSlot(*n,
                [&](Node*& c)
                {
                    if (c != nullptr && height[c->index] == 0 && onPath[c->index] == 0)
                    {
                        work.emplace_back(c, false);
                    }
                });
            continue;
        }
        std::size_t h = 1;
        detail::forEachChildSlot(*n,
            [&](Node*& c)
            {
                if (c != nullptr && height[c->index] != 0)
                {
                    h = std::max(h, height[c->index] + 1);
                }
            });
        onPath[n->index] = 0;
        height[n->index] = h;
        if (h > mLimits.maxDepth)
        {
            throw PickleError(Code::kLimitExceeded, "tree deeper than maxDepth (" + std::to_string(h) + ")");
        }
    }
    return height[root->index];
}

Document Machine::run(DecodeStats* stats)
{
    if (mData.size() > mLimits.maxInputBytes)
    {
        throw PickleError(Code::kLimitExceeded, "stream larger than maxInputBytes", 0);
    }
    while (!mStopped)
    {
        if (mPos >= mData.size())
        {
            mOpStart = mPos;
            fail(Code::kTruncated, "stream ended before STOP");
        }
        mOpStart = mPos;
        auto const opcode = static_cast<std::uint8_t>(mData[mPos++]);
        ++mOpcodes;
        step(opcode);
    }
    if (mPos != mData.size())
    {
        throw PickleError(Code::kMalformed, "trailing bytes after STOP", mPos);
    }
    Node* const root = mStack.back();
    std::size_t const depth = depthOf(root);
    mDoc.setRoot(root);
    if (stats != nullptr)
    {
        *stats = DecodeStats{
            .protocol = mProtocol, .nodes = mNodes, .memoSize = mMemo.size(), .depth = depth, .opcodes = mOpcodes};
    }
    return std::move(mDoc);
}

} // namespace

Decoder::Decoder(DecodeLimits limits)
    : mLimits(limits)
{
}

Document Decoder::decode(std::string_view data, DecodeStats* stats) const
{
    Machine m(data, mLimits);
    return m.run(stats);
}

DecodeLimits const& Decoder::getLimits() const noexcept
{
    return mLimits;
}

} // namespace tensorrt_llm::oehost::pkl
