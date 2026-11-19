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

//! A scripted rank0 for the Generate tests: FakeRank0 binds the request entry and streams LlmResponse batches back
//! on lane 1 (HMAC + pickle as executor/ipc.py); fakeEncoder() builds the GenerationRequest stand-ins it reads.

#include "responseTreeUtils.h"

#include "tensorrt_llm/openengine_host/attach.h"
#include "tensorrt_llm/openengine_host/generateReactor.h"
#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/pickle/encoder.h"

#include "openengine/v1/generation.pb.h"

#include <zmq.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace tensorrt_llm::oehost::test
{

namespace oe = openengine::v1;

inline constexpr char const* kRequestModule = "tensorrt_llm.executor.request";

//! What the fake engine does with a request (GenerationRequest state "mode").
enum class Mode : std::int64_t
{
    kNormal = 0,       //!< One response per tick, tokensPerStep tokens each; final LENGTH after max_tokens.
    kError = 1,        //!< One ErrorResponse(RequestError("boom")).
    kIgnoreCancel = 2, //!< Streams like kNormal but never answers a CancellingRequest.
};

//! rank0 stand-in: PULL on the request entry, PUSH to lane 1, HMAC + pickle like executor/ipc.py.
class FakeRank0
{
public:
    FakeRank0(AttachConfig const& attach, std::chrono::microseconds tick)
        : mFrame(attach.hmacKey)
        , mTick(tick)
        , mContext(1)
        , mPull(mContext, zmq::socket_type::pull)
        , mPush(mContext, zmq::socket_type::push)
    {
        mPull.set(zmq::sockopt::linger, 0);
        mPush.set(zmq::sockopt::linger, 0);
        mPull.bind(attach.requestAddr);
        mPush.connect(attach.resultAddrs.at(1));
        mThread = std::thread([this] { loop(); });
    }

    ~FakeRank0()
    {
        mStop.store(true);
        mThread.join();
    }

    void sendSentinel()
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mSentinel = true;
    }

    std::set<std::uint64_t> cancels() const
    {
        std::lock_guard<std::mutex> lock(mMutex);
        return mCancels;
    }

    std::uint64_t requests() const
    {
        return mRequests.load();
    }

    std::uint64_t itemsSent() const
    {
        return mItems.load();
    }

    std::uint64_t badFrames() const
    {
        return mBadFrames.load();
    }

private:
    struct Active
    {
        std::int64_t remaining = 0;
        std::int64_t next = 0;
        std::int64_t perStep = 1;
        Mode mode = Mode::kNormal;
        bool cancelled = false;
    };

    void receive()
    {
        zmq::message_t msg;
        while (mPull.recv(msg, zmq::recv_flags::dontwait))
        {
            auto const opened = mFrame.open(std::string_view(static_cast<char const*>(msg.data()), msg.size()));
            if (opened.status != HmacFrame::Status::kOk)
            {
                mBadFrames.fetch_add(1);
                continue;
            }
            auto const doc = pkl::Decoder().decode(opened.payload);
            auto const* root = doc.getRoot();
            auto const& cls = root->as<pkl::Object>().callable->as<pkl::Global>();
            auto const* state = root->as<pkl::Object>().state;
            auto const cid = *pkl::dictGet(state, "id")->as<pkl::Int>().toUint64();
            std::lock_guard<std::mutex> lock(mMutex);
            if (cls.module == kRequestModule && cls.name == "CancellingRequest")
            {
                mCancels.insert(cid);
                if (auto it = mActive.find(cid); it != mActive.end() && it->second.mode != Mode::kIgnoreCancel)
                {
                    it->second.cancelled = true;
                }
                continue;
            }
            mRequests.fetch_add(1);
            Active a;
            a.remaining = *pkl::dictGet(state, "max_tokens")->as<pkl::Int>().toInt64();
            a.next = *pkl::dictGet(state, "base")->as<pkl::Int>().toInt64();
            a.perStep = *pkl::dictGet(state, "per_step")->as<pkl::Int>().toInt64();
            a.mode = static_cast<Mode>(*pkl::dictGet(state, "mode")->as<pkl::Int>().toInt64());
            mActive[cid] = a;
        }
    }

    void send(pkl::Document& d, std::vector<pkl::Node*> items)
    {
        if (items.empty())
        {
            return;
        }
        mItems.fetch_add(items.size());
        d.setRoot(d.makeList(std::move(items)));
        auto const frame = mFrame.seal(pkl::encode(d.getRoot()));
        mPush.send(zmq::buffer(frame), zmq::send_flags::none);
    }

    void step()
    {
        pkl::Document d;
        std::vector<pkl::Node*> items;
        bool sentinel = false;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            sentinel = mSentinel;
            mSentinel = false;
            for (auto it = mActive.begin(); it != mActive.end();)
            {
                auto const cid = it->first;
                auto& a = it->second;
                if (a.mode == Mode::kError)
                {
                    items.push_back(errorResponse(d, cid, requestError(d, "boom")));
                    it = mActive.erase(it);
                    continue;
                }
                if (a.cancelled)
                {
                    items.push_back(stepResponse(d, cid, {}, true, FinishReason::kCancelled));
                    it = mActive.erase(it);
                    continue;
                }
                std::vector<std::int32_t> tokens;
                for (std::int64_t i = 0; i < a.perStep && a.remaining > 0; ++i, --a.remaining)
                {
                    tokens.push_back(static_cast<std::int32_t>(a.next++));
                }
                bool const done = a.remaining == 0;
                items.push_back(
                    stepResponse(d, cid, tokens, done, done ? FinishReason::kLength : FinishReason::kNotFinished, 3));
                it = done ? mActive.erase(it) : std::next(it);
            }
        }
        send(d, std::move(items));
        if (sentinel)
        {
            pkl::Document s;
            s.setRoot(s.makeList({s.makeNone()}));
            auto const frame = mFrame.seal(pkl::encode(s.getRoot(), pkl::EncodeOptions{true}));
            mPush.send(zmq::buffer(frame), zmq::send_flags::none);
        }
    }

    void loop()
    {
        while (!mStop.load())
        {
            receive();
            step();
            std::this_thread::sleep_for(mTick);
        }
    }

    HmacFrame mFrame;
    std::chrono::microseconds mTick;
    zmq::context_t mContext;
    zmq::socket_t mPull;
    zmq::socket_t mPush;
    mutable std::mutex mMutex;
    std::map<std::uint64_t, Active> mActive;
    std::set<std::uint64_t> mCancels;
    bool mSentinel = false;
    std::atomic<std::uint64_t> mRequests{0};
    std::atomic<std::uint64_t> mItems{0};
    std::atomic<std::uint64_t> mBadFrames{0};
    std::atomic<bool> mStop{false};
    std::thread mThread;
};

//! Test request knobs ride in GenerateRequest fields the encoder reads: max_tokens, token_ids[0] = first output
//! token, min_tokens = tokens per step, top_k = Mode.
inline oe::GenerateRequest makeRequest(
    std::string id, std::uint32_t maxTokens, std::uint32_t base, Mode mode = Mode::kNormal, std::uint32_t perStep = 1)
{
    oe::GenerateRequest r;
    r.set_request_id(std::move(id));
    r.mutable_token_ids()->add_ids(base);
    r.mutable_token_ids()->add_ids(1);
    r.mutable_stopping()->set_max_tokens(maxTokens);
    r.mutable_stopping()->set_min_tokens(perStep);
    r.mutable_sampling()->set_top_k(static_cast<std::int32_t>(mode));
    return r;
}

inline RequestEncoder fakeEncoder()
{
    RequestEncoder e;
    e.build = [](oe::GenerateRequest const& req, std::uint64_t clientId, RequestMetadata const& /*metadata*/)
    {
        if (req.request_id().rfind("reject", 0) == 0)
        {
            return EngineRequest{grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "rejected by the builder"), {}, {}};
        }
        FormatParams params;
        params.promptTokens = static_cast<std::uint32_t>(req.token_ids().ids_size());
        params.endId = 2;
        pkl::Document d;
        auto* state = d.makeDict({{d.makeStr("id"), d.makeInt(pkl::Int::fromUint64(clientId))},
            {d.makeStr("max_tokens"), d.makeInt(req.stopping().max_tokens())},
            {d.makeStr("base"), d.makeInt(req.token_ids().ids(0))},
            {d.makeStr("per_step"), d.makeInt(std::max<std::uint32_t>(1, req.stopping().min_tokens()))},
            {d.makeStr("mode"), d.makeInt(req.sampling().top_k())}});
        return EngineRequest{
            grpc::Status::OK, pkl::encode(newObj(d, kRequestModule, "GenerationRequest", state)), std::move(params)};
    };
    e.buildCancel = [](std::uint64_t clientId)
    {
        pkl::Document d;
        return pkl::encode(cancellingRequest(d, clientId));
    };
    return e;
}

} // namespace tensorrt_llm::oehost::test
