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

//! ZeroMQ link to rank0: a PUSH socket connected to the request entry (thread d1-ipc-send) and this frontend's
//! result lane, a PULL socket it binds (thread d1-ipc-recv). Each socket is used only by its own thread.

#include "tensorrt_llm/openengine_host/attach.h"
#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/pickle/ast.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <zmq.hpp>

namespace tensorrt_llm::oehost
{

struct IpcCounters
{
    std::atomic<std::uint64_t> requestsSubmitted{0}; //!< Frames handed to d1-ipc-send.
    std::atomic<std::uint64_t> requestsRefused{0};   //!< Payloads refused by submit() (None sentinel, oversize).
    std::atomic<std::uint64_t> framesSent{0};
    std::atomic<std::uint64_t> framesReceived{0};
    std::atomic<std::uint64_t> badHmac{0};
    std::atomic<std::uint64_t> decodeErrors{0};
    std::atomic<std::uint64_t> sentinels{0};
};

class IpcChannel
{
public:
    //! Called on d1-ipc-recv with every authenticated, decoded result frame except the shutdown sentinel.
    using BatchHandler = std::function<void(pkl::Document&&)>;
    //! Called on d1-ipc-recv when rank0 sends the lane shutdown sentinel [None].
    using SentinelHandler = std::function<void()>;

    //! verifyBeforeSend: submit() decodes every payload with pkl::Decoder first and refuses what does not decode or
    //! decodes to None (rank0 stops the whole engine on an undecodable frame or on None).
    IpcChannel(AttachConfig config, BatchHandler onBatch, SentinelHandler onSentinel, bool verifyBeforeSend = true);
    IpcChannel(IpcChannel const&) = delete;
    IpcChannel& operator=(IpcChannel const&) = delete;
    ~IpcChannel();

    //! Starts both threads; returns once the PUSH socket is connected and the result lane is bound.
    //! Throws std::runtime_error naming the endpoint when either fails.
    void start();

    //! Stops both threads; queued, unsent requests are dropped. Idempotent.
    void stop();

    //! Signs a pickled request (GenerationRequest / CancellingRequest bytes) and queues it for rank0. Returns false
    //! (and counts requestsRefused) for an empty or oversized payload, and with verifyBeforeSend for a payload that
    //! does not decode or decodes to None. Thread-safe.
    bool submit(std::string pickle);

    [[nodiscard]] IpcCounters const& getCounters() const noexcept;

private:
    void sendLoop(std::shared_ptr<std::promise<void>> ready);
    void recvLoop(std::shared_ptr<std::promise<void>> ready);

    AttachConfig mConfig;
    HmacFrame mFrame;
    BatchHandler mOnBatch;
    SentinelHandler mOnSentinel;
    bool mVerifyBeforeSend;
    zmq::context_t mContext;
    std::atomic<bool> mStopping{false};
    std::mutex mQueueMutex;
    std::condition_variable mQueueCv;
    std::deque<std::string> mQueue;
    std::thread mSendThread;
    std::thread mRecvThread;
    IpcCounters mCounters;
};

} // namespace tensorrt_llm::oehost
