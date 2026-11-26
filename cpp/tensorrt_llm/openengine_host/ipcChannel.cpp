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

#include "tensorrt_llm/openengine_host/ipcChannel.h"

#include "tensorrt_llm/openengine_host/diag.h"
#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/segTime.h"

#include <chrono>
#include <stdexcept>

namespace tensorrt_llm::oehost
{

namespace
{

constexpr int kLingerMs = 1000;
//! How long one send to rank0 may block before d1-ipc-send looks at stop() again (a full pipe: rank0 not reading).
constexpr int kSendRetryMs = 100;
constexpr std::chrono::milliseconds kPollInterval{100};
constexpr std::uint64_t kLogEveryNth = 1000;

bool isSentinelBatch(pkl::Node const* root)
{
    if (!root->is<pkl::List>())
    {
        return false;
    }
    auto const& items = root->as<pkl::List>().items;
    return items.size() == 1 && items[0]->is<pkl::None>();
}

void countAndLog(std::atomic<std::uint64_t>& counter, char const* event, std::string const& detail)
{
    auto const n = counter.fetch_add(1) + 1;
    if (n == 1 || n % kLogEveryNth == 0)
    {
        logEvent(LogLevel::kWarning, event, {{"count", std::to_string(n)}, {"detail", detail}});
    }
}

} // namespace

IpcChannel::IpcChannel(AttachConfig config, BatchHandler onBatch, SentinelHandler onSentinel, bool verifyBeforeSend)
    : mConfig(std::move(config))
    , mFrame(mConfig.hmacKey)
    , mOnBatch(std::move(onBatch))
    , mOnSentinel(std::move(onSentinel))
    , mVerifyBeforeSend(verifyBeforeSend)
    , mContext(1)
{
}

IpcChannel::~IpcChannel()
{
    stop();
}

void IpcChannel::start()
{
    auto sendReady = std::make_shared<std::promise<void>>();
    auto recvReady = std::make_shared<std::promise<void>>();
    auto sendFuture = sendReady->get_future();
    auto recvFuture = recvReady->get_future();
    mSendThread = std::thread([this, sendReady] { sendLoop(sendReady); });
    mRecvThread = std::thread([this, recvReady] { recvLoop(recvReady); });
    try
    {
        sendFuture.get();
        recvFuture.get();
    }
    catch (...)
    {
        stop();
        throw;
    }
}

void IpcChannel::stop()
{
    mStopping.store(true);
    mQueueCv.notify_all();
    for (auto* t : {&mSendThread, &mRecvThread})
    {
        if (t->joinable())
        {
            t->join();
        }
    }
}

bool IpcChannel::submit(std::string pickle)
{
    bool ok = !pickle.empty() && pickle.size() <= mFrame.getMaxPayloadBytes();
    if (ok && mVerifyBeforeSend)
    {
        try
        {
            auto const doc = pkl::Decoder().decode(pickle);
            ok = !doc.getRoot()->is<pkl::None>();
        }
        catch (pkl::PickleError const& e)
        {
            logEvent(LogLevel::kError, "request_refused", {{"reason", e.what()}});
            ok = false;
        }
    }
    if (!ok)
    {
        mCounters.requestsRefused.fetch_add(1);
        return false;
    }
    std::string frame = mFrame.seal(pickle);
    {
        std::lock_guard<std::mutex> lock(mQueueMutex);
        mQueue.push_back(std::move(frame));
    }
    mCounters.requestsSubmitted.fetch_add(1);
    mQueueCv.notify_one();
    return true;
}

IpcCounters const& IpcChannel::getCounters() const noexcept
{
    return mCounters;
}

void IpcChannel::sendLoop(std::shared_ptr<std::promise<void>> ready)
{
    setCurrentThreadName("d1-ipc-send");
    zmq::socket_t push;
    try
    {
        push = zmq::socket_t(mContext, zmq::socket_type::push);
        push.set(zmq::sockopt::linger, kLingerMs);
        push.set(zmq::sockopt::sndtimeo, kSendRetryMs);
        push.connect(mConfig.requestAddr);
    }
    catch (zmq::error_t const& e)
    {
        ready->set_exception(
            std::make_exception_ptr(std::runtime_error("connect " + mConfig.requestAddr + ": " + e.what())));
        return;
    }
    ready->set_value();
    while (true)
    {
        std::string frame;
        {
            std::unique_lock<std::mutex> lock(mQueueMutex);
            mQueueCv.wait(lock, [this] { return mStopping.load() || !mQueue.empty(); });
            if (mStopping.load())
            {
                break;
            }
            frame = std::move(mQueue.front());
            mQueue.pop_front();
        }
        injectPoint(InjectSite::kSd); // one per frame handed to rank0 (a request or a cancellation)
        // A send blocks only while the pipe to rank0 is full; it then returns after kSendRetryMs and is retried until
        // it goes through or stop() is called, so stop() never waits on a rank0 that stopped reading.
        while (true)
        {
            try
            {
                if (push.send(zmq::buffer(frame), zmq::send_flags::none))
                {
                    mCounters.framesSent.fetch_add(1);
                    break;
                }
            }
            catch (zmq::error_t const& e)
            {
                logEvent(LogLevel::kError, "ipc_send_failed", {{"error", e.what()}});
                break;
            }
            if (mStopping.load())
            {
                logEvent(LogLevel::kWarning, "ipc_send_abandoned", {{"reason", "stopping while rank0 is not reading"}});
                break;
            }
        }
    }
}

void IpcChannel::recvLoop(std::shared_ptr<std::promise<void>> ready)
{
    setCurrentThreadName("d1-ipc-recv");
    zmq::socket_t pull;
    try
    {
        pull = zmq::socket_t(mContext, zmq::socket_type::pull);
        pull.set(zmq::sockopt::linger, 0);
        pull.bind(mConfig.resultAddr());
    }
    catch (zmq::error_t const& e)
    {
        ready->set_exception(
            std::make_exception_ptr(std::runtime_error("bind " + mConfig.resultAddr() + ": " + e.what())));
        return;
    }
    ready->set_value();
    pkl::Decoder const decoder;
    while (!mStopping.load())
    {
        {
            SegScope pollScope(Seg::kPoll);
            zmq::pollitem_t items[] = {{pull.handle(), 0, ZMQ_POLLIN, 0}};
            zmq::poll(items, 1, kPollInterval);
            if ((items[0].revents & ZMQ_POLLIN) == 0)
            {
                continue;
            }
        }
        SegScope frameScope(Seg::kFrame);
        zmq::message_t msg;
        {
            SegScope recvScope(Seg::kRecv);
            if (!pull.recv(msg, zmq::recv_flags::dontwait))
            {
                continue;
            }
        }
        mCounters.framesReceived.fetch_add(1);
        HmacFrame::Opened opened;
        {
            SegScope hmacScope(Seg::kHmac);
            opened = mFrame.open(std::string_view(static_cast<char const*>(msg.data()), msg.size()));
        }
        if (opened.status != HmacFrame::Status::kOk)
        {
            countAndLog(mCounters.badHmac, "ipc_frame_rejected", toString(opened.status));
            continue;
        }
        pkl::Document doc;
        try
        {
            SegScope pickleScope(Seg::kPickle);
            doc = decoder.decode(opened.payload);
        }
        catch (pkl::PickleError const& e)
        {
            countAndLog(mCounters.decodeErrors, "ipc_decode_error", e.what());
            continue;
        }
        if (isSentinelBatch(doc.getRoot()))
        {
            mCounters.sentinels.fetch_add(1);
            logEvent(LogLevel::kWarning, "engine_shutdown_sentinel", {{"lane", mConfig.resultAddr()}});
            if (mOnSentinel)
            {
                mOnSentinel();
            }
            continue;
        }
        if (mOnBatch)
        {
            SegScope batchScope(Seg::kOnBatch);
            mOnBatch(std::move(doc));
        }
    }
}

} // namespace tensorrt_llm::oehost
