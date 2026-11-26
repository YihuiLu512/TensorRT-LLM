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

//! The "trtllm" session fixture: what libtrtllm_oeh_adapter.so needs to start and stream, without an engine.
//!
//!  - A fake rank0 per session: binds the request entry (PULL) of a private ipc directory, verifies the HMAC of every
//!    frame the adapter sends, decodes GenerationRequest / CancellingRequest pickles as the S-ZR stub does
//!    (tools/szr), and streams real LlmResponse frames back on lane 1, assembled from the S-ZR response templates
//!    (capkit.szr_templates/1, pickled by the product's LlmRequest.create_response()): k tokens per tick, LENGTH at
//!    max_tokens, CANCELLED (no token) on the tick after a CancellingRequest. A death session sends the [None] lane
//!    sentinel after die_after_items responses and nothing after it.
//!  - The attach environment of a multi-frontend frontend (TLLM_EXECUTOR_ATTACH_INFO, TLLM_EXECUTOR_FRONTEND_ID=1),
//!    exported right before start().
//!  - A fake launcher behind oeh_host.call_unary (used when the adapter config names a launcher_endpoint):
//!    grpc.health.v1 Check answers SERVING (or NOT_SERVING); ValidateRequestBytes verifies the frame (HMAC with the
//!    session key, a GenerationRequest pickle with an int id) and answers VERDICT_EQUAL, or a configured verdict
//!    (negative control); other methods (forwarded Control calls) answer OK with an empty message.
//!
//! --fixture-config (JSON object): templates (path, required), tick_us (1000), tokens_per_step (1),
//! token_ids ([1000, 2000, 3000, 4000]), die_after_items (64), launcher ("verify" | "different" | "not_serving"),
//! launcher_async (false: done runs inside call_unary), ipc_root ("/tmp"), model (GenerateRequest.model of the
//! default request fields; default: the template bundle's template_request.model).

#include "adapterHarness.h"
#include "sessionFixture.h"

#include "szrFrame.h"

#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/pickle/ast.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/pickle/encoder.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <zmq.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace oeh::conformance
{
namespace
{

namespace szr = tensorrt_llm::oehost::szr;
namespace pkl = tensorrt_llm::oehost::pkl;
using tensorrt_llm::oehost::HmacFrame;

constexpr char const* kHealthCheck = "/grpc.health.v1.Health/Check";
constexpr char const* kValidate = "/trtllm.private.v1.CppHostSupport/ValidateRequestBytes";

std::string readFile(std::string const& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("cannot read " + path);
    }
    std::ostringstream os;
    os << in.rdbuf();
    return os.str();
}

std::string toHex(std::string const& raw)
{
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string s;
    for (unsigned char c : raw)
    {
        s.push_back(kDigits[c >> 4U]);
        s.push_back(kDigits[c & 0x0fU]);
    }
    return s;
}

void putVarint(std::string& out, std::uint64_t v)
{
    while (v >= 0x80)
    {
        out.push_back(static_cast<char>((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back(static_cast<char>(v));
}

void putString(std::string& out, std::uint32_t field, std::string const& value)
{
    putVarint(out, (static_cast<std::uint64_t>(field) << 3) | 2);
    putVarint(out, value.size());
    out += value;
}

//! The length-delimited field of a serialized message (last occurrence), or nullopt; nullopt also when malformed.
std::optional<std::string> lenField(std::string_view msg, std::uint32_t field)
{
    std::optional<std::string> found;
    std::size_t i = 0;
    auto varint = [&](std::uint64_t& v)
    {
        v = 0;
        for (int shift = 0; shift < 64 && i < msg.size(); shift += 7)
        {
            auto const b = static_cast<unsigned char>(msg[i++]);
            v |= static_cast<std::uint64_t>(b & 0x7f) << shift;
            if ((b & 0x80) == 0)
            {
                return true;
            }
        }
        return false;
    };
    while (i < msg.size())
    {
        std::uint64_t tag = 0;
        std::uint64_t v = 0;
        if (!varint(tag))
        {
            return std::nullopt;
        }
        switch (tag & 7)
        {
        case 0:
            if (!varint(v))
            {
                return std::nullopt;
            }
            break;
        case 1: i += 8; break;
        case 5: i += 4; break;
        case 2:
            if (!varint(v) || v > msg.size() - i)
            {
                return std::nullopt;
            }
            if ((tag >> 3) == field)
            {
                found = std::string(msg.substr(i, v));
            }
            i += v;
            break;
        default: return std::nullopt;
        }
    }
    if (i > msg.size())
    {
        return std::nullopt;
    }
    return found;
}

struct Config
{
    std::string templatesPath;
    std::chrono::microseconds tick{1000};
    int tokensPerStep = 1;
    std::vector<std::int32_t> tokenIds{1000, 2000, 3000, 4000};
    std::uint64_t dieAfterItems = 64;
    std::string launcher = "verify";
    bool launcherAsync = false;
    std::string ipcRoot = "/tmp";
    std::string model;

    static Config parse(std::string const& text)
    {
        Config c;
        auto const j = nlohmann::json::parse(text.empty() ? std::string("{}") : text);
        if (!j.is_object())
        {
            throw std::invalid_argument("the trtllm fixture config must be a JSON object");
        }
        for (auto const& [k, v] : j.items())
        {
            if (k == "templates")
                c.templatesPath = v.get<std::string>();
            else if (k == "tick_us")
                c.tick = std::chrono::microseconds(v.get<std::int64_t>());
            else if (k == "tokens_per_step")
                c.tokensPerStep = v.get<int>();
            else if (k == "token_ids")
                c.tokenIds = v.get<std::vector<std::int32_t>>();
            else if (k == "die_after_items")
                c.dieAfterItems = v.get<std::uint64_t>();
            else if (k == "launcher")
                c.launcher = v.get<std::string>();
            else if (k == "launcher_async")
                c.launcherAsync = v.get<bool>();
            else if (k == "ipc_root")
                c.ipcRoot = v.get<std::string>();
            else if (k == "model")
                c.model = v.get<std::string>();
            else
                throw std::invalid_argument("unknown trtllm fixture config key '" + k + "'");
        }
        if (c.templatesPath.empty())
        {
            throw std::invalid_argument("the trtllm fixture needs \"templates\" (capkit.szr_templates/1 JSON)");
        }
        if (c.launcher != "verify" && c.launcher != "different" && c.launcher != "not_serving")
        {
            throw std::invalid_argument("launcher must be verify, different or not_serving");
        }
        if (c.tick.count() <= 0 || c.tokensPerStep <= 0 || c.tokenIds.empty())
        {
            throw std::invalid_argument("tick_us, tokens_per_step and token_ids must be positive / non-empty");
        }
        return c;
    }
};

std::string_view className(pkl::Node const* n)
{
    if (n == nullptr || !n->is<pkl::Object>())
    {
        return {};
    }
    auto const* callable = n->as<pkl::Object>().callable;
    if (callable == nullptr || !callable->is<pkl::Global>())
    {
        return {};
    }
    return callable->as<pkl::Global>().name;
}

std::optional<std::uint64_t> uintOf(pkl::Node const* n)
{
    if (n == nullptr || !n->is<pkl::Int>())
    {
        return std::nullopt;
    }
    return n->as<pkl::Int>().toUint64();
}

//! One request element as rank0 reads it (the S-ZR stub's parseRequest, tools/szr/szrMain.cpp).
struct Parsed
{
    enum Kind
    {
        kOther,
        kGeneration,
        kCancel,
    } kind
        = kOther;

    std::uint64_t clientId = 0;
    std::int64_t maxTokens = -1; //!< -1: None.
};

Parsed parseElement(pkl::Node const* n, int maxTokensIndex)
{
    Parsed p;
    auto const name = className(n);
    auto const* state = n != nullptr && n->is<pkl::Object>() ? n->as<pkl::Object>().state : nullptr;
    if (state == nullptr || !state->is<pkl::Dict>())
    {
        return p;
    }
    auto const id = uintOf(pkl::dictGet(state, "id"));
    if (!id)
    {
        return p;
    }
    if (name == "CancellingRequest")
    {
        p.kind = Parsed::kCancel;
        p.clientId = *id;
        return p;
    }
    if (name != "GenerationRequest")
    {
        return p;
    }
    auto const* sp = pkl::dictGet(state, "sampling_params");
    if (sp == nullptr || !sp->is<pkl::Object>() || sp->as<pkl::Object>().args == nullptr
        || !sp->as<pkl::Object>().args->is<pkl::Tuple>())
    {
        return p;
    }
    auto const& args = sp->as<pkl::Object>().args->as<pkl::Tuple>().items;
    if (args.empty() || !args[0]->is<pkl::Tuple>())
    {
        return p;
    }
    auto const& fields = args[0]->as<pkl::Tuple>().items;
    if (maxTokensIndex < 0 || static_cast<std::size_t>(maxTokensIndex) >= fields.size())
    {
        return p;
    }
    auto const* mt = fields[static_cast<std::size_t>(maxTokensIndex)];
    if (mt->is<pkl::Int>())
    {
        auto const v = mt->as<pkl::Int>().toInt64();
        p.maxTokens = v ? *v : 0;
    }
    else if (!mt->is<pkl::None>())
    {
        return p;
    }
    p.kind = Parsed::kGeneration;
    p.clientId = *id;
    return p;
}

struct Counters
{
    std::atomic<std::uint64_t> frames{0};     //!< Request frames received.
    std::atomic<std::uint64_t> badFrames{0};  //!< HMAC failures.
    std::atomic<std::uint64_t> undecoded{0};  //!< Frames that are not a request pickle rank0 understands.
    std::atomic<std::uint64_t> requests{0};   //!< GenerationRequest.
    std::atomic<std::uint64_t> cancels{0};    //!< CancellingRequest.
    std::atomic<std::uint64_t> duplicates{0}; //!< GenerationRequest with a client id already streaming.
    std::atomic<std::uint64_t> items{0};      //!< LlmResponse elements sent.
    std::atomic<std::uint64_t> resultFrames{0};
    std::atomic<std::uint64_t> sentinels{0};
    std::atomic<std::uint64_t> health{0};
    std::atomic<std::uint64_t> validations{0};
    std::atomic<std::uint64_t> validationsEqual{0};
    std::atomic<std::uint64_t> validationsBad{0};
    std::atomic<std::uint64_t> forwarded{0};
};

//! The engine side of one session: fake rank0 (thread) and fake launcher (call_unary).
class TrtllmInstance final : public FixtureInstance
{
public:
    TrtllmInstance(Config const& config, szr::TemplateSet const& templates, bool engineDeath)
        : mConfig(config)
        , mTemplates(templates)
        , mAssembler(templates, config.tokenIds)
        , mDeath(engineDeath)
        , mKey(randomKey())
        , mFrame(mKey)
        , mContext(1)
        , mPull(mContext, zmq::socket_type::pull)
        , mPush(mContext, zmq::socket_type::push)
    {
        std::string dir = (std::filesystem::path(config.ipcRoot) / "oehc-XXXXXX").string();
        if (::mkdtemp(dir.data()) == nullptr)
        {
            throw std::runtime_error("mkdtemp " + dir + " failed");
        }
        mDir = dir;
        mRequestAddr = "ipc://" + mDir + "/request.sock";
        mLanes = {"ipc://" + mDir + "/result_0.sock", "ipc://" + mDir + "/result_1.sock"};
        mPull.set(zmq::sockopt::linger, 0);
        mPush.set(zmq::sockopt::linger, 0);
        mPull.bind(mRequestAddr);
        mPush.connect(mLanes[1]);
        mRank0 = std::thread([this] { rank0Loop(); });
        if (mConfig.launcherAsync)
        {
            mLauncherThread = std::thread([this] { launcherLoop(); });
        }
    }

    ~TrtllmInstance() override
    {
        {
            std::lock_guard<std::mutex> lock(mLauncherMutex);
            mStop.store(true);
        }
        mLauncherCv.notify_all();
        if (mLauncherThread.joinable())
        {
            mLauncherThread.join();
        }
        mRank0.join();
        mPull.close();
        mPush.close();
        mContext.close();
        std::error_code ec;
        std::filesystem::remove_all(mDir, ec);
    }

    void beforeStart() override
    {
        nlohmann::json attach = {{"mode", "classic"}, {"request_addr", mRequestAddr}, {"result_addrs", mLanes},
            {"hmac_key", toHex(mKey)}, {"model_world_size", 1}};
        ::setenv("TLLM_EXECUTOR_ATTACH_INFO", attach.dump().c_str(), 1);
        ::setenv("TLLM_EXECUTOR_FRONTEND_ID", "1", 1);
        ::unsetenv("TLLM_FRONTEND_READY_FD");
    }

    bool callUnary(char const* /*target*/, char const* method, std::string_view request, oeh_call_done done,
        void* doneCtx) override
    {
        std::string reply = answer(method, request);
        if (!mConfig.launcherAsync)
        {
            done(doneCtx, 0, bytes(reply), oeh_bytes{});
            return true;
        }
        {
            std::lock_guard<std::mutex> lock(mLauncherMutex);
            mPending.push_back(Pending{std::move(reply), done, doneCtx});
        }
        mLauncherCv.notify_one();
        return true;
    }

    [[nodiscard]] std::string summary() const override
    {
        auto n = [](std::atomic<std::uint64_t> const& a) { return std::to_string(a.load()); };
        return "trtllm rank0: frames=" + n(counters.frames) + " bad_hmac=" + n(counters.badFrames)
            + " undecoded=" + n(counters.undecoded) + " requests=" + n(counters.requests)
            + " cancels=" + n(counters.cancels) + " duplicates=" + n(counters.duplicates)
            + " items=" + n(counters.items) + " result_frames=" + n(counters.resultFrames)
            + " sentinels=" + n(counters.sentinels) + "; launcher: health=" + n(counters.health)
            + " validate=" + n(counters.validations) + " (equal " + n(counters.validationsEqual) + ", bad "
            + n(counters.validationsBad) + ") forwarded=" + n(counters.forwarded);
    }

    Counters counters;

private:
    struct Active
    {
        std::uint64_t requestNo = 0;
        std::int64_t remaining = 0; //!< Tokens still to send.
        std::int64_t next = 0;      //!< Index of the next token in the request's stream.
        bool cancelled = false;
    };

    struct Pending
    {
        std::string reply;
        oeh_call_done done;
        void* doneCtx;
    };

    static std::string randomKey()
    {
        std::random_device rd;
        std::string k(32, '\0');
        for (auto& c : k)
        {
            c = static_cast<char>(rd() & 0xff);
        }
        return k;
    }

    static oeh_bytes bytes(std::string const& s)
    {
        return oeh_bytes{reinterpret_cast<std::uint8_t const*>(s.data()), s.size()};
    }

    std::string answer(std::string_view method, std::string_view request);
    void launcherLoop();
    void receive();
    void onElement(pkl::Node const* n);
    void step();
    void rank0Loop();

    Config const& mConfig;
    szr::TemplateSet const& mTemplates;
    szr::FrameAssembler mAssembler;
    bool const mDeath;
    std::string const mKey;
    HmacFrame const mFrame;
    zmq::context_t mContext;
    zmq::socket_t mPull;
    zmq::socket_t mPush;
    std::string mDir;
    std::string mRequestAddr;
    std::vector<std::string> mLanes;
    std::atomic<bool> mStop{false};

    // rank0 thread only.
    std::map<std::uint64_t, Active> mActive;
    std::uint64_t mNextRequestNo = 1;
    bool mSentinelSent = false;
    std::string mPayload;

    std::mutex mLauncherMutex;
    std::condition_variable mLauncherCv;
    std::deque<Pending> mPending;

    std::thread mRank0;
    std::thread mLauncherThread;
};

std::string TrtllmInstance::answer(std::string_view method, std::string_view request)
{
    if (method == kHealthCheck)
    {
        counters.health.fetch_add(1);
        return mConfig.launcher == "not_serving" ? std::string("\x08\x02", 2) : std::string("\x08\x01", 2);
    }
    if (method != kValidate)
    {
        counters.forwarded.fetch_add(1);
        return {};
    }
    // ValidateRequestBytesResponse.verdict (1): EQUAL 1, DIFFERENT 2, BAD_FRAME 3, MISSING_FRAME 5.
    counters.validations.fetch_add(1);
    int verdict = 3;
    auto const frame = lenField(request, 2);
    if (!frame || frame->empty())
    {
        verdict = 5;
    }
    else if (auto const opened = mFrame.open(*frame); opened.status == HmacFrame::Status::kOk)
    {
        try
        {
            auto const doc = pkl::Decoder().decode(opened.payload);
            auto const p = parseElement(doc.getRoot(), mTemplates.maxTokensIndex());
            if (p.kind == Parsed::kGeneration)
            {
                verdict = mConfig.launcher == "different" ? 2 : 1;
            }
        }
        catch (std::exception const&)
        {
            verdict = 3;
        }
    }
    (verdict == 1 ? counters.validationsEqual : counters.validationsBad).fetch_add(1);
    return std::string{'\x08', static_cast<char>(verdict)};
}

void TrtllmInstance::launcherLoop()
{
    std::unique_lock<std::mutex> lock(mLauncherMutex);
    while (true)
    {
        mLauncherCv.wait(lock, [this] { return mStop.load() || !mPending.empty(); });
        if (mStop.load())
        {
            return; // the adapter is gone: replies still queued are dropped
        }
        auto p = std::move(mPending.front());
        mPending.pop_front();
        lock.unlock();
        {
            HostThreadScope scope; // a host gRPC completion thread
            p.done(p.doneCtx, 0, bytes(p.reply), oeh_bytes{});
        }
        lock.lock();
    }
}

void TrtllmInstance::onElement(pkl::Node const* n)
{
    auto const p = parseElement(n, mTemplates.maxTokensIndex());
    if (p.kind == Parsed::kCancel)
    {
        counters.cancels.fetch_add(1);
        if (auto it = mActive.find(p.clientId); it != mActive.end())
        {
            it->second.cancelled = true;
        }
        return;
    }
    if (p.kind != Parsed::kGeneration)
    {
        counters.undecoded.fetch_add(1);
        return;
    }
    counters.requests.fetch_add(1);
    if (mActive.count(p.clientId) != 0)
    {
        counters.duplicates.fetch_add(1);
        return;
    }
    Active a;
    a.requestNo = mNextRequestNo++;
    a.remaining = p.maxTokens < 0 ? (std::int64_t{1} << 40) : p.maxTokens;
    if (a.remaining <= 0)
    {
        counters.undecoded.fetch_add(1); // the worker answers an error response; the suite never sends one
        return;
    }
    mActive.emplace(p.clientId, a);
}

void TrtllmInstance::receive()
{
    zmq::message_t msg;
    while (mPull.recv(msg, zmq::recv_flags::dontwait))
    {
        counters.frames.fetch_add(1);
        auto const opened = mFrame.open(std::string_view(static_cast<char const*>(msg.data()), msg.size()));
        if (opened.status != HmacFrame::Status::kOk)
        {
            counters.badFrames.fetch_add(1);
            continue;
        }
        try
        {
            auto const doc = pkl::Decoder().decode(opened.payload);
            auto const* root = doc.getRoot();
            if (root != nullptr && root->is<pkl::List>())
            {
                for (auto const* item : root->as<pkl::List>().items)
                {
                    onElement(item);
                }
            }
            else
            {
                onElement(root);
            }
        }
        catch (std::exception const&)
        {
            counters.undecoded.fetch_add(1);
        }
    }
}

void TrtllmInstance::step()
{
    if (mSentinelSent)
    {
        mActive.clear();
        return;
    }
    std::vector<szr::ElementSpec> specs;
    for (auto it = mActive.begin(); it != mActive.end();)
    {
        auto& a = it->second;
        szr::ElementSpec e;
        e.requestId = a.requestNo;
        e.clientId = it->first;
        e.firstTokenIndex = a.next;
        if (a.cancelled)
        {
            e.nTokens = 0;
            e.state = szr::ShapeState::kCancelled;
            specs.push_back(e);
            it = mActive.erase(it);
            continue;
        }
        auto const n = static_cast<int>(std::min<std::int64_t>(mConfig.tokensPerStep, a.remaining));
        a.remaining -= n;
        a.next += n;
        e.nTokens = n;
        e.state = a.remaining == 0 ? szr::ShapeState::kLength : szr::ShapeState::kGenerating;
        specs.push_back(e);
        it = a.remaining == 0 ? mActive.erase(it) : std::next(it);
    }
    bool sentinel = false;
    if (mDeath && counters.items.load() + specs.size() >= mConfig.dieAfterItems)
    {
        specs.resize(static_cast<std::size_t>(mConfig.dieAfterItems - counters.items.load()));
        sentinel = true;
    }
    if (!specs.empty())
    {
        mAssembler.assemble(specs, mPayload);
        auto const frame = mFrame.seal(mPayload);
        mPush.send(zmq::buffer(frame), zmq::send_flags::none);
        counters.items.fetch_add(specs.size());
        counters.resultFrames.fetch_add(1);
    }
    if (sentinel)
    {
        // The lane sentinel of executor/ipc.py: pickle.dumps([None]).
        pkl::Document d;
        d.setRoot(d.makeList({d.makeNone()}));
        pkl::EncodeOptions options;
        options.allowNoneRoot = true;
        auto const frame = mFrame.seal(pkl::encode(d.getRoot(), options));
        mPush.send(zmq::buffer(frame), zmq::send_flags::none);
        counters.sentinels.fetch_add(1);
        mSentinelSent = true;
        mActive.clear();
    }
}

void TrtllmInstance::rank0Loop()
{
    auto next = std::chrono::steady_clock::now();
    while (!mStop.load())
    {
        zmq::pollitem_t item{static_cast<void*>(mPull), 0, ZMQ_POLLIN, 0};
        auto const wait
            = std::chrono::duration_cast<std::chrono::milliseconds>(next - std::chrono::steady_clock::now());
        zmq::poll(&item, 1, std::chrono::milliseconds(std::max<std::int64_t>(0, wait.count())));
        receive();
        if (std::chrono::steady_clock::now() >= next)
        {
            step();
            next += mConfig.tick;
            if (next < std::chrono::steady_clock::now())
            {
                next = std::chrono::steady_clock::now() + mConfig.tick; // fell behind: no burst of catch-up steps
            }
        }
    }
}

class TrtllmFixture final : public SessionFixture
{
public:
    explicit TrtllmFixture(std::string const& configText)
        : mConfig(Config::parse(configText))
        , mTemplates(szr::TemplateSet::fromJson(readFile(mConfig.templatesPath)))
    {
        if (mConfig.tokensPerStep > mTemplates.maxTokens())
        {
            throw std::invalid_argument("tokens_per_step " + std::to_string(mConfig.tokensPerStep)
                + " above the templates' " + std::to_string(mTemplates.maxTokens()));
        }
        std::string model = mConfig.model;
        if (model.empty())
        {
            // The adapter config's template bundle names the model its template request was made for.
            auto const cfg
                = nlohmann::json::parse(params().adapterConfig.empty() ? "{}" : params().adapterConfig, nullptr, false);
            if (cfg.is_object() && cfg.contains("template"))
            {
                auto const fields = nlohmann::json::parse(
                    readFile((std::filesystem::path(cfg["template"].get<std::string>()) / "fields.json").string()),
                    nullptr, false);
                if (fields.is_object() && fields.contains("template_request"))
                {
                    model = fields["template_request"].value("model", std::string());
                }
            }
        }
        // GenerateRequest.request_id (1) and model (2): the request builder rejects a request without them.
        putString(mExtra, 1, "conformance");
        putString(mExtra, 2, model.empty() ? std::string("conformance-model") : model);
        std::printf(
            "[ FIXTURE  ] trtllm: templates %s (sha256 %s, max tokens/step %d, max_tokens index %d), model '%s'\n",
            mConfig.templatesPath.c_str(), mTemplates.sha256().c_str(), mTemplates.maxTokens(),
            mTemplates.maxTokensIndex(), model.c_str());
    }

    std::unique_ptr<FixtureInstance> open(FixtureOptions const& options) override
    {
        return std::make_unique<TrtllmInstance>(mConfig, mTemplates, options.engineDeath);
    }

    [[nodiscard]] bool supportsEngineDeath() const override
    {
        return true;
    }

    [[nodiscard]] std::string defaultRequestExtra() const override
    {
        return mExtra;
    }

    [[nodiscard]] Config const& config() const noexcept
    {
        return mConfig;
    }

private:
    Config mConfig;
    szr::TemplateSet mTemplates;
    std::string mExtra;
};

[[maybe_unused]] bool const kRegistered
    = registerFixture("trtllm", [](std::string const& config) { return std::make_unique<TrtllmFixture>(config); });

// ---------- Checks of the fixture itself: the streams the suite sees went through the fake rank0 ----------

struct Bound
{
    TrtllmFixture* fixture = nullptr;
    TrtllmInstance* instance = nullptr;
};

Bound boundTo(Session& s)
{
    return Bound{dynamic_cast<TrtllmFixture*>(activeFixture()), dynamic_cast<TrtllmInstance*>(s.host.fixture)};
}

bool launcherConfigured()
{
    auto const cfg
        = nlohmann::json::parse(params().adapterConfig.empty() ? "{}" : params().adapterConfig, nullptr, false);
    return cfg.is_object() && !cfg.value("launcher_endpoint", std::string()).empty();
}

TEST(TrtllmFixtureTest, StreamsCarryTheFakeRank0Tokens)
{
    if (dynamic_cast<TrtllmFixture*>(activeFixture()) == nullptr)
    {
        GTEST_SKIP() << "run without --fixture trtllm";
    }
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const b = boundTo(s);
    ASSERT_NE(b.instance, nullptr);
    auto const& ids = b.fixture->config().tokenIds;
    auto const request = makeRequest(params().maxTokens);
    std::vector<std::uint64_t> handles;
    for (int i = 0; i < 8; ++i)
    {
        auto const o = s.generate(request);
        ASSERT_TRUE(o.ok()) << "prepare " << o.prepareCode << " submit " << o.submitCode << ": " << o.error;
        handles.push_back(o.handle);
    }
    ASSERT_TRUE(s.sink.waitTerminal(handles, params().terminalTimeoutMs));
    for (auto const h : handles)
    {
        auto const r = s.sink.record(h);
        ASSERT_TRUE(r.has_value());
        EXPECT_EQ(r->finish, OEH_FINISH_LENGTH) << "handle " << h;
        ASSERT_EQ(r->tokens.size(), params().maxTokens) << "handle " << h;
        for (std::size_t i = 0; i < r->tokens.size(); ++i)
        {
            EXPECT_EQ(r->tokens[i], ids[i % ids.size()]) << "handle " << h << " token " << i;
        }
    }
    s.shutdown();
    auto const& c = b.instance->counters;
    EXPECT_EQ(c.requests.load(), handles.size());
    EXPECT_EQ(c.badFrames.load(), 0u);
    EXPECT_EQ(c.undecoded.load(), 0u);
    EXPECT_EQ(c.duplicates.load(), 0u);
    EXPECT_GE(c.items.load(), handles.size());
    if (launcherConfigured())
    {
        // The startup validation ran against the fake launcher and every frame verified (HMAC, GenerationRequest).
        EXPECT_GT(c.validations.load(), 0u);
        EXPECT_EQ(c.validationsEqual.load(), c.validations.load());
        EXPECT_GT(c.health.load(), 0u);
    }
    else
    {
        EXPECT_EQ(c.validations.load(), 0u);
    }
    std::printf("[ FIXTURE  ] %s\n", b.instance->summary().c_str());
}

TEST(TrtllmFixtureTest, CancelReachesRank0)
{
    if (dynamic_cast<TrtllmFixture*>(activeFixture()) == nullptr)
    {
        GTEST_SKIP() << "run without --fixture trtllm";
    }
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const b = boundTo(s);
    ASSERT_NE(b.instance, nullptr);
    auto const o = s.generate(makeRequest(params().longMaxTokens));
    ASSERT_TRUE(o.ok()) << o.error;
    ASSERT_TRUE(s.sink.waitEvents(o.handle, 2, params().terminalTimeoutMs));
    EXPECT_EQ(s.cancel(o.handle), 0);
    ASSERT_TRUE(s.sink.waitTerminal({o.handle}, params().terminalTimeoutMs));
    auto const r = s.sink.record(o.handle);
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(r->finish, OEH_FINISH_CANCELLED);
    EXPECT_LT(r->tokens.size(), params().longMaxTokens);
    s.shutdown();
    EXPECT_EQ(b.instance->counters.cancels.load(), 1u) << "the adapter's CancellingRequest did not reach rank0";
}

} // namespace
} // namespace oeh::conformance
