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

//! trtllm-oehost-szr: the S-ZR replay stub. It stands in for rank0 on the two sockets an attached frontend uses:
//! it binds the request entry (PULL), verifies and decodes the frontend's request frames, and pushes result frames
//! to the frontend's result lane (PUSH connect), following the S-NX NullExecutor step semantics
//! (capstubs/null_executor.py): one step thread on the S-NX grid, requests taken at the start of the next step,
//! every active request advances k tokens per step (first_step_tokens on its first iteration), a response is
//! released on iteration 1, on the final iteration and every stream_interval iterations, CancellingRequest finishes
//! the request with CANCELLED on the next step. Result frames are assembled from pre-encoded templates (szrFrame.h);
//! the frame size policy cuts one step's responses into frames. Threads: szr-recv, szr-step (assembles, signs and
//! sends), szr-report (JSONL self-report, sample dumps). Launched by capkit's capstubs.szr_launch, which also writes
//! the templates and the timetable; `--help` lists the options.

#include "szrFrame.h"
#include "szrPlan.h"

#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/pickle/ast.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"

#include <nlohmann/json.hpp>
#include <zmq.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <pthread.h>
#include <sched.h>
#include <sys/prctl.h>
#include <unistd.h>

namespace szr = tensorrt_llm::oehost::szr;
namespace pkl = tensorrt_llm::oehost::pkl;
using tensorrt_llm::oehost::HmacFrame;

namespace
{

constexpr char const* kUsage = R"(trtllm-oehost-szr: S-ZR replay stub (rank0 stand-in for one attached frontend lane)

Sockets and key:
  --request-addr ADDR      request entry to bind (PULL), e.g. ipc:///tmp/x/request.sock          (required)
  --result-addr ADDR       the frontend's result lane to connect (PUSH)                          (required)
  --hmac-key-env NAME      env var with the hex HMAC key, removed after reading (default SZR_HMAC_KEY_HEX)
  --hmac-key-file PATH     file with the hex HMAC key instead of the env var
  --sndhwm N               ZMQ send high-water mark of the result socket (default 1000)
Replay plan (S-NX semantics):
  --templates PATH         capkit.szr_templates/1 (capstubs.szr_launch prepare)                  (required)
  --timetable PATH         capkit.szr_timetable/1 (tier table grid); without it a fixed grid:
  --beat-ns N              fixed grid beat (default 10000000)
  --tokens-per-step K      k outside the tier table (default 1)
  --first-step-tokens F    tokens of a request's first iteration (default 0 = k)
  --stream-interval S      release every S iterations (default: timetable's, else 1)
  --token-ids A,B,...      token id cycle (default 1000,2000,3000,4000)
  --max-seq-len N          max_tokens clamp as the worker's _deduce_max_tokens (default 131072, 0 = none)
  --idle-restart MODE      grid (default) | immediate
Frames:
  --max-per-frame M        at most M responses per frame (default 0 = one frame per step)
  --frame-sizes PATH       capkit.szr_frame_sizes/1: frame sizes drawn per frame (capped by what is left)
  --seed N                 RNG seed for frame sizes and reservoir sampling (default 1)
  --busy-ns-per-step N     busy loop on the step thread after each step (positive control)
  --busy-ns-per-frame N    busy loop before each frame is sent
Self-report and samples:
  --report PATH            JSONL, one line per --report-interval-ms (default 1000)
  --summary PATH           JSON summary written at exit
  --dump-dir DIR           sampled frames for V-25 (frames.bin/jsonl, requests.bin/jsonl, dump_meta.json)
  --dump-every N           systematic sample: every N-th frame (default 1000, 0 = off)
  --dump-reservoir R       plus a uniform reservoir of R frames per tier (default 200, 0 = off)
  --debug-corrupt-client-id  write client_id ^ 1 into the first response of every sampled frame (V-25 control)
Process:
  --ready-file PATH        JSON written once the sockets are up
  --cpus LIST              sched_setaffinity before any thread starts, e.g. 8-10 or 8,9,10
  --exit-with-parent       exit when the parent process goes away
  --duration-s S           stop after S seconds (default 0 = until SIGTERM / SIGINT)
)";

struct Options
{
    std::string requestAddr;
    std::string resultAddr;
    std::string hmacKeyEnv = "SZR_HMAC_KEY_HEX";
    std::string hmacKeyFile;
    int sndHwm = 1000;
    std::string templates;
    std::string timetable;
    std::int64_t beatNs = 10'000'000;
    int tokensPerStep = 1;
    int firstStepTokens = 0;
    int streamInterval = 0;
    std::vector<std::int32_t> tokenIds{1000, 2000, 3000, 4000};
    std::int64_t maxSeqLen = 131072;
    bool idleRestartGrid = true;
    int maxPerFrame = 0;
    std::string frameSizes;
    std::uint64_t seed = 1;
    std::int64_t busyNsPerStep = 0;
    std::int64_t busyNsPerFrame = 0;
    std::string report;
    int reportIntervalMs = 1000;
    std::string summary;
    std::string dumpDir;
    std::uint64_t dumpEvery = 1000;
    std::size_t dumpReservoir = 200;
    bool corruptClientId = false;
    std::string readyFile;
    std::vector<int> cpus;
    bool exitWithParent = false;
    double durationS = 0;
};

[[noreturn]] void usageError(std::string const& msg)
{
    std::cerr << "szr: " << msg << "\n(see --help)\n";
    std::exit(2);
}

std::int64_t toInt(std::string const& s, char const* what)
{
    try
    {
        std::size_t used = 0;
        long long v = std::stoll(s, &used, 10);
        if (used != s.size())
        {
            throw std::invalid_argument(s);
        }
        return v;
    }
    catch (std::exception const&)
    {
        usageError(std::string(what) + ": not an integer: '" + s + "'");
    }
}

std::vector<int> parseCpuList(std::string const& s)
{
    std::vector<int> out;
    std::stringstream ss(s);
    std::string part;
    while (std::getline(ss, part, ','))
    {
        auto const dash = part.find('-');
        if (dash == std::string::npos)
        {
            out.push_back(static_cast<int>(toInt(part, "--cpus")));
        }
        else
        {
            auto const lo = toInt(part.substr(0, dash), "--cpus");
            auto const hi = toInt(part.substr(dash + 1), "--cpus");
            for (auto c = lo; c <= hi; ++c)
            {
                out.push_back(static_cast<int>(c));
            }
        }
    }
    return out;
}

Options parseOptions(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i)
    {
        std::string const a = argv[i];
        auto const next = [&]() -> std::string
        {
            if (i + 1 >= argc)
            {
                usageError(a + " needs a value");
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h")
        {
            std::cout << kUsage;
            std::exit(0);
        }
        else if (a == "--request-addr")
            o.requestAddr = next();
        else if (a == "--result-addr")
            o.resultAddr = next();
        else if (a == "--hmac-key-env")
            o.hmacKeyEnv = next();
        else if (a == "--hmac-key-file")
            o.hmacKeyFile = next();
        else if (a == "--sndhwm")
            o.sndHwm = static_cast<int>(toInt(next(), "--sndhwm"));
        else if (a == "--templates")
            o.templates = next();
        else if (a == "--timetable")
            o.timetable = next();
        else if (a == "--beat-ns")
            o.beatNs = toInt(next(), "--beat-ns");
        else if (a == "--tokens-per-step")
            o.tokensPerStep = static_cast<int>(toInt(next(), "--tokens-per-step"));
        else if (a == "--first-step-tokens")
            o.firstStepTokens = static_cast<int>(toInt(next(), "--first-step-tokens"));
        else if (a == "--stream-interval")
            o.streamInterval = static_cast<int>(toInt(next(), "--stream-interval"));
        else if (a == "--token-ids")
        {
            o.tokenIds.clear();
            std::stringstream ss(next());
            std::string t;
            while (std::getline(ss, t, ','))
            {
                o.tokenIds.push_back(static_cast<std::int32_t>(toInt(t, "--token-ids")));
            }
        }
        else if (a == "--max-seq-len")
            o.maxSeqLen = toInt(next(), "--max-seq-len");
        else if (a == "--idle-restart")
        {
            auto const m = next();
            if (m != "grid" && m != "immediate")
            {
                usageError("--idle-restart must be grid or immediate");
            }
            o.idleRestartGrid = m == "grid";
        }
        else if (a == "--max-per-frame")
            o.maxPerFrame = static_cast<int>(toInt(next(), "--max-per-frame"));
        else if (a == "--frame-sizes")
            o.frameSizes = next();
        else if (a == "--seed")
            o.seed = static_cast<std::uint64_t>(toInt(next(), "--seed"));
        else if (a == "--busy-ns-per-step")
            o.busyNsPerStep = toInt(next(), "--busy-ns-per-step");
        else if (a == "--busy-ns-per-frame")
            o.busyNsPerFrame = toInt(next(), "--busy-ns-per-frame");
        else if (a == "--report")
            o.report = next();
        else if (a == "--report-interval-ms")
            o.reportIntervalMs = static_cast<int>(toInt(next(), "--report-interval-ms"));
        else if (a == "--summary")
            o.summary = next();
        else if (a == "--dump-dir")
            o.dumpDir = next();
        else if (a == "--dump-every")
            o.dumpEvery = static_cast<std::uint64_t>(toInt(next(), "--dump-every"));
        else if (a == "--dump-reservoir")
            o.dumpReservoir = static_cast<std::size_t>(toInt(next(), "--dump-reservoir"));
        else if (a == "--debug-corrupt-client-id")
            o.corruptClientId = true;
        else if (a == "--ready-file")
            o.readyFile = next();
        else if (a == "--cpus")
            o.cpus = parseCpuList(next());
        else if (a == "--exit-with-parent")
            o.exitWithParent = true;
        else if (a == "--duration-s")
            o.durationS = std::stod(next());
        else
            usageError("unknown option " + a);
    }
    if (o.requestAddr.empty() || o.resultAddr.empty() || o.templates.empty())
    {
        usageError("--request-addr, --result-addr and --templates are required");
    }
    if (o.tokensPerStep < 1 || o.firstStepTokens < 0 || o.streamInterval < 0 || o.beatNs <= 0 || o.tokenIds.empty()
        || o.reportIntervalMs < 10 || o.busyNsPerStep < 0 || o.busyNsPerFrame < 0 || o.maxSeqLen < 0)
    {
        usageError("out-of-range option value");
    }
    return o;
}

std::int64_t monoNs()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

std::int64_t wallNs()
{
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

std::int64_t clockNs(clockid_t id)
{
    timespec ts{};
    if (clock_gettime(id, &ts) != 0)
    {
        return -1;
    }
    return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

std::int64_t threadCpuNs(std::thread& t)
{
    clockid_t id{};
    if (!t.joinable() || pthread_getcpuclockid(t.native_handle(), &id) != 0)
    {
        return -1;
    }
    return clockNs(id);
}

void sleepUntil(std::int64_t absNs)
{
    timespec ts{static_cast<time_t>(absNs / 1'000'000'000), static_cast<long>(absNs % 1'000'000'000)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR)
    {
    }
}

void busyFor(std::int64_t ns)
{
    if (ns <= 0)
    {
        return;
    }
    std::int64_t const end = monoNs() + ns;
    while (monoNs() < end)
    {
    }
}

std::string readFile(std::string const& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
    {
        throw std::runtime_error("cannot read " + path);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void writeFileAtomic(std::string const& path, std::string const& text)
{
    std::string const tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f << text;
        if (!f)
        {
            throw std::runtime_error("cannot write " + tmp);
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0)
    {
        throw std::runtime_error("cannot rename " + tmp);
    }
}

std::string trim(std::string s)
{
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' '))
    {
        s.pop_back();
    }
    return s;
}

struct Counters
{
    std::atomic<std::uint64_t> requestFrames{0}; //!< Frames received on the request socket.
    std::atomic<std::uint64_t> badHmac{0};
    std::atomic<std::uint64_t> decodeErrors{0};
    std::atomic<std::uint64_t> requests{0};        //!< GenerationRequest accepted (S-NX enqueue_request).
    std::atomic<std::uint64_t> badMaxTokens{0};    //!< max_tokens None, <= 0, or no room under max_seq_len.
    std::atomic<std::uint64_t> cancels{0};         //!< CancellingRequest received.
    std::atomic<std::uint64_t> cancelsApplied{0};  //!< ... that found an active request.
    std::atomic<std::uint64_t> noneRequests{0};    //!< None payload (rank0's shutdown request); ignored.
    std::atomic<std::uint64_t> unknownRequests{0}; //!< Any other payload.
    std::atomic<std::uint64_t> steps{0};
    std::atomic<std::uint64_t> lateSteps{0};       //!< Wake lag >= beat (S-NX late_steps).
    std::atomic<std::uint64_t> idleRestarts{0};
    std::atomic<std::uint64_t> taken{0};
    std::atomic<std::uint64_t> finished{0};
    std::atomic<std::uint64_t> cancelled{0};
    std::atomic<std::uint64_t> frames{0};
    std::atomic<std::uint64_t> responses{0};
    std::atomic<std::uint64_t> finalResponses{0};
    std::atomic<std::uint64_t> tokens{0};
    std::atomic<std::uint64_t> bytes{0};
    std::atomic<std::uint64_t> sendErrors{0};
    std::atomic<std::uint64_t> templateMisses{0};
    std::atomic<std::uint64_t> dumpedFrames{0};
    std::atomic<std::int64_t> sendBlockNs{0};      //!< Wall time inside zmq send (back-pressure from the lane).
    std::atomic<std::int64_t> recvWorkCpuNs{0};    //!< szr-recv CPU in HMAC check + decode + hand-off (no ZMQ).
    std::atomic<std::uint64_t> recvWakeups{0};     //!< Blocking receives that returned a message.
    std::atomic<std::int64_t> stepCpuAtExitNs{-1}; //!< Thread CPU of szr-step / szr-recv, stored as they end.
    std::atomic<std::int64_t> recvCpuAtExitNs{-1};
    std::atomic<std::int64_t> active{0};
    std::atomic<std::int64_t> queued{0};
    std::atomic<int> tierSeq{szr::kPreSeq};
    // Window maxima, reset by the reporter.
    std::atomic<std::int64_t> winMaxBehind{0};
    std::atomic<std::int64_t> winMaxWakeLagNs{0};
    std::atomic<std::int64_t> winMaxFrameLagNs{0};
    std::atomic<std::int64_t> winFrameLagSumNs{0};
    std::atomic<std::uint64_t> winFrameLagN{0};
    std::atomic<std::int64_t> lastBehind{0};
};

void atomicMax(std::atomic<std::int64_t>& a, std::int64_t v)
{
    std::int64_t cur = a.load(std::memory_order_relaxed);
    while (v > cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed))
    {
    }
}

struct NewRequest
{
    std::uint64_t clientId = 0;
    std::int64_t maxNew = 0;
    std::int64_t arrivalNs = 0;
    std::shared_ptr<std::string const> raw; //!< Unsigned request pickle (V-25 reference input).
};

//! Requests and cancels handed from szr-recv to szr-step.
struct Inbox
{
    std::mutex mu;
    std::condition_variable cv;
    std::vector<NewRequest> requests;
    std::vector<std::uint64_t> cancels; //!< client ids
};

struct ElemMeta
{
    std::uint64_t reqSeq = 0;
    std::uint64_t clientId = 0;
    int iter = 0;
    szr::ShapeState state = szr::ShapeState::kGenerating;
    int nTokens = 0;
    std::int64_t firstTokenIndex = 0;
    std::int64_t takeStep = 0;
    int takeSeq = 0;
    int k = 0;
    int firstK = 0;
    std::int64_t maxNew = 0;
};

struct DumpRecord
{
    std::uint64_t frameSeq = 0;
    std::uint64_t step = 0;
    std::int64_t plannedNs = 0;
    std::int64_t sentNs = 0;
    int seq = 0;
    bool systematic = false;
    bool reservoir = false;
    bool corrupted = false;
    std::string frame; //!< Signed frame as sent.
    std::vector<ElemMeta> elems;
    std::vector<std::pair<std::uint64_t, std::shared_ptr<std::string const>>> requests;
};

struct DumpQueue
{
    std::mutex mu;
    std::deque<DumpRecord> records;
};

//! Request payload fields S-ZR needs. Throws pkl::PickleError on a malformed tree.
enum class PayloadKind
{
    kGeneration,
    kCancel,
    kNone,
    kBatch,
    kOther,
};

struct ParsedRequest
{
    PayloadKind kind = PayloadKind::kOther;
    std::uint64_t clientId = 0;
    std::int64_t maxTokens = -1; //!< -1 = None
    std::int64_t promptLen = 0;
};

std::string_view className(pkl::Node const* root)
{
    if (!root->is<pkl::Object>())
    {
        return {};
    }
    auto const* callable = root->as<pkl::Object>().callable;
    if (callable == nullptr || !callable->is<pkl::Global>())
    {
        return {};
    }
    return callable->as<pkl::Global>().name;
}

std::uint64_t requireUint(pkl::Node const* n, char const* what)
{
    if (n == nullptr || !n->is<pkl::Int>() || !n->as<pkl::Int>().toUint64())
    {
        throw std::runtime_error(std::string(what) + " is not a non-negative int");
    }
    return *n->as<pkl::Int>().toUint64();
}

ParsedRequest parseRequest(pkl::Node const* root, int maxTokensIndex)
{
    ParsedRequest p;
    if (root->is<pkl::None>())
    {
        p.kind = PayloadKind::kNone;
        return p;
    }
    if (root->is<pkl::List>())
    {
        p.kind = PayloadKind::kBatch;
        return p;
    }
    auto const name = className(root);
    auto const* state = root->is<pkl::Object>() ? root->as<pkl::Object>().state : nullptr;
    if (state == nullptr || !state->is<pkl::Dict>())
    {
        return p;
    }
    if (name == "CancellingRequest")
    {
        p.kind = PayloadKind::kCancel;
        p.clientId = requireUint(pkl::dictGet(state, "id"), "CancellingRequest.id");
        return p;
    }
    if (name != "GenerationRequest")
    {
        return p;
    }
    p.kind = PayloadKind::kGeneration;
    p.clientId = requireUint(pkl::dictGet(state, "id"), "GenerationRequest.id");
    auto const* sp = pkl::dictGet(state, "sampling_params");
    if (sp == nullptr || !sp->is<pkl::Object>() || sp->as<pkl::Object>().args == nullptr)
    {
        throw std::runtime_error("sampling_params is not a REDUCE object");
    }
    auto const& args = sp->as<pkl::Object>().args->as<pkl::Tuple>().items;
    if (args.empty() || !args[0]->is<pkl::Tuple>())
    {
        throw std::runtime_error("sampling_params args are not (state_tuple,)");
    }
    auto const& fields = args[0]->as<pkl::Tuple>().items;
    if (static_cast<std::size_t>(maxTokensIndex) >= fields.size())
    {
        throw std::runtime_error("max_tokens index outside the sampling_params tuple");
    }
    auto const* mt = fields[static_cast<std::size_t>(maxTokensIndex)];
    if (mt->is<pkl::Int>())
    {
        auto const v = mt->as<pkl::Int>().toInt64();
        p.maxTokens = v ? *v : -1;
    }
    else if (!mt->is<pkl::None>())
    {
        throw std::runtime_error("sampling_params.max_tokens is neither int nor None");
    }
    if (auto const* pt = pkl::dictGet(state, "_prompt_token_ids"))
    {
        if (pt->is<pkl::Tuple>() && pt->as<pkl::Tuple>().items.size() == 2
            && pt->as<pkl::Tuple>().items[1]->is<pkl::Bytes>())
        {
            p.promptLen = static_cast<std::int64_t>(pt->as<pkl::Tuple>().items[1]->as<pkl::Bytes>().data.size() / 4);
        }
        else if (pt->is<pkl::List>())
        {
            p.promptLen = static_cast<std::int64_t>(pt->as<pkl::List>().items.size());
        }
    }
    return p;
}

class Stub
{
public:
    Stub(Options opts, std::string const& hexKey, szr::TemplateSet const& templates, szr::StepClock clock)
        : mOpt(std::move(opts))
        , mFrame(HmacFrame::fromHex(hexKey))
        , mTemplates(templates)
        , mAssembler(templates, mOpt.tokenIds)
        , mClock(std::move(clock))
        , mPolicy(mOpt.maxPerFrame, mOpt.frameSizes.empty() ? std::string() : readFile(mOpt.frameSizes), mOpt.seed)
        , mRng(mOpt.seed ^ 0x5a5a5a5aULL)
        , mZmq(1)
    {
        mStreamInterval = mOpt.streamInterval > 0 ? mOpt.streamInterval
            : mClock.hasTimetable()               ? mClock.streamInterval()
                                                  : 1;
        if (mClock.hasTimetable() && mOpt.streamInterval > 0 && mOpt.streamInterval != mClock.streamInterval())
        {
            throw std::runtime_error("--stream-interval differs from the timetable's");
        }
    }

    //! Largest number of new tokens one response can carry under this plan (k is fixed per request at take time).
    int requiredTokens(std::vector<int> const& ks) const
    {
        int need = 0;
        for (int k : ks)
        {
            int const first = mOpt.firstStepTokens > 0 ? mOpt.firstStepTokens : k;
            need = std::max({need, first, mStreamInterval * k});
        }
        return need;
    }

    void bindSockets()
    {
        mPull = zmq::socket_t(mZmq, zmq::socket_type::pull);
        mPull.set(zmq::sockopt::linger, 0);
        mPull.set(zmq::sockopt::rcvtimeo, 100);
        mPull.bind(mOpt.requestAddr);
        mPush = zmq::socket_t(mZmq, zmq::socket_type::push);
        mPush.set(zmq::sockopt::linger, 1000);
        mPush.set(zmq::sockopt::sndhwm, mOpt.sndHwm);
        mPush.connect(mOpt.resultAddr);
    }

    void start()
    {
        mStartMono = monoNs();
        mStartWall = wallNs();
        if (!mOpt.dumpDir.empty())
        {
            openDump();
        }
        mRecv = std::thread([this] { recvLoop(); });
        mStep = std::thread([this] { stepLoop(); });
        mReport = std::thread([this] { reportLoop(); });
    }

    void stop()
    {
        mStopping.store(true);
        mInbox.cv.notify_all();
        for (auto* t : {&mStep, &mRecv})
        {
            if (t->joinable())
            {
                t->join();
            }
        }
        mStopReport.store(true);
        if (mReport.joinable())
        {
            mReport.join();
        }
    }

    Counters const& counters() const noexcept
    {
        return mC;
    }

    nlohmann::json summaryJson();

private:
    struct Active
    {
        std::uint64_t seq = 0;
        std::uint64_t clientId = 0;
        std::int64_t maxNew = 0;
        std::int64_t produced = 0;
        std::int64_t tokI = 0;
        int k = 0;
        int firstK = 0;
        int iter = 0;
        int unreleased = 0;
        std::int64_t takeStep = 0;
        int takeSeq = 0;
        bool done = false;
        std::shared_ptr<std::string const> raw;
    };

    void recvLoop();
    void handlePayload(std::string_view payload, pkl::Decoder const& decoder, int depth);
    void stepLoop();
    std::size_t takeInbox(std::int64_t step, int seq);
    void runStep(std::int64_t step, szr::GridPoint const& gp);
    void emitFrames(std::int64_t step, szr::GridPoint const& gp);
    void sendFrame(std::int64_t step, szr::GridPoint const& gp, std::size_t begin, std::size_t end);
    void reportLoop();
    void writeReportLine(std::ofstream& out, std::int64_t nowMono);
    void openDump();
    void flushReservoir();
    void drainDumps();

    Options mOpt;
    HmacFrame mFrame;
    szr::TemplateSet const& mTemplates;
    szr::FrameAssembler mAssembler;
    szr::StepClock mClock;
    szr::FrameSizePolicy mPolicy;
    std::mt19937_64 mRng;
    int mStreamInterval = 1;
    zmq::context_t mZmq;
    zmq::socket_t mPull;
    zmq::socket_t mPush;
    std::atomic<bool> mStopping{false};
    std::atomic<bool> mStopReport{false};
    std::thread mRecv;
    std::thread mStep;
    std::thread mReport;
    std::int64_t mStartMono = 0;
    std::int64_t mStartWall = 0;
    Counters mC;
    Inbox mInbox;
    std::uint64_t mNextSeq = 1; //!< szr-recv only: the S-NX request number (enqueue order, from 1).

    // szr-step only.
    std::list<Active> mActive;
    std::unordered_map<std::uint64_t, Active*> mByClient;
    std::vector<szr::ElementSpec> mElems;
    std::vector<ElemMeta> mMeta;
    std::vector<std::pair<std::uint64_t, std::shared_ptr<std::string const>>> mElemReq;
    std::vector<std::size_t> mSizes;
    std::string mBuf;
    std::uint64_t mFrameSeq = 0;
    int mResSeq = szr::kPreSeq - 100;
    std::uint64_t mResSeen = 0;
    std::vector<DumpRecord> mReservoir;

    // Frame accounting by report window (planned time vs send time), shared with szr-report.
    std::mutex mWinMu;
    std::map<std::int64_t, std::uint64_t> mPlannedByWin;
    std::map<std::int64_t, std::uint64_t> mSentByWin;

    // Per-tier totals and the frame size histogram (szr-step writes, summary reads after join).
    struct TierStats
    {
        std::uint64_t steps = 0, lateSteps = 0, frames = 0, responses = 0;
        std::int64_t maxBehind = 0, maxFrameLagNs = 0;
        std::int64_t firstPlannedNs = -1, lastPlannedNs = -1, firstSentNs = -1, lastSentNs = -1;
    };

    std::map<int, TierStats> mTiers;
    std::map<std::size_t, std::uint64_t> mFrameSizeHist;
    std::int64_t mMaxBehind = 0;

    DumpQueue mDumps;
    std::ofstream mDumpFramesBin, mDumpFramesIdx, mDumpReqBin, mDumpReqIdx;
    std::uint64_t mDumpFramesOff = 0, mDumpReqOff = 0;
    std::unordered_set<std::uint64_t> mDumpedReqs;
};

void Stub::recvLoop()
{
    pthread_setname_np(pthread_self(), "szr-recv");
    pkl::Decoder const decoder;
    while (!mStopping.load())
    {
        // Blocking receive (ZMQ_RCVTIMEO bounds it for the stop check), then drain what is queued.
        zmq::message_t msg;
        if (!mPull.recv(msg, zmq::recv_flags::none))
        {
            continue;
        }
        mC.recvWakeups.fetch_add(1);
        do
        {
            std::int64_t const c0 = clockNs(CLOCK_THREAD_CPUTIME_ID);
            mC.requestFrames.fetch_add(1);
            auto const opened = mFrame.open(std::string_view(static_cast<char const*>(msg.data()), msg.size()));
            if (opened.status != HmacFrame::Status::kOk)
            {
                mC.badHmac.fetch_add(1);
            }
            else
            {
                handlePayload(opened.payload, decoder, 0);
            }
            mC.recvWorkCpuNs.fetch_add(clockNs(CLOCK_THREAD_CPUTIME_ID) - c0);
        } while (mPull.recv(msg, zmq::recv_flags::dontwait));
    }
    mC.recvCpuAtExitNs.store(clockNs(CLOCK_THREAD_CPUTIME_ID));
}

void Stub::handlePayload(std::string_view payload, pkl::Decoder const& decoder, int depth)
{
    ParsedRequest p;
    pkl::Document doc;
    try
    {
        doc = decoder.decode(payload);
        p = parseRequest(doc.getRoot(), mTemplates.maxTokensIndex());
    }
    catch (std::exception const&)
    {
        mC.decodeErrors.fetch_add(1);
        return;
    }
    switch (p.kind)
    {
    case PayloadKind::kGeneration:
    {
        // The worker's _deduce_max_tokens: None -> max_seq_len - prompt; > room -> room; <= 0 -> error response.
        std::int64_t maxNew = p.maxTokens;
        if (mOpt.maxSeqLen > 0)
        {
            std::int64_t const room = mOpt.maxSeqLen - p.promptLen;
            maxNew = maxNew < 0 ? room : std::min(maxNew, room);
        }
        if (maxNew <= 0)
        {
            mC.badMaxTokens.fetch_add(1);
            return;
        }
        NewRequest r{p.clientId, maxNew, monoNs(), std::make_shared<std::string const>(payload)};
        {
            std::lock_guard<std::mutex> lock(mInbox.mu);
            mInbox.requests.push_back(std::move(r));
        }
        mC.requests.fetch_add(1);
        mC.queued.fetch_add(1);
        mInbox.cv.notify_one();
        return;
    }
    case PayloadKind::kCancel:
    {
        {
            std::lock_guard<std::mutex> lock(mInbox.mu);
            mInbox.cancels.push_back(p.clientId);
        }
        mC.cancels.fetch_add(1);
        mInbox.cv.notify_one();
        return;
    }
    case PayloadKind::kBatch:
    {
        // The proxy's batched format: a list of pickled requests (worker._incoming_requests).
        if (depth > 0)
        {
            mC.unknownRequests.fetch_add(1);
            return;
        }
        for (auto const* item : doc.getRoot()->as<pkl::List>().items)
        {
            if (item->is<pkl::Bytes>())
            {
                handlePayload(item->as<pkl::Bytes>().data, decoder, depth + 1);
            }
            else
            {
                mC.unknownRequests.fetch_add(1);
            }
        }
        return;
    }
    case PayloadKind::kNone: mC.noneRequests.fetch_add(1); return;
    case PayloadKind::kOther: mC.unknownRequests.fetch_add(1); return;
    }
}

void Stub::stepLoop()
{
    pthread_setname_np(pthread_self(), "szr-step");
    szr::GridPoint gp = mClock.atOrAfter(monoNs());
    std::int64_t step = 0;
    while (!mStopping.load())
    {
        bool idle = false;
        {
            std::unique_lock<std::mutex> lock(mInbox.mu);
            if (mActive.empty() && mInbox.requests.empty() && mInbox.cancels.empty())
            {
                idle = true;
                while (!mStopping.load() && mInbox.requests.empty() && mInbox.cancels.empty())
                {
                    mInbox.cv.wait_for(lock, std::chrono::milliseconds(500));
                }
            }
        }
        if (mStopping.load())
        {
            break;
        }
        if (idle)
        {
            std::int64_t const now = monoNs();
            mC.idleRestarts.fetch_add(1);
            if (mOpt.idleRestartGrid)
            {
                gp = mClock.atOrAfter(now);
            }
            else
            {
                auto const g = mClock.atOrAfter(now);
                gp = {now, g.seq, g.beatNs};
            }
        }
        sleepUntil(gp.plannedNs);
        runStep(step, gp);
        ++step;
        gp = mClock.nextAfter(gp.plannedNs);
    }
    flushReservoir();
    mC.stepCpuAtExitNs.store(clockNs(CLOCK_THREAD_CPUTIME_ID));
}

std::size_t Stub::takeInbox(std::int64_t step, int seq)
{
    std::vector<NewRequest> reqs;
    std::vector<std::uint64_t> cancels;
    {
        std::lock_guard<std::mutex> lock(mInbox.mu);
        reqs.swap(mInbox.requests);
        cancels.swap(mInbox.cancels);
    }
    int const k = mClock.tokensPerStep(seq, mOpt.tokensPerStep);
    for (auto& r : reqs)
    {
        Active a;
        a.seq = mNextSeq++;
        a.clientId = r.clientId;
        a.maxNew = r.maxNew;
        a.k = k;
        a.firstK = mOpt.firstStepTokens > 0 ? mOpt.firstStepTokens : k;
        a.takeStep = step;
        a.takeSeq = seq;
        a.raw = std::move(r.raw);
        mActive.push_back(std::move(a));
        mByClient[mActive.back().clientId] = &mActive.back();
    }
    mC.queued.fetch_sub(static_cast<std::int64_t>(reqs.size()));
    mC.taken.fetch_add(reqs.size());
    // S-NX cancels finish on this step, before the others advance; set semantics, ascending request number.
    std::vector<Active*> hit;
    for (auto cid : cancels)
    {
        auto const it = mByClient.find(cid);
        if (it != mByClient.end() && !it->second->done && std::find(hit.begin(), hit.end(), it->second) == hit.end())
        {
            hit.push_back(it->second);
        }
    }
    std::sort(hit.begin(), hit.end(), [](Active const* a, Active const* b) { return a->seq < b->seq; });
    for (Active* a : hit)
    {
        a->done = true;
        mElems.push_back({a->seq, a->clientId, a->unreleased, szr::ShapeState::kCancelled, a->tokI - a->unreleased});
        mMeta.push_back({a->seq, a->clientId, a->iter, szr::ShapeState::kCancelled, a->unreleased,
            a->tokI - a->unreleased, a->takeStep, a->takeSeq, a->k, a->firstK, a->maxNew});
        mElemReq.emplace_back(a->seq, a->raw);
        a->unreleased = 0;
    }
    mC.cancelsApplied.fetch_add(hit.size());
    mC.cancelled.fetch_add(hit.size());
    return reqs.size();
}

void Stub::runStep(std::int64_t step, szr::GridPoint const& gp)
{
    std::int64_t const t0 = monoNs();
    std::int64_t const lag = t0 - gp.plannedNs;
    std::int64_t const behind = gp.beatNs > 0 && lag > 0 ? lag / gp.beatNs : 0;
    auto& tier = mTiers[gp.seq];
    ++tier.steps;
    tier.maxBehind = std::max(tier.maxBehind, behind);
    if (tier.firstPlannedNs < 0)
    {
        tier.firstPlannedNs = gp.plannedNs;
    }
    tier.lastPlannedNs = gp.plannedNs;
    mMaxBehind = std::max(mMaxBehind, behind);
    atomicMax(mC.winMaxBehind, behind);
    atomicMax(mC.winMaxWakeLagNs, lag);
    mC.lastBehind.store(behind);
    mC.tierSeq.store(gp.seq);
    mC.steps.fetch_add(1);
    if (lag >= gp.beatNs)
    {
        mC.lateSteps.fetch_add(1);
        ++tier.lateSteps;
    }
    mElems.clear();
    mMeta.clear();
    mElemReq.clear();
    takeInbox(step, gp.seq);
    std::uint64_t tokens = 0;
    std::uint64_t finished = 0;
    for (auto& a : mActive)
    {
        if (a.done)
        {
            continue;
        }
        std::int64_t const want = a.iter == 0 ? a.firstK : a.k;
        auto const n = static_cast<int>(std::min<std::int64_t>(want, a.maxNew - a.produced));
        a.iter += 1;
        if (n > 0)
        {
            a.tokI += n;
            a.produced += n;
            a.unreleased += n;
            tokens += static_cast<std::uint64_t>(n);
        }
        bool const fin = a.produced >= a.maxNew;
        if (a.iter == 1 || fin || a.iter % mStreamInterval == 0)
        {
            auto const state = fin ? szr::ShapeState::kLength : szr::ShapeState::kGenerating;
            mElems.push_back({a.seq, a.clientId, a.unreleased, state, a.tokI - a.unreleased});
            mMeta.push_back({a.seq, a.clientId, a.iter, state, a.unreleased, a.tokI - a.unreleased, a.takeStep,
                a.takeSeq, a.k, a.firstK, a.maxNew});
            mElemReq.emplace_back(a.seq, a.raw);
            a.unreleased = 0;
        }
        if (fin)
        {
            a.done = true;
            ++finished;
        }
    }
    for (auto it = mActive.begin(); it != mActive.end();)
    {
        if (it->done)
        {
            mByClient.erase(it->clientId);
            it = mActive.erase(it);
        }
        else
        {
            ++it;
        }
    }
    mC.active.store(static_cast<std::int64_t>(mActive.size()));
    mC.tokens.fetch_add(tokens);
    mC.finished.fetch_add(finished);
    busyFor(mOpt.busyNsPerStep);
    if (!mElems.empty())
    {
        emitFrames(step, gp);
    }
}

void Stub::emitFrames(std::int64_t step, szr::GridPoint const& gp)
{
    mPolicy.split(mElems.size(), mSizes);
    std::size_t begin = 0;
    std::uint64_t planned = 0;
    for (auto const m : mSizes)
    {
        sendFrame(step, gp, begin, begin + m);
        begin += m;
        ++planned;
    }
    std::int64_t const w = (gp.plannedNs - mStartMono) / (static_cast<std::int64_t>(mOpt.reportIntervalMs) * 1'000'000);
    std::lock_guard<std::mutex> lock(mWinMu);
    mPlannedByWin[w] += planned;
}

void Stub::sendFrame(std::int64_t step, szr::GridPoint const& gp, std::size_t begin, std::size_t end)
{
    std::uint64_t const frameSeq = mFrameSeq++;
    auto& tier = mTiers[gp.seq];
    // Sampling is decided before assembly so that the debug corruption lands in exactly the sampled frames.
    bool const sys = !mOpt.dumpDir.empty() && mOpt.dumpEvery > 0 && frameSeq % mOpt.dumpEvery == 0;
    std::size_t resSlot = SIZE_MAX;
    if (!mOpt.dumpDir.empty() && mOpt.dumpReservoir > 0)
    {
        if (gp.seq != mResSeq)
        {
            flushReservoir();
            mResSeq = gp.seq;
            mResSeen = 0;
        }
        ++mResSeen;
        if (mReservoir.size() < mOpt.dumpReservoir)
        {
            resSlot = mReservoir.size();
        }
        else
        {
            std::uint64_t const j = mRng() % mResSeen;
            if (j < mOpt.dumpReservoir)
            {
                resSlot = static_cast<std::size_t>(j);
            }
        }
    }
    bool const sampled = sys || resSlot != SIZE_MAX;
    bool const corrupt = sampled && mOpt.corruptClientId;
    if (corrupt)
    {
        mElems[begin].clientId ^= 1U;
    }
    bool missed = false;
    try
    {
        mAssembler.assemble(std::span<szr::ElementSpec const>(mElems.data() + begin, end - begin), mBuf);
    }
    catch (std::out_of_range const&)
    {
        missed = true;
    }
    if (corrupt)
    {
        mElems[begin].clientId ^= 1U;
    }
    if (missed)
    {
        mC.templateMisses.fetch_add(1);
        return;
    }
    auto const mac = mFrame.mac(mBuf);
    mBuf.append(reinterpret_cast<char const*>(mac.data()), mac.size());
    busyFor(mOpt.busyNsPerFrame);
    std::int64_t const s0 = monoNs();
    try
    {
        mPush.send(zmq::buffer(mBuf), zmq::send_flags::none);
    }
    catch (zmq::error_t const&)
    {
        mC.sendErrors.fetch_add(1);
        return;
    }
    std::int64_t const s1 = monoNs();
    mC.sendBlockNs.fetch_add(s1 - s0);
    std::size_t const n = end - begin;
    std::uint64_t finals = 0;
    for (std::size_t i = begin; i < end; ++i)
    {
        finals += mElems[i].state != szr::ShapeState::kGenerating ? 1 : 0;
    }
    mC.frames.fetch_add(1);
    mC.responses.fetch_add(n);
    mC.finalResponses.fetch_add(finals);
    mC.bytes.fetch_add(mBuf.size());
    std::int64_t const frameLag = s1 - gp.plannedNs;
    atomicMax(mC.winMaxFrameLagNs, frameLag);
    mC.winFrameLagSumNs.fetch_add(frameLag);
    mC.winFrameLagN.fetch_add(1);
    ++tier.frames;
    tier.responses += n;
    tier.maxFrameLagNs = std::max(tier.maxFrameLagNs, frameLag);
    if (tier.firstSentNs < 0)
    {
        tier.firstSentNs = s1;
    }
    tier.lastSentNs = s1;
    ++mFrameSizeHist[n];
    {
        std::int64_t const w = (s1 - mStartMono) / (static_cast<std::int64_t>(mOpt.reportIntervalMs) * 1'000'000);
        std::lock_guard<std::mutex> lock(mWinMu);
        mSentByWin[w] += 1;
    }
    if (!sampled)
    {
        return;
    }
    DumpRecord rec;
    rec.frameSeq = frameSeq;
    rec.step = static_cast<std::uint64_t>(step);
    rec.plannedNs = gp.plannedNs;
    rec.sentNs = s1;
    rec.seq = gp.seq;
    rec.systematic = sys;
    rec.reservoir = resSlot != SIZE_MAX;
    rec.corrupted = mOpt.corruptClientId;
    rec.frame = mBuf;
    rec.elems.assign(
        mMeta.begin() + static_cast<std::ptrdiff_t>(begin), mMeta.begin() + static_cast<std::ptrdiff_t>(end));
    rec.requests.assign(
        mElemReq.begin() + static_cast<std::ptrdiff_t>(begin), mElemReq.begin() + static_cast<std::ptrdiff_t>(end));
    if (rec.reservoir)
    {
        DumpRecord copy = rec;
        if (resSlot == mReservoir.size())
        {
            mReservoir.push_back(std::move(copy));
        }
        else
        {
            mReservoir[resSlot] = std::move(copy);
        }
    }
    if (sys)
    {
        std::lock_guard<std::mutex> lock(mDumps.mu);
        mDumps.records.push_back(std::move(rec));
    }
}

void Stub::flushReservoir()
{
    if (mReservoir.empty())
    {
        return;
    }
    std::lock_guard<std::mutex> lock(mDumps.mu);
    for (auto& r : mReservoir)
    {
        if (!r.systematic) // already queued as a systematic sample
        {
            mDumps.records.push_back(std::move(r));
        }
    }
    mReservoir.clear();
}

void Stub::reportLoop()
{
    pthread_setname_np(pthread_self(), "szr-report");
    std::ofstream out;
    if (!mOpt.report.empty())
    {
        out.open(mOpt.report, std::ios::out | std::ios::trunc);
    }
    std::int64_t const periodNs = static_cast<std::int64_t>(mOpt.reportIntervalMs) * 1'000'000;
    std::int64_t next = mStartMono + periodNs;
    while (!mStopReport.load())
    {
        while (!mStopReport.load() && monoNs() < next)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min(20, mOpt.reportIntervalMs)));
            drainDumps();
        }
        if (out.is_open())
        {
            writeReportLine(out, monoNs());
        }
        next += periodNs;
    }
    if (out.is_open())
    {
        writeReportLine(out, monoNs());
    }
    drainDumps();
}

void Stub::writeReportLine(std::ofstream& out, std::int64_t nowMono)
{
    static std::int64_t lastMono = 0, lastStepCpu = 0, lastRecvCpu = 0, lastProcCpu = 0;
    static std::uint64_t lastFrames = 0, lastResponses = 0;
    if (lastMono == 0)
    {
        lastMono = mStartMono;
    }
    std::int64_t const stepCpu = mStep.joinable() ? threadCpuNs(mStep) : mC.stepCpuAtExitNs.load();
    std::int64_t const recvCpu = mRecv.joinable() ? threadCpuNs(mRecv) : mC.recvCpuAtExitNs.load();
    std::int64_t const procCpu = clockNs(CLOCK_PROCESS_CPUTIME_ID);
    std::int64_t const dt = std::max<std::int64_t>(1, nowMono - lastMono);
    auto const frames = mC.frames.load();
    auto const responses = mC.responses.load();
    // Planned vs sent frames of the window that closed two windows ago (steps of a lagging replay land late).
    std::int64_t const periodNs = static_cast<std::int64_t>(mOpt.reportIntervalMs) * 1'000'000;
    std::int64_t const w = (nowMono - mStartMono) / periodNs - 2;
    std::uint64_t plannedW = 0, sentW = 0;
    {
        std::lock_guard<std::mutex> lock(mWinMu);
        if (auto it = mPlannedByWin.find(w); it != mPlannedByWin.end())
        {
            plannedW = it->second;
        }
        if (auto it = mSentByWin.find(w); it != mSentByWin.end())
        {
            sentW = it->second;
        }
        mPlannedByWin.erase(mPlannedByWin.begin(), mPlannedByWin.lower_bound(w));
        mSentByWin.erase(mSentByWin.begin(), mSentByWin.lower_bound(w));
    }
    auto const lagN = mC.winFrameLagN.exchange(0);
    auto const lagSum = mC.winFrameLagSumNs.exchange(0);
    nlohmann::json j;
    j["schema"] = "capkit.szr_report/1";
    j["t_mono_ns"] = nowMono;
    j["t_wall_ns"] = wallNs();
    j["dt_ns"] = dt;
    j["tier_seq"] = mC.tierSeq.load();
    j["counters"] = {{"request_frames", mC.requestFrames.load()}, {"bad_hmac", mC.badHmac.load()},
        {"decode_errors", mC.decodeErrors.load()}, {"requests", mC.requests.load()},
        {"bad_max_tokens", mC.badMaxTokens.load()}, {"cancels", mC.cancels.load()},
        {"cancels_applied", mC.cancelsApplied.load()}, {"none_requests", mC.noneRequests.load()},
        {"unknown_requests", mC.unknownRequests.load()}, {"steps", mC.steps.load()},
        {"late_steps", mC.lateSteps.load()}, {"idle_restarts", mC.idleRestarts.load()}, {"taken", mC.taken.load()},
        {"finished", mC.finished.load()}, {"cancelled", mC.cancelled.load()}, {"frames", frames},
        {"responses", responses}, {"final_responses", mC.finalResponses.load()}, {"tokens", mC.tokens.load()},
        {"bytes", mC.bytes.load()}, {"send_errors", mC.sendErrors.load()},
        {"template_misses", mC.templateMisses.load()}, {"dumped_frames", mC.dumpedFrames.load()},
        {"send_block_ns", mC.sendBlockNs.load()}, {"recv_work_cpu_ns", mC.recvWorkCpuNs.load()},
        {"recv_wakeups", mC.recvWakeups.load()}};
    j["state"] = {{"active", mC.active.load()}, {"queued", mC.queued.load()}};
    j["window"] = {{"frames", frames - lastFrames}, {"responses", responses - lastResponses},
        {"frame_rate", static_cast<double>(frames - lastFrames) * 1e9 / static_cast<double>(dt)},
        {"response_rate", static_cast<double>(responses - lastResponses) * 1e9 / static_cast<double>(dt)}};
    j["rate_check"] = {{"window_index", w}, {"frames_planned", plannedW}, {"frames_sent", sentW}};
    j["lag"] = {{"steps_behind_last", mC.lastBehind.load()}, {"steps_behind_max", mC.winMaxBehind.exchange(0)},
        {"wake_lag_ns_max", mC.winMaxWakeLagNs.exchange(0)}, {"frame_lag_ns_max", mC.winMaxFrameLagNs.exchange(0)},
        {"frame_lag_ns_mean", lagN ? lagSum / static_cast<std::int64_t>(lagN) : 0}};
    j["cpu"] = {{"step_thread_ns", stepCpu}, {"recv_thread_ns", recvCpu}, {"process_ns", procCpu},
        {"step_cores", static_cast<double>(stepCpu - lastStepCpu) / static_cast<double>(dt)},
        {"recv_cores", static_cast<double>(recvCpu - lastRecvCpu) / static_cast<double>(dt)},
        {"process_cores", static_cast<double>(procCpu - lastProcCpu) / static_cast<double>(dt)}};
    out << j.dump() << '\n';
    out.flush();
    lastMono = nowMono;
    lastStepCpu = stepCpu;
    lastRecvCpu = recvCpu;
    lastProcCpu = procCpu;
    lastFrames = frames;
    lastResponses = responses;
}

void Stub::openDump()
{
    auto const& d = mOpt.dumpDir;
    mDumpFramesBin.open(d + "/frames.bin", std::ios::binary | std::ios::trunc);
    mDumpFramesIdx.open(d + "/frames.jsonl", std::ios::trunc);
    mDumpReqBin.open(d + "/requests.bin", std::ios::binary | std::ios::trunc);
    mDumpReqIdx.open(d + "/requests.jsonl", std::ios::trunc);
    if (!mDumpFramesBin || !mDumpFramesIdx || !mDumpReqBin || !mDumpReqIdx)
    {
        throw std::runtime_error("cannot open dump files under " + d);
    }
    nlohmann::json meta;
    meta["schema"] = "capkit.szr_dump/1";
    meta["templates_sha256"] = mTemplates.sha256();
    meta["token_ids"] = mOpt.tokenIds;
    meta["stream_interval"] = mStreamInterval;
    meta["tokens_per_step"] = mOpt.tokensPerStep;
    meta["first_step_tokens"] = mOpt.firstStepTokens;
    meta["max_seq_len"] = mOpt.maxSeqLen;
    meta["dump_every"] = mOpt.dumpEvery;
    meta["dump_reservoir"] = mOpt.dumpReservoir;
    meta["debug_corrupt_client_id"] = mOpt.corruptClientId;
    meta["start_mono_ns"] = mStartMono;
    writeFileAtomic(d + "/dump_meta.json", meta.dump(1) + "\n");
}

void Stub::drainDumps()
{
    std::deque<DumpRecord> recs;
    {
        std::lock_guard<std::mutex> lock(mDumps.mu);
        recs.swap(mDumps.records);
    }
    for (auto& r : recs)
    {
        nlohmann::json elems = nlohmann::json::array();
        for (auto const& e : r.elems)
        {
            elems.push_back({e.reqSeq, e.clientId, e.iter, szr::toString(e.state), e.nTokens, e.firstTokenIndex,
                e.takeStep, e.takeSeq, e.k, e.firstK, e.maxNew});
        }
        for (auto const& [seq, raw] : r.requests)
        {
            if (raw && mDumpedReqs.insert(seq).second)
            {
                mDumpReqBin.write(raw->data(), static_cast<std::streamsize>(raw->size()));
                mDumpReqIdx << nlohmann::json{{"req_seq", seq}, {"offset", mDumpReqOff}, {"length", raw->size()}}.dump()
                            << '\n';
                mDumpReqOff += raw->size();
            }
        }
        mDumpFramesBin.write(r.frame.data(), static_cast<std::streamsize>(r.frame.size()));
        nlohmann::json idx = {{"frame_seq", r.frameSeq}, {"step", r.step}, {"planned_ns", r.plannedNs},
            {"sent_ns", r.sentNs}, {"tier_seq", r.seq}, {"systematic", r.systematic}, {"reservoir", r.reservoir},
            {"corrupted", r.corrupted}, {"offset", mDumpFramesOff}, {"length", r.frame.size()}, {"elements", elems}};
        mDumpFramesIdx << idx.dump() << '\n';
        mDumpFramesOff += r.frame.size();
        mC.dumpedFrames.fetch_add(1);
    }
    if (!recs.empty())
    {
        mDumpFramesBin.flush();
        mDumpFramesIdx.flush();
        mDumpReqBin.flush();
        mDumpReqIdx.flush();
    }
}

nlohmann::json Stub::summaryJson()
{
    nlohmann::json j;
    j["schema"] = "capkit.szr_summary/1";
    j["pid"] = static_cast<long>(getpid());
    j["start_mono_ns"] = mStartMono;
    j["start_wall_ns"] = mStartWall;
    j["end_mono_ns"] = monoNs();
    j["templates_sha256"] = mTemplates.sha256();
    j["stream_interval"] = mStreamInterval;
    j["counters"] = {{"request_frames", mC.requestFrames.load()}, {"bad_hmac", mC.badHmac.load()},
        {"decode_errors", mC.decodeErrors.load()}, {"requests", mC.requests.load()},
        {"bad_max_tokens", mC.badMaxTokens.load()}, {"cancels", mC.cancels.load()},
        {"cancels_applied", mC.cancelsApplied.load()}, {"none_requests", mC.noneRequests.load()},
        {"unknown_requests", mC.unknownRequests.load()}, {"steps", mC.steps.load()},
        {"late_steps", mC.lateSteps.load()}, {"idle_restarts", mC.idleRestarts.load()}, {"taken", mC.taken.load()},
        {"finished", mC.finished.load()}, {"cancelled", mC.cancelled.load()}, {"frames", mC.frames.load()},
        {"responses", mC.responses.load()}, {"final_responses", mC.finalResponses.load()}, {"tokens", mC.tokens.load()},
        {"bytes", mC.bytes.load()}, {"send_errors", mC.sendErrors.load()},
        {"template_misses", mC.templateMisses.load()}, {"dumped_frames", mC.dumpedFrames.load()},
        {"send_block_ns", mC.sendBlockNs.load()}, {"recv_work_cpu_ns", mC.recvWorkCpuNs.load()},
        {"recv_wakeups", mC.recvWakeups.load()}, {"active_at_exit", mC.active.load()},
        {"queued_at_exit", mC.queued.load()}};
    j["max_steps_behind"] = mMaxBehind;
    nlohmann::json tiers = nlohmann::json::object();
    for (auto const& [seq, t] : mTiers)
    {
        double const plannedSpan = static_cast<double>(t.lastPlannedNs - t.firstPlannedNs);
        double const sentSpan = static_cast<double>(t.lastSentNs - t.firstSentNs);
        tiers[std::to_string(seq)] = {{"steps", t.steps}, {"late_steps", t.lateSteps}, {"frames", t.frames},
            {"responses", t.responses}, {"max_steps_behind", t.maxBehind}, {"max_frame_lag_ns", t.maxFrameLagNs},
            {"planned_span_ns", t.lastPlannedNs - t.firstPlannedNs}, {"sent_span_ns", t.lastSentNs - t.firstSentNs},
            {"sent_over_planned_span", plannedSpan > 0 ? sentSpan / plannedSpan : 0.0}};
    }
    j["tiers"] = tiers;
    nlohmann::json hist = nlohmann::json::array();
    for (auto const& [size, count] : mFrameSizeHist)
    {
        hist.push_back({size, count});
    }
    j["frame_size_hist"] = hist;
    j["cpu"] = {{"process_ns", clockNs(CLOCK_PROCESS_CPUTIME_ID)}, {"step_thread_ns", mC.stepCpuAtExitNs.load()},
        {"recv_thread_ns", mC.recvCpuAtExitNs.load()}};
    return j;
}

std::atomic<bool> gParentGone{false};

std::string readHexKey(Options const& o)
{
    if (!o.hmacKeyFile.empty())
    {
        return trim(readFile(o.hmacKeyFile));
    }
    char const* v = std::getenv(o.hmacKeyEnv.c_str());
    if (v == nullptr)
    {
        usageError("no HMAC key: set " + o.hmacKeyEnv + " or pass --hmac-key-file");
    }
    std::string key = trim(v);
    ::unsetenv(o.hmacKeyEnv.c_str());
    return key;
}

} // namespace

int main(int argc, char** argv)
{
    Options opt = parseOptions(argc, argv);
    pid_t const parent = getppid();
    if (opt.exitWithParent)
    {
        prctl(PR_SET_PDEATHSIG, SIGTERM);
    }
    if (!opt.cpus.empty())
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : opt.cpus)
        {
            CPU_SET(c, &set);
        }
        if (sched_setaffinity(0, sizeof(set), &set) != 0)
        {
            std::cerr << "szr: sched_setaffinity failed: " << std::strerror(errno) << "\n";
            return 3;
        }
    }
    // Signals are taken by the main thread only (sigtimedwait); every other thread inherits the mask.
    sigset_t sigs;
    sigemptyset(&sigs);
    sigaddset(&sigs, SIGTERM);
    sigaddset(&sigs, SIGINT);
    pthread_sigmask(SIG_BLOCK, &sigs, nullptr);
    try
    {
        std::string const key = readHexKey(opt);
        auto const templates = szr::TemplateSet::fromJson(readFile(opt.templates));
        auto clock = opt.timetable.empty() ? szr::StepClock(opt.beatNs, monoNs())
                                           : szr::StepClock::fromTimetableJson(readFile(opt.timetable));
        std::vector<int> ks{opt.tokensPerStep};
        if (!opt.timetable.empty())
        {
            auto const tt = nlohmann::json::parse(readFile(opt.timetable));
            for (auto const& [seq, k] : tt.at("k_of_tier").items())
            {
                ks.push_back(k.get<int>());
            }
        }
        Stub stub(opt, key, templates, std::move(clock));
        int const need = stub.requiredTokens(ks);
        for (int n = 0; n <= need; ++n)
        {
            for (auto st : {szr::ShapeState::kGenerating, szr::ShapeState::kLength, szr::ShapeState::kCancelled})
            {
                // A response that is not a cancellation always carries at least one new token.
                if (n == 0 && st != szr::ShapeState::kCancelled)
                {
                    continue;
                }
                if (templates.find(n, st) == nullptr)
                {
                    throw std::runtime_error("templates lack the shape " + std::to_string(n) + "/" + szr::toString(st)
                        + " this plan needs (prepare with --nmax >= " + std::to_string(need) + ")");
                }
            }
        }
        stub.bindSockets();
        stub.start();
        if (!opt.readyFile.empty())
        {
            nlohmann::json ready = {{"schema", "capkit.szr_ready/1"}, {"pid", static_cast<long>(getpid())},
                {"request_addr", opt.requestAddr}, {"result_addr", opt.resultAddr},
                {"templates_sha256", templates.sha256()}, {"required_tokens", need}, {"start_mono_ns", monoNs()}};
            writeFileAtomic(opt.readyFile, ready.dump(1) + "\n");
        }
        std::int64_t const deadline = opt.durationS > 0 ? monoNs() + static_cast<std::int64_t>(opt.durationS * 1e9) : 0;
        int sig = 0;
        while (true)
        {
            timespec const ts{0, 200'000'000};
            sig = sigtimedwait(&sigs, nullptr, &ts);
            if (sig > 0)
            {
                break;
            }
            if (deadline != 0 && monoNs() >= deadline)
            {
                break;
            }
            if (opt.exitWithParent && getppid() != parent)
            {
                gParentGone.store(true);
                break;
            }
        }
        stub.stop();
        if (!opt.summary.empty())
        {
            auto s = stub.summaryJson();
            s["exit"] = {{"signal", sig > 0 ? sig : 0}, {"parent_gone", gParentGone.load()}};
            writeFileAtomic(opt.summary, s.dump(1) + "\n");
        }
        auto const& c = stub.counters();
        std::cerr << "szr: exit requests=" << c.requests.load() << " frames=" << c.frames.load()
                  << " responses=" << c.responses.load() << " template_misses=" << c.templateMisses.load() << "\n";
        return c.templateMisses.load() == 0 && c.sendErrors.load() == 0 ? 0 : 4;
    }
    catch (std::exception const& e)
    {
        std::cerr << "szr: fatal: " << e.what() << "\n";
        return 3;
    }
}
