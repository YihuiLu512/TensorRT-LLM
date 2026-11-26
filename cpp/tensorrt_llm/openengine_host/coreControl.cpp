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

#include "tensorrt_llm/openengine_host/coreControl.h"

#include "tensorrt_llm/openengine_host/coreCapability.h"
#include "tensorrt_llm/openengine_host/coreRuntime.h"
#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/hostServices.h"
#include "tensorrt_llm/openengine_host/oehost_adapter.hpp"

#include "openengine/v1/openengine.grpc.pb.h"

#include <google/protobuf/struct.pb.h>
#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_set>
#include <vector>

namespace tensorrt_llm::oehost
{

namespace oe = openengine::v1;

namespace
{

constexpr char const* kLoraUnsupported
    = "LoRA is not supported: the engine was started without lora_config or with several serve frontends";
constexpr char const* kSubscribeKvUnsupported
    = "SubscribeKvEvents is not implemented; use GetKvEventSources and subscribe directly over ZMQ";
constexpr char const* kCounterReceived = "trtllm.counters.generate_received";
constexpr char const* kCounterAccepted = "trtllm.counters.generate_accepted";
constexpr std::chrono::milliseconds kCancelWait{2000};

template <typename Response>
class FinishedWriter final : public grpc::ServerWriteReactor<Response>
{
public:
    explicit FinishedWriter(grpc::Status status)
    {
        this->Finish(std::move(status));
    }

    void OnDone() override
    {
        delete this;
    }
};

std::string randomHex(std::size_t bytes)
{
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    std::string out;
    out.reserve(bytes * 2);
    char buf[3];
    for (std::size_t i = 0; i < bytes; ++i)
    {
        std::snprintf(buf, sizeof(buf), "%02x", static_cast<unsigned>(rng() & 0xff));
        out += buf;
    }
    return out;
}

std::int64_t unixNanos()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

oe::HealthCheck makeCheck(char const* name, oe::HealthState state, std::string message)
{
    oe::HealthCheck c;
    c.set_name(name);
    c.set_state(state);
    c.set_message(std::move(message));
    return c;
}

} // namespace

class CoreControlService;

struct CoreControl::Impl
{
    Impl(CoreControlConfig cfg, CoreRuntime* rt, EngineControlFn engineFn, GoneHandler gone);
    Impl(Impl const&) = delete;
    Impl& operator=(Impl const&) = delete;

    ~Impl()
    {
        // shutdown() joins the probe and no probe starts after it; a thread left here would std::terminate.
        if (probeThread.joinable())
        {
            probeThread.join();
        }
    }

    using LoadDone = std::function<void(bool handled, grpc::Status const&, oe::LoadInfo const&)>;

    //! Calls the engine's Control method; done(status, reply) unless the engine does not handle it (returns false).
    template <typename Response, typename Done>
    bool callEngine(char const* method, google::protobuf::Message const& request,
        grpc::CallbackServerContext const* server, Done done)
    {
        if (!engine)
        {
            return false;
        }
        std::int64_t deadline = 0;
        if (server != nullptr && server->deadline() != std::chrono::system_clock::time_point::max())
        {
            deadline
                = std::chrono::duration_cast<std::chrono::nanoseconds>(server->deadline().time_since_epoch()).count();
        }
        return engine(method, request.SerializeAsString(), deadline,
            [done = std::move(done)](int code, std::string reply, std::string error) mutable
            {
                Response response;
                if (code == 0 && !response.ParseFromString(reply))
                {
                    done(grpc::Status(grpc::StatusCode::INTERNAL, "the engine's reply could not be parsed"), response);
                    return;
                }
                done(grpc::Status(static_cast<grpc::StatusCode>(code), error), response);
            });
    }

    bool track(grpc::ClientContext* ctx);
    void untrack(grpc::ClientContext* ctx);
    void cancelCalls();
    void refresh();
    std::uint32_t runningRequests() const;
    void localLoad(oe::LoadInfo& out, bool includePerRank) const;
    void engineLoad(grpc::CallbackServerContext const* server, LoadDone done);
    void runProbe(std::string model, std::function<void(oe::HealthCheck const&)> done);
    oe::HealthCheck probeOnce(std::string const& model);

    CoreControlConfig config;
    CoreRuntime* runtime;
    EngineControlFn engine;
    GoneHandler onGone;
    HostServices* services = nullptr;
    std::unique_ptr<CoreControlService> service;

    std::recursive_mutex callsMutex;
    std::condition_variable_any callsCv;
    std::unordered_set<grpc::ClientContext*> calls;
    bool callsClosed = false;

    mutable std::mutex stateMutex;
    bool ready = false;
    bool draining = false;
    bool gone = false;
    std::string goneReason;
    std::string goneMessage;
    bool engineHealthy = true;
    int publishedServing = -1; // -1: nothing published yet
    int publishedLiveness = -1;

    std::mutex loadMutex;
    bool loadValid = false;
    std::chrono::steady_clock::time_point loadExpires;
    bool loadHandled = false;
    grpc::Status loadStatus;
    oe::LoadInfo loadInfo;
    bool loadFetching = false;
    std::vector<LoadDone> loadWaiters;

    std::mutex probeMutex;
    bool probeRunning = false;
    std::vector<std::function<void(oe::HealthCheck const&)>> probeWaiters;
    std::thread probeThread;
    bool shutDown = false;
};

class CoreControlService final : public oe::Control::CallbackService
{
public:
    explicit CoreControlService(CoreControl::Impl* impl)
        : mImpl(impl)
    {
    }

    grpc::ServerUnaryReactor* GetServerInfo(
        grpc::CallbackServerContext* ctx, oe::GetServerInfoRequest const* request, oe::ServerInfo* response) override
    {
        nameGrpcThreadOnce();
        auto* reactor = ctx->DefaultReactor();
        bool const handled = mImpl->callEngine<oe::ServerInfo>(OEH_CONTROL_GET_SERVER_INFO, *request, ctx,
            [reactor, response](grpc::Status const& status, oe::ServerInfo& info)
            {
                if (status.ok())
                {
                    intersectServerInfoWithCore(info);
                    response->Swap(&info);
                }
                reactor->Finish(status);
            });
        if (!handled)
        {
            reactor->Finish(notProvided(OEH_CONTROL_GET_SERVER_INFO));
        }
        return reactor;
    }

    grpc::ServerUnaryReactor* GetModelInfo(
        grpc::CallbackServerContext* ctx, oe::GetModelInfoRequest const* request, oe::ModelInfo* response) override
    {
        nameGrpcThreadOnce();
        auto* reactor = ctx->DefaultReactor();
        bool const handled = mImpl->callEngine<oe::ModelInfo>(OEH_CONTROL_GET_MODEL_INFO, *request, ctx,
            [reactor, response](grpc::Status const& status, oe::ModelInfo& info)
            {
                if (status.ok())
                {
                    intersectModelInfoWithCore(info);
                    response->Swap(&info);
                }
                reactor->Finish(status);
            });
        if (!handled)
        {
            reactor->Finish(notProvided(OEH_CONTROL_GET_MODEL_INFO));
        }
        return reactor;
    }

    grpc::ServerUnaryReactor* GetLoad(
        grpc::CallbackServerContext* ctx, oe::GetLoadRequest const* request, oe::LoadInfo* response) override
    {
        nameGrpcThreadOnce();
        auto* reactor = ctx->DefaultReactor();
        bool const perRank = request->include_per_rank();
        auto* impl = mImpl;
        mImpl->engineLoad(ctx,
            [impl, reactor, response, perRank](bool handled, grpc::Status const& status, oe::LoadInfo const& engine)
            {
                if (handled && !status.ok())
                {
                    reactor->Finish(status); // UNAVAILABLE etc. exactly as the engine side reports it
                    return;
                }
                if (handled)
                {
                    response->CopyFrom(engine);
                }
                impl->localLoad(*response, perRank);
                reactor->Finish(grpc::Status::OK);
            });
        return reactor;
    }

    grpc::ServerUnaryReactor* Health(
        grpc::CallbackServerContext* ctx, oe::HealthRequest const* request, oe::HealthResponse* response) override
    {
        nameGrpcThreadOnce();
        auto* reactor = ctx->DefaultReactor();
        auto* impl = mImpl;
        bool const probe = request->include_inference_probe();
        std::string const model = request->model().empty() ? mImpl->config.probeModel : request->model();
        // Combines the engine's model check with this host's state and finishes (after the probe, if asked).
        auto complete = [impl, reactor, response, probe, model](bool engineReady, std::string engineMessage)
        {
            std::string notReady;
            {
                std::lock_guard<std::mutex> lock(impl->stateMutex);
                if (impl->runtime != nullptr && impl->runtime->isEngineDead())
                {
                    notReady = "the engine is shut down";
                }
                else if (impl->gone)
                {
                    notReady = impl->goneMessage;
                }
                else if (impl->draining)
                {
                    notReady = "trtllm-openengine-host is shutting down";
                }
                else if (!impl->ready)
                {
                    notReady = "trtllm-openengine-host is starting";
                }
            }
            if (!engineReady)
            {
                notReady = std::move(engineMessage);
            }
            *response->add_checks() = makeCheck("grpc", oe::HEALTH_STATE_READY, "serving");
            *response->add_checks() = notReady.empty() ? makeCheck("model", oe::HEALTH_STATE_READY, engineMessage)
                                                       : makeCheck("model", oe::HEALTH_STATE_NOT_READY, notReady);
            auto finish = [reactor, response]
            {
                response->set_state(oe::HEALTH_STATE_READY);
                for (auto const& c : response->checks())
                {
                    if (c.state() != oe::HEALTH_STATE_READY)
                    {
                        response->set_state(c.state());
                        break;
                    }
                }
                reactor->Finish(grpc::Status::OK);
            };
            if (!probe)
            {
                finish();
                return;
            }
            impl->runProbe(model,
                [response, finish](oe::HealthCheck const& check)
                {
                    *response->add_checks() = check;
                    finish();
                });
        };
        oe::HealthRequest forwarded;
        forwarded.set_model(request->model());
        bool const handled = mImpl->callEngine<oe::HealthResponse>(OEH_CONTROL_HEALTH, forwarded, ctx,
            [complete](grpc::Status const& status, oe::HealthResponse& engine)
            {
                if (!status.ok())
                {
                    complete(false, status.error_message());
                    return;
                }
                for (auto const& c : engine.checks())
                {
                    if (c.name() == "model")
                    {
                        complete(c.state() == oe::HEALTH_STATE_READY, c.message());
                        return;
                    }
                }
                complete(false, "the engine reported no model check");
            });
        if (!handled)
        {
            complete(true, model);
        }
        return reactor;
    }

    grpc::ServerUnaryReactor* Abort(
        grpc::CallbackServerContext* ctx, oe::AbortRequest const* request, oe::AbortResponse* response) override
    {
        nameGrpcThreadOnce();
        auto* reactor = ctx->DefaultReactor();
        auto* runtime = mImpl->runtime;
        switch (request->target_case())
        {
        case oe::AbortRequest::kRequestId:
        {
            // An already-finished or never-seen request is not an error (the Python host's contract).
            auto const result
                = runtime != nullptr ? runtime->abort(request->request_id()) : CoreRuntime::AbortResult::kNotFound;
            if (result == CoreRuntime::AbortResult::kFailed)
            {
                reactor->Finish(grpc::Status(grpc::StatusCode::INTERNAL,
                    "failed to send the cancel request for '" + request->request_id() + "' to the engine"));
                return reactor;
            }
            response->set_status(result == CoreRuntime::AbortResult::kAborted ? oe::ABORT_STATUS_ABORTED
                                                                              : oe::ABORT_STATUS_ALREADY_FINISHED);
            response->set_message(request->request_id());
            reactor->Finish(grpc::Status::OK);
            return reactor;
        }
        case oe::AbortRequest::kAllRequests:
        {
            auto const result = runtime != nullptr ? runtime->abortAll() : CoreRuntime::AbortAllResult{};
            if (result.failed > 0)
            {
                reactor->Finish(grpc::Status(grpc::StatusCode::INTERNAL,
                    "aborted " + std::to_string(result.aborted) + " request(s); " + std::to_string(result.failed)
                        + " could not be aborted and are still running"));
                return reactor;
            }
            response->set_status(result.aborted > 0 ? oe::ABORT_STATUS_ABORTED : oe::ABORT_STATUS_ALREADY_FINISHED);
            response->set_message("aborted " + std::to_string(result.aborted) + " request(s)");
            reactor->Finish(grpc::Status::OK);
            return reactor;
        }
        case oe::AbortRequest::kKvSession:
            reactor->Finish(grpc::Status(
                grpc::StatusCode::UNIMPLEMENTED, "aborting by kv_session is not supported; abort by request_id"));
            return reactor;
        default:
            reactor->Finish(grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "AbortRequest has no target set"));
            return reactor;
        }
    }

    grpc::ServerUnaryReactor* LoadLora(
        grpc::CallbackServerContext* ctx, oe::LoadLoraRequest const*, oe::LoadLoraResponse*) override
    {
        return unimplemented(ctx, kLoraUnsupported);
    }

    grpc::ServerUnaryReactor* UnloadLora(
        grpc::CallbackServerContext* ctx, oe::UnloadLoraRequest const*, oe::UnloadLoraResponse*) override
    {
        return unimplemented(ctx, kLoraUnsupported);
    }

    grpc::ServerUnaryReactor* ListLoras(
        grpc::CallbackServerContext* ctx, oe::ListLorasRequest const*, oe::ListLorasResponse*) override
    {
        return unimplemented(ctx, kLoraUnsupported);
    }

    grpc::ServerUnaryReactor* GetKvEventSources(grpc::CallbackServerContext* ctx,
        oe::GetKvEventSourcesRequest const* request, oe::GetKvEventSourcesResponse* response) override
    {
        nameGrpcThreadOnce();
        auto* reactor = ctx->DefaultReactor();
        bool const handled
            = mImpl->callEngine<oe::GetKvEventSourcesResponse>(OEH_CONTROL_GET_KV_EVENT_SOURCES, *request, ctx,
                [reactor, response](grpc::Status const& status, oe::GetKvEventSourcesResponse& sources)
                {
                    if (status.ok())
                    {
                        response->Swap(&sources);
                    }
                    reactor->Finish(status);
                });
        if (!handled)
        {
            reactor->Finish(notProvided(OEH_CONTROL_GET_KV_EVENT_SOURCES));
        }
        return reactor;
    }

    grpc::ServerWriteReactor<oe::SubscribeKvEventsResponse>* SubscribeKvEvents(
        grpc::CallbackServerContext*, oe::SubscribeKvEventsRequest const*) override
    {
        nameGrpcThreadOnce();
        return new FinishedWriter<oe::SubscribeKvEventsResponse>(
            grpc::Status(grpc::StatusCode::UNIMPLEMENTED, kSubscribeKvUnsupported));
    }

private:
    static grpc::ServerUnaryReactor* unimplemented(grpc::CallbackServerContext* ctx, char const* message)
    {
        nameGrpcThreadOnce();
        auto* reactor = ctx->DefaultReactor();
        reactor->Finish(grpc::Status(grpc::StatusCode::UNIMPLEMENTED, message));
        return reactor;
    }

    static grpc::Status notProvided(char const* method)
    {
        return grpc::Status(
            grpc::StatusCode::UNIMPLEMENTED, std::string(method) + " is not provided by the engine adapter");
    }

    CoreControl::Impl* mImpl;
};

CoreControl::Impl::Impl(CoreControlConfig cfg, CoreRuntime* rt, EngineControlFn engineFn, GoneHandler gone)
    : config(std::move(cfg))
    , runtime(rt)
    , engine(std::move(engineFn))
    , onGone(std::move(gone))
{
    service = std::make_unique<CoreControlService>(this);
}

bool CoreControl::Impl::track(grpc::ClientContext* ctx)
{
    std::lock_guard<std::recursive_mutex> lock(callsMutex);
    if (callsClosed)
    {
        return false;
    }
    calls.insert(ctx);
    return true;
}

void CoreControl::Impl::untrack(grpc::ClientContext* ctx)
{
    {
        std::lock_guard<std::recursive_mutex> lock(callsMutex);
        calls.erase(ctx);
    }
    callsCv.notify_all();
}

void CoreControl::Impl::cancelCalls()
{
    std::unique_lock<std::recursive_mutex> lock(callsMutex);
    callsClosed = true;
    std::vector<grpc::ClientContext*> const pending(calls.begin(), calls.end());
    for (auto* ctx : pending)
    {
        ctx->TryCancel(); // the call cannot complete (untrack) on another thread while the lock is held
    }
    if (!callsCv.wait_for(lock, kCancelWait, [this] { return calls.empty(); }))
    {
        logEvent(LogLevel::kWarning, "control_calls_left", {{"count", std::to_string(calls.size())}});
    }
}

void CoreControl::Impl::refresh()
{
    std::lock_guard<std::mutex> lock(stateMutex);
    bool const engineDead = runtime != nullptr && runtime->isEngineDead();
    int const serving = (engineHealthy && !engineDead && ready && !draining && !gone) ? 1 : 0;
    int const liveness = (!engineDead && !gone) ? 1 : 0;
    if (services != nullptr && serving != publishedServing)
    {
        services->setServing(serving == 1);
        if (publishedServing != -1)
        {
            logEvent(LogLevel::kInfo, "health_serving",
                {{"serving", serving == 1 ? "true" : "false"}, {"launcher", engineHealthy ? "ok" : "not_serving"},
                    {"engine_dead", engineDead ? "true" : "false"}, {"ready", ready ? "true" : "false"},
                    {"draining", draining ? "true" : "false"}, {"gone", gone ? "true" : "false"}});
        }
        publishedServing = serving;
    }
    if (services != nullptr && liveness != publishedLiveness)
    {
        services->setLiveness(liveness == 1);
        publishedLiveness = liveness;
    }
}

std::uint32_t CoreControl::Impl::runningRequests() const
{
    return runtime != nullptr ? static_cast<std::uint32_t>(runtime->getTable().size()) : 0;
}

void CoreControl::Impl::localLoad(oe::LoadInfo& out, bool includePerRank) const
{
    auto const running = runningRequests();
    out.set_timestamp_unix_nanos(static_cast<std::uint64_t>(unixNanos()));
    out.set_running_requests(running);
    auto& attributes = *out.mutable_attributes()->mutable_fields();
    attributes.clear();
    double received = 0;
    double accepted = 0;
    if (runtime != nullptr)
    {
        received = static_cast<double>(runtime->getCounters().received.load());
        accepted = static_cast<double>(runtime->getCounters().accepted.load());
    }
    attributes[kCounterReceived].set_number_value(received);
    attributes[kCounterAccepted].set_number_value(accepted);
    if (!includePerRank)
    {
        out.clear_ranks();
    }
    else if (out.ranks_size() == 1)
    {
        out.mutable_ranks(0)->set_running_requests(running); // one rank: it runs every request of this host
    }
}

void CoreControl::Impl::engineLoad(grpc::CallbackServerContext const* server, LoadDone done)
{
    {
        std::unique_lock<std::mutex> lock(loadMutex);
        if (loadValid && std::chrono::steady_clock::now() < loadExpires)
        {
            auto const handled = loadHandled;
            auto const status = loadStatus;
            auto const info = loadInfo;
            lock.unlock();
            done(handled, status, info);
            return;
        }
        loadWaiters.push_back(std::move(done));
        if (loadFetching)
        {
            return;
        }
        loadFetching = true;
    }
    auto deliver = [this](bool handled, grpc::Status const& status, oe::LoadInfo const& info)
    {
        std::vector<LoadDone> waiters;
        {
            std::lock_guard<std::mutex> lock(loadMutex);
            loadValid = true;
            loadExpires = std::chrono::steady_clock::now() + config.loadCacheTtl;
            loadHandled = handled;
            loadStatus = status;
            loadInfo = info;
            loadFetching = false;
            waiters.swap(loadWaiters);
        }
        for (auto& waiter : waiters)
        {
            waiter(handled, status, info);
        }
    };
    oe::GetLoadRequest request;
    request.set_include_per_rank(true);
    bool const handled = callEngine<oe::LoadInfo>(OEH_CONTROL_GET_LOAD, request, server,
        [deliver](grpc::Status const& status, oe::LoadInfo& info) { deliver(true, status, info); });
    if (!handled)
    {
        deliver(false, grpc::Status::OK, oe::LoadInfo{});
    }
}

void CoreControl::Impl::runProbe(std::string model, std::function<void(oe::HealthCheck const&)> done)
{
    std::unique_lock<std::mutex> lock(probeMutex);
    if (shutDown)
    {
        // After shutdown() no probe thread starts: nothing would join it.
        lock.unlock();
        done(makeCheck("inference_probe", oe::HEALTH_STATE_DEGRADED, "trtllm-openengine-host is shutting down"));
        return;
    }
    probeWaiters.push_back(std::move(done));
    if (probeRunning)
    {
        return; // concurrent callers share one probe, as in the Python host
    }
    probeRunning = true;
    if (probeThread.joinable())
    {
        probeThread.join(); // the previous probe has delivered its result
    }
    probeThread = std::thread(
        [this, model = std::move(model)]
        {
            setCurrentThreadName("d1-probe");
            auto const check = probeOnce(model);
            std::vector<std::function<void(oe::HealthCheck const&)>> waiters;
            {
                std::lock_guard<std::mutex> inner(probeMutex);
                waiters.swap(probeWaiters);
                probeRunning = false;
            }
            for (auto& waiter : waiters)
            {
                waiter(check);
            }
        });
}

oe::HealthCheck CoreControl::Impl::probeOnce(std::string const& model)
{
    auto channel = services != nullptr ? services->inProcessChannel() : nullptr;
    if (!channel)
    {
        return makeCheck("inference_probe", oe::HEALTH_STATE_DEGRADED, "the gRPC server is not running");
    }
    auto stub = oe::Inference::NewStub(channel);
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + config.probeTimeout);
    if (!track(&ctx))
    {
        return makeCheck("inference_probe", oe::HEALTH_STATE_DEGRADED, "trtllm-openengine-host is shutting down");
    }
    oe::GenerateRequest request;
    request.set_request_id(std::string(kHealthProbePrefix) + randomHex(16));
    request.set_model(model.empty() ? "default" : model);
    request.mutable_token_ids()->add_ids(config.probeTokenId);
    request.mutable_sampling()->set_temperature(0.0);
    request.mutable_stopping()->set_max_tokens(1);
    (*request.mutable_extra()->mutable_fields())["detokenize"].set_bool_value(false);
    auto reader = stub->Generate(&ctx, request);
    oe::GenerateResponse message;
    bool finished = false;
    std::string error;
    while (reader->Read(&message))
    {
        if (message.has_error() && error.empty())
        {
            error = message.error().message();
        }
        finished = finished || message.has_finished();
    }
    auto const status = reader->Finish();
    untrack(&ctx);
    if (status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED)
    {
        char text[64];
        std::snprintf(text, sizeof(text), "probe did not complete within %.1fs",
            std::chrono::duration<double>(config.probeTimeout).count());
        return makeCheck("inference_probe", oe::HEALTH_STATE_DEGRADED, text);
    }
    if (!status.ok())
    {
        return makeCheck("inference_probe", oe::HEALTH_STATE_DEGRADED, status.error_message());
    }
    if (!error.empty())
    {
        return makeCheck("inference_probe", oe::HEALTH_STATE_DEGRADED, error);
    }
    if (!finished)
    {
        return makeCheck("inference_probe", oe::HEALTH_STATE_DEGRADED, "the probe stream ended without finishing");
    }
    return makeCheck("inference_probe", oe::HEALTH_STATE_READY, request.model());
}

namespace
{

void controlDone(void* ctx, int code, oeh_bytes reply, oeh_bytes error)
{
    using Done = std::function<void(int, std::string, std::string)>;
    std::unique_ptr<Done> done(static_cast<Done*>(ctx));
    (*done)(code, std::string(oeh::viewOf(reply)), std::string(oeh::viewOf(error)));
}

} // namespace

EngineControlFn adapterControl(oeh_adapter const* adapter)
{
    if (adapter == nullptr || adapter->control == nullptr)
    {
        return {};
    }
    return [adapter](std::string_view method, std::string request, std::int64_t deadlineUnixNs,
               std::function<void(int, std::string, std::string)> done) -> bool
    {
        auto* box = new std::function<void(int, std::string, std::string)>(std::move(done));
        std::string const name(method);
        if (adapter->control(adapter->self, name.c_str(), oeh::bytesOf(request), deadlineUnixNs, &controlDone, box)
            != 0)
        {
            delete box; // not handled: done was not called
            return false;
        }
        return true;
    };
}

CoreControl::CoreControl(CoreControlConfig config, CoreRuntime* runtime, EngineControlFn engine, GoneHandler onGone)
    : mImpl(std::make_unique<Impl>(std::move(config), runtime, std::move(engine), std::move(onGone)))
{
}

CoreControl::~CoreControl()
{
    shutdown();
}

grpc::Service* CoreControl::service()
{
    return mImpl->service.get();
}

void CoreControl::bind(HostServices* services)
{
    std::lock_guard<std::mutex> lock(mImpl->stateMutex);
    mImpl->services = services;
    mImpl->publishedServing = -1;
    mImpl->publishedLiveness = -1;
}

void CoreControl::shutdown()
{
    {
        std::lock_guard<std::mutex> lock(mImpl->probeMutex);
        if (mImpl->shutDown)
        {
            return;
        }
        mImpl->shutDown = true;
    }
    mImpl->cancelCalls();
    std::thread probe;
    {
        std::lock_guard<std::mutex> lock(mImpl->probeMutex);
        probe.swap(mImpl->probeThread);
    }
    if (probe.joinable())
    {
        probe.join();
    }
}

void CoreControl::setReady(bool ready)
{
    {
        std::lock_guard<std::mutex> lock(mImpl->stateMutex);
        mImpl->ready = ready;
    }
    mImpl->refresh();
}

void CoreControl::setDraining()
{
    {
        std::lock_guard<std::mutex> lock(mImpl->stateMutex);
        mImpl->draining = true;
    }
    mImpl->refresh();
}

void CoreControl::onEngineDead()
{
    mImpl->refresh();
}

void CoreControl::setEngineHealth(bool serving)
{
    {
        std::lock_guard<std::mutex> lock(mImpl->stateMutex);
        mImpl->engineHealthy = serving;
    }
    mImpl->refresh();
}

void CoreControl::setProbe(std::string model, std::uint32_t tokenId)
{
    std::lock_guard<std::mutex> lock(mImpl->probeMutex);
    mImpl->config.probeModel = std::move(model);
    mImpl->config.probeTokenId = tokenId;
}

void CoreControl::markGone(std::string const& reason, std::string const& message)
{
    {
        std::lock_guard<std::mutex> lock(mImpl->stateMutex);
        if (mImpl->gone)
        {
            return;
        }
        mImpl->gone = true;
        mImpl->goneReason = reason;
        mImpl->goneMessage = message;
    }
    mImpl->refresh();
    if (mImpl->onGone)
    {
        mImpl->onGone(reason);
    }
}

CoreControl::State CoreControl::state() const
{
    std::lock_guard<std::mutex> lock(mImpl->stateMutex);
    State s;
    s.engineHealthy = mImpl->engineHealthy;
    s.gone = mImpl->gone;
    s.goneReason = mImpl->goneReason;
    s.serving = mImpl->publishedServing == 1;
    return s;
}

nlohmann::json CoreControl::describe() const
{
    auto const& c = mImpl->config;
    return {{"load_cache_ttl_ms", c.loadCacheTtl.count()}, {"probe_timeout_ms", c.probeTimeout.count()}};
}

} // namespace tensorrt_llm::oehost
