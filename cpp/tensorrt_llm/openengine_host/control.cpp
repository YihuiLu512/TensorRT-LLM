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

#include "tensorrt_llm/openengine_host/control.h"

#include "tensorrt_llm/openengine_host/generateReactor.h"
#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/hostServices.h"

#include "grpc/health/v1/health.grpc.pb.h"
#include "openengine/v1/openengine.grpc.pb.h"

#include <google/protobuf/struct.pb.h>
#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <future>
#include <mutex>
#include <random>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace tensorrt_llm::oehost
{

namespace oe = openengine::v1;
namespace hv1 = grpc::health::v1;
using Json = nlohmann::json;

// ---------------------------------------------------------------------------------------------------------------
// Profile v1

std::vector<CapabilityRule> const& capabilityProfileV1()
{
    static std::vector<CapabilityRule> const rules = []
    {
        Json const passthrough = "passthrough";
        std::vector<CapabilityRule> r;
        auto add = [&r](char const* section, char const* key, Json declare) {
            r.push_back(CapabilityRule{section, key, std::move(declare)});
        };
        for (char const* key :
            {"trtllm.params", "trtllm.sampling.min_p", "trtllm.sampling.frequency_penalty",
                "trtllm.sampling.presence_penalty", "trtllm.sampling.repetition_penalty", "trtllm.sampling.seed_scope"})
        {
            add("model_info_extra", key, passthrough);
        }
        for (char const* key : {"trtllm.stopping.stop_text", "trtllm.request.conversation_id",
                 "trtllm.request.thinking_token_budget", "trtllm.request.logit_bias", "trtllm.request.kv_hints",
                 "trtllm.request.scheduling", "trtllm.request.best_of"})
        {
            add("model_info_extra", key, false);
        }
        add("model_info_extra", "trtllm_supported_modalities", Json::array());
        add("model_info_extra", "trtllm_image_routing_version", "absent");
        for (char const* key : {"trtllm.tokenizer.vocab_size", "trtllm.tokenizer.eos_token_ids",
                 "trtllm.tokenizer.bos_token_id", "trtllm.tokenizer.files_sha256"})
        {
            add("model_info_extra", key, passthrough);
        }

        add("model_info_fields", "model_id / served_model_name", passthrough);
        add("model_info_fields", "supports_token_ids_input", passthrough);
        add("model_info_fields", "supports_text_input", false);
        add("model_info_fields", "supports_lora", false);
        add("model_info_fields", "supports_multimodal", false);
        add("model_info_fields", "reasoning_parser", passthrough);
        add("model_info_fields", "max_context_length", passthrough);
        add("model_info_fields", "max_output_tokens", "unset");

        add("generation_capabilities", "output_logprobs", Json{{"supported", false}});
        add("generation_capabilities", "prompt_logprobs", Json{{"supported", false}});
        add("generation_capabilities", "guided_decoding", Json{{"supported", false}, {"modes", Json::array()}});
        add("generation_capabilities", "max_num_sequences", 1);
        add("generation_capabilities", "supports_priority", false);
        add("generation_capabilities", "supports_stop_in_output", true);
        add("generation_capabilities", "supports_cache_salt", true);
        add("generation_capabilities", "supports_prefix_cache_bypass", false);

        add("server_info_extra", "trtllm.conventions_version", passthrough);
        add("server_info_extra", "trtllm_supports_dp_rank_targeting", false);
        add("server_info_extra", "trtllm_supports_subagent_affinity", false);
        add("server_info_extra", "trtllm_kv_event_hash_algo", passthrough);
        add("server_info_extra", "trtllm_node", passthrough);

        add("server_info_fields",
            "engine_name / engine_version / schema_* / instance_id / supported_models / parallelism", passthrough);
        add("server_info_fields", "capacity.max_loras", "unset");
        add("server_info_fields", "kv_connector", "absent");

        add("load_info_attributes", "trtllm.counters.generate_received", "local");
        add("load_info_attributes", "trtllm.counters.generate_accepted", "local");
        return r;
    }();
    return rules;
}

namespace
{

//! Applies the profile's Struct-key rules of section to extra; removes keys the profile does not list.
std::size_t rewriteExtra(google::protobuf::Struct& extra, char const* section)
{
    auto& fields = *extra.mutable_fields();
    std::unordered_set<std::string> listed;
    for (auto const& rule : capabilityProfileV1())
    {
        if (rule.section != section)
        {
            continue;
        }
        listed.insert(rule.key);
        if (rule.declare.is_boolean())
        {
            // Declared false: not implemented here, whatever the launcher says. (No extra key is declared true.)
            fields[rule.key].set_bool_value(rule.declare.get<bool>() && fields[rule.key].bool_value());
        }
        else if (rule.declare.is_array())
        {
            fields[rule.key].mutable_list_value()->clear_values();
        }
        else if (rule.declare == "absent")
        {
            fields.erase(rule.key);
        }
        // "passthrough": keep the launcher's value (or its absence).
    }
    std::vector<std::string> unlisted;
    for (auto const& [key, value] : fields)
    {
        if (listed.count(key) == 0)
        {
            unlisted.push_back(key);
        }
    }
    for (auto const& key : unlisted)
    {
        logEvent(LogLevel::kDebug, "capability_key_dropped", {{"section", section}, {"key", key}});
        fields.erase(key);
    }
    return unlisted.size();
}

} // namespace

std::size_t rewriteModelInfo(oe::ModelInfo& info)
{
    // model_info_fields
    info.set_supports_text_input(false);
    info.set_supports_lora(false);
    info.set_supports_multimodal(false);
    info.clear_max_output_tokens();
    // generation_capabilities
    auto& g = *info.mutable_generation();
    g.mutable_output_logprobs()->Clear();
    g.mutable_output_logprobs()->set_supported(false);
    g.mutable_prompt_logprobs()->Clear();
    g.mutable_prompt_logprobs()->set_supported(false);
    g.mutable_guided_decoding()->Clear();
    g.mutable_guided_decoding()->set_supported(false);
    g.set_max_num_sequences(1);
    g.set_supports_priority(false);
    // Declared true by the profile: true only where the launcher declares it too.
    g.set_supports_stop_in_output(g.has_supports_stop_in_output() && g.supports_stop_in_output());
    g.set_supports_cache_salt(g.has_supports_cache_salt() && g.supports_cache_salt());
    g.set_supports_prefix_cache_bypass(false);
    return rewriteExtra(*info.mutable_extra(), "model_info_extra");
}

std::size_t rewriteServerInfo(oe::ServerInfo& info)
{
    if (info.has_capacity())
    {
        info.mutable_capacity()->clear_max_loras();
    }
    info.clear_kv_connector();
    return rewriteExtra(*info.mutable_extra(), "server_info_extra");
}

// ---------------------------------------------------------------------------------------------------------------
// ControlPlane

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

class ControlService;

struct ControlPlane::Impl
{
    Impl(ControlConfig cfg, GenerateRuntime* rt, GoneHandler gone);

    // Forwarded client calls, tracked so that shutdown() can cancel them.
    bool track(grpc::ClientContext* ctx);
    void untrack(grpc::ClientContext* ctx);
    void cancelCalls();

    std::chrono::system_clock::time_point forwardDeadline(grpc::CallbackServerContext const* server) const
    {
        return std::min(server->deadline(), std::chrono::system_clock::now() + config.forwardTimeout);
    }

    //! Calls start(ctx, &request, &response, callback) on the launcher stub and then done(status, response).
    template <typename Request, typename Response, typename Start, typename Done>
    void forward(grpc::CallbackServerContext const* server, Request const& request, Start start, Done done)
    {
        struct Call
        {
            grpc::ClientContext ctx;
            Request request;
            Response response;
        };

        if (!controlStub)
        {
            Response empty;
            done(grpc::Status(grpc::StatusCode::UNAVAILABLE, "no launcher endpoint is configured"), empty);
            return;
        }
        auto call = std::make_shared<Call>();
        call->request = request;
        call->ctx.set_deadline(forwardDeadline(server));
        if (!track(&call->ctx))
        {
            Response empty;
            done(grpc::Status(grpc::StatusCode::UNAVAILABLE, "trtllm-openengine-host is shutting down"), empty);
            return;
        }
        start(&call->ctx, &call->request, &call->response,
            [this, call, done = std::move(done)](grpc::Status status) mutable
            {
                done(status, call->response);
                untrack(&call->ctx);
            });
    }

    void refresh();
    void markGone(std::string const& reason, LogFields fields);
    std::uint32_t runningRequests() const;
    void localLoad(oe::LoadInfo& out, bool includePerRank) const;
    void launcherLoad(
        grpc::CallbackServerContext const* server, std::function<void(grpc::Status const&, oe::LoadInfo const&)> done);
    void runProbe(std::string model, std::function<void(oe::HealthCheck const&)> done);
    oe::HealthCheck probeOnce(std::string const& model);
    void tick();
    void monitorLoop();

    ControlConfig config;
    GenerateRuntime* runtime;
    GoneHandler onGone;
    HostServices* services = nullptr;
    std::shared_ptr<grpc::Channel> launcherChannel;
    std::unique_ptr<oe::Control::Stub> controlStub;
    std::unique_ptr<hv1::Health::Stub> healthStub;
    std::unique_ptr<ControlService> service;

    // Recursive: TryCancel under the lock must not deadlock should a completion run inline on this thread.
    std::recursive_mutex callsMutex;
    std::condition_variable_any callsCv;
    std::unordered_set<grpc::ClientContext*> calls;
    bool callsClosed = false;

    mutable std::mutex stateMutex;
    bool ready = false;
    bool draining = false;
    bool gone = false;
    std::string goneReason;
    bool launcherServing = false;
    int consecutiveFailures = 0;
    std::uint64_t checks = 0;
    std::uint64_t failures = 0;
    int publishedServing = -1; // -1: nothing published yet
    int publishedLiveness = -1;

    std::mutex loadMutex;
    bool loadValid = false;
    std::chrono::steady_clock::time_point loadExpires;
    grpc::Status loadStatus;
    oe::LoadInfo loadInfo;
    bool loadFetching = false;
    std::vector<std::function<void(grpc::Status const&, oe::LoadInfo const&)>> loadWaiters;

    std::mutex probeMutex;
    bool probeRunning = false;
    std::vector<std::function<void(oe::HealthCheck const&)>> probeWaiters;
    std::thread probeThread;

    std::mutex monitorMutex;
    std::condition_variable monitorCv;
    bool monitorStop = false;
    bool shutDown = false;
    std::thread monitorThread;
};

class ControlService final : public oe::Control::CallbackService
{
public:
    explicit ControlService(ControlPlane::Impl* impl)
        : mImpl(impl)
    {
    }

    grpc::ServerUnaryReactor* GetServerInfo(
        grpc::CallbackServerContext* ctx, oe::GetServerInfoRequest const* request, oe::ServerInfo* response) override
    {
        nameGrpcThreadOnce();
        auto* reactor = ctx->DefaultReactor();
        auto* stub = mImpl->controlStub.get();
        mImpl->forward<oe::GetServerInfoRequest, oe::ServerInfo>(
            ctx, *request,
            [stub](grpc::ClientContext* c, oe::GetServerInfoRequest const* r, oe::ServerInfo* o,
                std::function<void(grpc::Status)> cb) { stub->async()->GetServerInfo(c, r, o, std::move(cb)); },
            [reactor, response](grpc::Status const& status, oe::ServerInfo& info)
            {
                if (status.ok())
                {
                    rewriteServerInfo(info);
                    response->Swap(&info);
                }
                reactor->Finish(status);
            });
        return reactor;
    }

    grpc::ServerUnaryReactor* GetModelInfo(
        grpc::CallbackServerContext* ctx, oe::GetModelInfoRequest const* request, oe::ModelInfo* response) override
    {
        nameGrpcThreadOnce();
        auto* reactor = ctx->DefaultReactor();
        auto* stub = mImpl->controlStub.get();
        mImpl->forward<oe::GetModelInfoRequest, oe::ModelInfo>(
            ctx, *request,
            [stub](grpc::ClientContext* c, oe::GetModelInfoRequest const* r, oe::ModelInfo* o,
                std::function<void(grpc::Status)> cb) { stub->async()->GetModelInfo(c, r, o, std::move(cb)); },
            [reactor, response](grpc::Status const& status, oe::ModelInfo& info)
            {
                if (status.ok())
                {
                    rewriteModelInfo(info);
                    response->Swap(&info);
                }
                reactor->Finish(status);
            });
        return reactor;
    }

    grpc::ServerUnaryReactor* GetLoad(
        grpc::CallbackServerContext* ctx, oe::GetLoadRequest const* request, oe::LoadInfo* response) override
    {
        nameGrpcThreadOnce();
        auto* reactor = ctx->DefaultReactor();
        bool const perRank = request->include_per_rank();
        if (!mImpl->controlStub)
        {
            mImpl->localLoad(*response, perRank);
            reactor->Finish(grpc::Status::OK);
            return reactor;
        }
        auto* impl = mImpl;
        mImpl->launcherLoad(ctx,
            [impl, reactor, response, perRank](grpc::Status const& status, oe::LoadInfo const& launcher)
            {
                if (!status.ok())
                {
                    reactor->Finish(status); // UNAVAILABLE etc. exactly as the launcher reports it
                    return;
                }
                response->CopyFrom(launcher);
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
        // Combines the launcher's model check with this host's state and finishes (after the probe, if asked).
        auto complete = [impl, reactor, response, probe, model](bool launcherReady, std::string launcherMessage)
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
                    notReady = "the launcher is gone (" + impl->goneReason + ")";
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
            if (!launcherReady)
            {
                notReady = std::move(launcherMessage);
            }
            *response->add_checks() = makeCheck("grpc", oe::HEALTH_STATE_READY, "serving");
            *response->add_checks() = notReady.empty() ? makeCheck("model", oe::HEALTH_STATE_READY, launcherMessage)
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
        if (!mImpl->controlStub)
        {
            complete(true, model);
            return reactor;
        }
        oe::HealthRequest forwarded;
        forwarded.set_model(request->model());
        auto* stub = mImpl->controlStub.get();
        mImpl->forward<oe::HealthRequest, oe::HealthResponse>(
            ctx, forwarded,
            [stub](grpc::ClientContext* c, oe::HealthRequest const* r, oe::HealthResponse* o,
                std::function<void(grpc::Status)> cb) { stub->async()->Health(c, r, o, std::move(cb)); },
            [complete](grpc::Status const& status, oe::HealthResponse& launcher)
            {
                if (!status.ok())
                {
                    complete(false, "launcher health check failed: " + status.error_message());
                    return;
                }
                for (auto const& c : launcher.checks())
                {
                    if (c.name() == "model")
                    {
                        complete(c.state() == oe::HEALTH_STATE_READY, c.message());
                        return;
                    }
                }
                complete(false, "the launcher reported no model check");
            });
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
                = runtime != nullptr ? runtime->abort(request->request_id()) : GenerateRuntime::AbortResult::kNotFound;
            if (result == GenerateRuntime::AbortResult::kFailed)
            {
                reactor->Finish(grpc::Status(grpc::StatusCode::INTERNAL,
                    "failed to send the cancel request for '" + request->request_id() + "' to the engine"));
                return reactor;
            }
            response->set_status(result == GenerateRuntime::AbortResult::kAborted ? oe::ABORT_STATUS_ABORTED
                                                                                  : oe::ABORT_STATUS_ALREADY_FINISHED);
            response->set_message(request->request_id());
            reactor->Finish(grpc::Status::OK);
            return reactor;
        }
        case oe::AbortRequest::kAllRequests:
        {
            auto const result = runtime != nullptr ? runtime->abortAll() : GenerateRuntime::AbortAllResult{};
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
        auto* stub = mImpl->controlStub.get();
        mImpl->forward<oe::GetKvEventSourcesRequest, oe::GetKvEventSourcesResponse>(
            ctx, *request,
            [stub](grpc::ClientContext* c, oe::GetKvEventSourcesRequest const* r, oe::GetKvEventSourcesResponse* o,
                std::function<void(grpc::Status)> cb) { stub->async()->GetKvEventSources(c, r, o, std::move(cb)); },
            [reactor, response](grpc::Status const& status, oe::GetKvEventSourcesResponse& sources)
            {
                if (status.ok())
                {
                    response->Swap(&sources);
                }
                reactor->Finish(status);
            });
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

    ControlPlane::Impl* mImpl;
};

ControlPlane::Impl::Impl(ControlConfig cfg, GenerateRuntime* rt, GoneHandler gone)
    : config(std::move(cfg))
    , runtime(rt)
    , onGone(std::move(gone))
{
    if (!config.currentParent)
    {
        config.currentParent = [] { return ::getppid(); };
    }
    if (!config.launcherEndpoint.empty())
    {
        launcherChannel = grpc::CreateChannel(config.launcherEndpoint, grpc::InsecureChannelCredentials());
        controlStub = oe::Control::NewStub(launcherChannel);
        healthStub = hv1::Health::NewStub(launcherChannel);
    }
    service = std::make_unique<ControlService>(this);
}

bool ControlPlane::Impl::track(grpc::ClientContext* ctx)
{
    std::lock_guard<std::recursive_mutex> lock(callsMutex);
    if (callsClosed)
    {
        return false;
    }
    calls.insert(ctx);
    return true;
}

void ControlPlane::Impl::untrack(grpc::ClientContext* ctx)
{
    {
        std::lock_guard<std::recursive_mutex> lock(callsMutex);
        calls.erase(ctx);
    }
    callsCv.notify_all();
}

void ControlPlane::Impl::cancelCalls()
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

void ControlPlane::Impl::refresh()
{
    std::lock_guard<std::mutex> lock(stateMutex);
    bool const engineDead = runtime != nullptr && runtime->isEngineDead();
    bool const launcherOk = !controlStub || launcherServing;
    int const serving = (launcherOk && !engineDead && ready && !draining && !gone) ? 1 : 0;
    int const liveness = (!engineDead && !gone) ? 1 : 0;
    if (services != nullptr && serving != publishedServing)
    {
        services->setServing(serving == 1);
        if (publishedServing != -1)
        {
            logEvent(LogLevel::kInfo, "health_serving",
                {{"serving", serving == 1 ? "true" : "false"}, {"launcher", launcherOk ? "ok" : "not_serving"},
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

void ControlPlane::Impl::markGone(std::string const& reason, LogFields fields)
{
    {
        std::lock_guard<std::mutex> lock(stateMutex);
        if (gone)
        {
            return;
        }
        gone = true;
        goneReason = reason;
    }
    fields.emplace_back("reason", reason);
    logEvent(LogLevel::kError, "launcher_gone", fields);
    refresh();
    if (onGone)
    {
        onGone(reason);
    }
}

std::uint32_t ControlPlane::Impl::runningRequests() const
{
    return runtime != nullptr ? static_cast<std::uint32_t>(runtime->getTable().size()) : 0;
}

void ControlPlane::Impl::localLoad(oe::LoadInfo& out, bool includePerRank) const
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

void ControlPlane::Impl::launcherLoad(
    grpc::CallbackServerContext const* server, std::function<void(grpc::Status const&, oe::LoadInfo const&)> done)
{
    {
        std::unique_lock<std::mutex> lock(loadMutex);
        if (loadValid && std::chrono::steady_clock::now() < loadExpires)
        {
            auto const status = loadStatus;
            auto const info = loadInfo;
            lock.unlock();
            done(status, info);
            return;
        }
        loadWaiters.push_back(std::move(done));
        if (loadFetching)
        {
            return;
        }
        loadFetching = true;
    }
    oe::GetLoadRequest request;
    request.set_include_per_rank(true);
    auto* stub = controlStub.get();
    forward<oe::GetLoadRequest, oe::LoadInfo>(
        server, request,
        [stub](grpc::ClientContext* c, oe::GetLoadRequest const* r, oe::LoadInfo* o,
            std::function<void(grpc::Status)> cb) { stub->async()->GetLoad(c, r, o, std::move(cb)); },
        [this](grpc::Status const& status, oe::LoadInfo& info)
        {
            std::vector<std::function<void(grpc::Status const&, oe::LoadInfo const&)>> waiters;
            {
                std::lock_guard<std::mutex> lock(loadMutex);
                loadValid = true;
                loadExpires = std::chrono::steady_clock::now() + config.loadCacheTtl;
                loadStatus = status;
                loadInfo = info;
                loadFetching = false;
                waiters.swap(loadWaiters);
            }
            for (auto& waiter : waiters)
            {
                waiter(status, info);
            }
        });
}

void ControlPlane::Impl::runProbe(std::string model, std::function<void(oe::HealthCheck const&)> done)
{
    std::lock_guard<std::mutex> lock(probeMutex);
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

oe::HealthCheck ControlPlane::Impl::probeOnce(std::string const& model)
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
    request.mutable_token_ids()->add_ids(1);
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

void ControlPlane::Impl::tick()
{
    {
        std::lock_guard<std::mutex> lock(stateMutex);
        if (gone)
        {
            return;
        }
    }
    if (config.parentPid != 0)
    {
        auto const parent = config.currentParent();
        if (parent != config.parentPid)
        {
            markGone("parent_gone", {{"ppid", std::to_string(parent)}, {"expected", std::to_string(config.parentPid)}});
            return;
        }
    }
    if (healthStub)
    {
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + config.monitorTimeout);
        if (!track(&ctx))
        {
            return;
        }
        hv1::HealthCheckRequest request;
        request.set_service("");
        hv1::HealthCheckResponse response;
        auto const status = healthStub->Check(&ctx, request, &response);
        untrack(&ctx);
        bool unreachable = false;
        int failuresNow = 0;
        {
            std::lock_guard<std::mutex> lock(stateMutex);
            ++checks;
            if (status.ok())
            {
                bool const serving = response.status() == hv1::HealthCheckResponse::SERVING;
                if (serving != launcherServing || consecutiveFailures > 0)
                {
                    logEvent(LogLevel::kInfo, "launcher_health",
                        {{"status", hv1::HealthCheckResponse::ServingStatus_Name(response.status())}});
                }
                consecutiveFailures = 0;
                launcherServing = serving;
            }
            else
            {
                ++failures;
                failuresNow = ++consecutiveFailures;
                launcherServing = false;
                unreachable = consecutiveFailures >= config.monitorFailureLimit;
            }
        }
        if (!status.ok())
        {
            logEvent(LogLevel::kWarning, "launcher_health_failed",
                {{"code", std::to_string(static_cast<int>(status.error_code()))}, {"error", status.error_message()},
                    {"consecutive", std::to_string(failuresNow)}});
        }
        if (unreachable)
        {
            markGone("launcher_unreachable", {{"endpoint", config.launcherEndpoint}});
            return;
        }
    }
    refresh();
}

void ControlPlane::Impl::monitorLoop()
{
    std::unique_lock<std::mutex> lock(monitorMutex);
    while (!monitorStop)
    {
        monitorCv.wait_for(lock, config.monitorPeriod, [this] { return monitorStop; });
        if (monitorStop)
        {
            return;
        }
        lock.unlock();
        tick();
        lock.lock();
    }
}

ControlPlane::ControlPlane(ControlConfig config, GenerateRuntime* runtime, GoneHandler onGone)
    : mImpl(std::make_unique<Impl>(std::move(config), runtime, std::move(onGone)))
{
}

ControlPlane::~ControlPlane()
{
    shutdown();
}

grpc::Service* ControlPlane::service()
{
    return mImpl->service.get();
}

void ControlPlane::bind(HostServices* services)
{
    std::lock_guard<std::mutex> lock(mImpl->stateMutex);
    mImpl->services = services;
    mImpl->publishedServing = -1;
    mImpl->publishedLiveness = -1;
}

void ControlPlane::start()
{
    if (mImpl->monitorThread.joinable())
    {
        return;
    }
    mImpl->tick();
    auto named = std::make_shared<std::promise<void>>();
    auto namedFuture = named->get_future();
    auto* impl = mImpl.get();
    mImpl->monitorThread = std::thread(
        [impl, named]
        {
            setCurrentThreadName("d1-ctl");
            named->set_value();
            impl->monitorLoop();
        });
    namedFuture.wait();
}

void ControlPlane::shutdown()
{
    {
        std::lock_guard<std::mutex> lock(mImpl->monitorMutex);
        if (mImpl->shutDown)
        {
            return;
        }
        mImpl->shutDown = true;
        mImpl->monitorStop = true;
    }
    mImpl->monitorCv.notify_all();
    mImpl->cancelCalls();
    if (mImpl->monitorThread.joinable())
    {
        mImpl->monitorThread.join();
    }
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

void ControlPlane::setReady(bool ready)
{
    {
        std::lock_guard<std::mutex> lock(mImpl->stateMutex);
        mImpl->ready = ready;
    }
    mImpl->refresh();
}

void ControlPlane::setDraining()
{
    {
        std::lock_guard<std::mutex> lock(mImpl->stateMutex);
        mImpl->draining = true;
    }
    mImpl->refresh();
}

void ControlPlane::onEngineDead()
{
    mImpl->refresh();
}

ControlPlane::MonitorState ControlPlane::monitorState() const
{
    std::lock_guard<std::mutex> lock(mImpl->stateMutex);
    MonitorState s;
    s.launcherConfigured = mImpl->controlStub != nullptr;
    s.launcherServing = mImpl->launcherServing;
    s.consecutiveFailures = mImpl->consecutiveFailures;
    s.checks = mImpl->checks;
    s.failures = mImpl->failures;
    s.gone = mImpl->gone;
    s.goneReason = mImpl->goneReason;
    s.serving = mImpl->publishedServing == 1;
    return s;
}

void ControlPlane::monitorTick()
{
    mImpl->tick();
}

nlohmann::json ControlPlane::describe() const
{
    Json rules = Json::array();
    for (auto const& r : capabilityProfileV1())
    {
        rules.push_back({{"section", r.section}, {"key", r.key}, {"declare", r.declare}});
    }
    auto const& c = mImpl->config;
    return {{"launcher_endpoint", c.launcherEndpoint}, {"monitor_period_ms", c.monitorPeriod.count()},
        {"monitor_timeout_ms", c.monitorTimeout.count()}, {"monitor_failure_limit", c.monitorFailureLimit},
        {"forward_timeout_ms", c.forwardTimeout.count()}, {"load_cache_ttl_ms", c.loadCacheTtl.count()},
        {"probe_timeout_ms", c.probeTimeout.count()}, {"parent_pid", c.parentPid}, {"profile", kCapabilityProfileName},
        {"profile_rules", rules}};
}

} // namespace tensorrt_llm::oehost
