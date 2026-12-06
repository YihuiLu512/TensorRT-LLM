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

// Standalone pure-C++ gRPC server executable (`glm5-serve-grpc`) for GLM-5.3-Flash.
// Statically links `glm5_core` (zero Python, zero GIL, zero C ABI).
//
// Usage:
//   glm5-serve-grpc --config <json-path-or-inline-json> --host <host> --port <port>
//                   [--report-addr <file>] [--grpc-cores <cpulist>] [--mock-g1]

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>

#include "engine_port.h"
#include "mock/mock_g1_engine.h"
#include "nlohmann/json.hpp"
#include "server.h"

namespace
{

volatile std::sig_atomic_t g_stop_signal = 0;

void on_signal(int sig)
{
    g_stop_signal = sig;
}

void publish_bound_address(std::string const& report_addr, std::string const& host, int port)
{
    if (report_addr.empty())
        return;
    std::string h = host;
    if (h.empty() || h == "0.0.0.0" || h == "::")
    {
        char buf[256] = {};
        if (gethostname(buf, sizeof(buf) - 1) == 0 && buf[0] != '\0')
        {
            h = buf;
        }
        else
        {
            h = "127.0.0.1";
        }
    }
    std::filesystem::path target(report_addr);
    if (target.has_parent_path())
    {
        std::filesystem::create_directories(target.parent_path());
    }
    std::filesystem::path tmp = target;
    tmp += ".tmp." + std::to_string(getpid());
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (h.find(':') != std::string::npos && h.front() != '[')
        {
            ofs << "[" << h << "]:" << port << "\n";
        }
        else
        {
            ofs << h << ":" << port << "\n";
        }
        ofs.flush();
    }
    std::filesystem::rename(tmp, target);
}

#ifndef GLM_SERVE_ENGINE_HOST_ONLY
glm::EngineConfig parse_engine_config(nlohmann::json const& j)
{
    glm::EngineConfig c;
    auto get_str = [&](char const* k, std::string const& d)
    { return (j.contains(k) && j[k].is_string()) ? j[k].get<std::string>() : d; };
    auto get_int
        = [&](char const* k, int d) { return (j.contains(k) && j[k].is_number_integer()) ? j[k].get<int>() : d; };
    auto get_i64 = [&](char const* k, int64_t d)
    { return (j.contains(k) && j[k].is_number_integer()) ? j[k].get<int64_t>() : d; };
    auto get_flt = [&](char const* k, float d) { return (j.contains(k) && j[k].is_number()) ? j[k].get<float>() : d; };
    auto get_bool = [&](char const* k, bool d) { return (j.contains(k) && j[k].is_boolean()) ? j[k].get<bool>() : d; };

    c.model_dir = get_str("model_dir", "");
    c.tp_size = get_int("tp_size", 1);
    c.ep_size = get_int("ep_size", 0);
    c.moe_tp_size = get_int("moe_tp_size", 0);
    c.enable_attention_dp = get_bool("enable_attention_dp", false);
    c.adp_balance = get_bool("adp_balance", false);
    c.adp_batching_wait_iters = get_int("adp_batching_wait_iters", 10);
    c.adp_timeout_iters = get_int("adp_timeout_iters", 50);
    c.adp_conversation_affinity = get_bool("adp_conversation_affinity", false);
    c.max_batch_size = get_int("max_batch_size", 256);
    c.max_num_tokens = get_int("max_num_tokens", 8192);
    c.max_seq_len = get_int("max_seq_len", 0);
    c.kv_cache_free_gpu_memory_fraction = get_flt("kv_cache_free_gpu_memory_fraction", 0.9f);
    c.enable_chunked_prefill = get_bool("enable_chunked_prefill", true);
    c.enable_block_reuse = get_bool("enable_block_reuse", false);
    c.snapshot_interval = get_int("snapshot_interval", 0);
    c.num_snapshots = get_int("num_snapshots", -1);
    c.host_cache_size = get_i64("host_cache_size", 0);
    c.cuda_graph_max_batch_size = get_int("cuda_graph_max_batch_size", 128);
    c.warmup = get_bool("warmup", true);
    c.mtp_num_draft_tokens = get_int("mtp_num_draft_tokens", 0);
    if (j.contains("devices") && j["devices"].is_array())
    {
        for (auto const& d : j["devices"])
        {
            if (d.is_number_integer())
                c.devices.push_back(d.get<int>());
        }
    }
    return c;
}
#endif

} // namespace

int main(int argc, char** argv)
{
    std::string config_arg;
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string report_addr;
    std::string grpc_cores;
    bool use_mock_g1 = false;

    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        auto next = [&]() -> std::string
        {
            if (i + 1 >= argc)
            {
                std::cerr << "Missing value for " << a << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--config")
            config_arg = next();
        else if (a == "--host")
            host = next();
        else if (a == "--port")
            port = std::atoi(next().c_str());
        else if (a == "--report-addr")
            report_addr = next();
        else if (a == "--grpc-cores")
            grpc_cores = next();
        else if (a == "--mock-g1")
            use_mock_g1 = true;
        else
        {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (grpc_cores.empty())
    {
        if (char const* env = std::getenv("GLM_GRPC_CORES"))
            grpc_cores = env;
    }

    nlohmann::json root;
    if (!config_arg.empty())
    {
        std::size_t const first_non_ws = config_arg.find_first_not_of(" \t\r\n");
        bool const looks_like_json = (first_non_ws != std::string::npos && config_arg[first_non_ws] == '{');
        std::error_code ec;
        if (!looks_like_json && std::filesystem::is_regular_file(config_arg, ec) && !ec)
        {
            std::ifstream ifs(config_arg);
            root = nlohmann::json::parse(ifs);
        }
        else
        {
            root = nlohmann::json::parse(config_arg);
        }
    }
    else
    {
        std::cerr << "--config is required\n";
        return 2;
    }

    nlohmann::json const& eng_json
        = (root.contains("engine_config") && root["engine_config"].is_object()) ? root["engine_config"] : root;

    auto get_str = [](nlohmann::json const& j, char const* k, std::string const& d) -> std::string
    { return (j.contains(k) && j[k].is_string()) ? j[k].get<std::string>() : d; };
    auto get_bool = [](nlohmann::json const& j, char const* k, bool d) -> bool
    { return (j.contains(k) && j[k].is_boolean()) ? j[k].get<bool>() : d; };

    glm::serve_engine::EngineStaticInfo info;
    info.model_id = get_str(root, "model", get_str(eng_json, "model_dir", "glm-5.3-flash"));
    info.served_model_name = get_str(root, "served_model_name", info.model_id);
    info.model_dir = get_str(root, "model_dir", get_str(eng_json, "model_dir", ""));
    info.tokenizer_dir = get_str(root, "tokenizer_dir", info.model_dir);
    info.instance_id = get_str(root, "instance_id", std::string("glm5-cpp-") + std::to_string(getpid()));
    info.reasoning_parser = get_str(root, "reasoning_parser", "");
    info.tool_call_parser = get_str(root, "tool_call_parser", "");
    info.host_build = "glm5-serve-grpc-cpp";
    info.enable_chunked_prefill = get_bool(eng_json, "enable_chunked_prefill", true);
    info.enable_block_reuse = get_bool(eng_json, "enable_block_reuse", false);
    info.enable_attention_dp = get_bool(eng_json, "enable_attention_dp", false);
    info.tokens_per_block = use_mock_g1 ? glm::mock::kMockTokensPerBlock : 64;

    std::shared_ptr<glm::serve_engine::EnginePort> port_impl;
    if (use_mock_g1)
    {
        info.engine_build = glm::mock::kMockVersion;
        info.supports_logprobs = false;
        auto mock_eng = std::make_unique<glm::MockG1Engine>(eng_json);
        std::cerr << mock_eng->params_line() << std::endl;
        port_impl = std::make_shared<glm::serve_engine::DirectEnginePort<glm::MockG1Engine>>(std::move(mock_eng), info);
    }
    else
    {
#ifdef GLM_SERVE_ENGINE_HOST_ONLY
        std::cerr << "glm5-serve-grpc built host-only without glm5_core; pass --mock-g1\n";
        return 2;
#else
        info.engine_build = "glm5-core-cpp";
        auto cfg = parse_engine_config(eng_json);
        auto eng = std::make_unique<glm::Engine>(std::move(cfg));
        port_impl = std::make_shared<glm::serve_engine::DirectEnginePort<glm::Engine>>(std::move(eng), info);
#endif
    }

    glm::serve_engine::GrpcServerOptions opts;
    if (host.find(':') != std::string::npos && host.front() != '[')
    {
        opts.bind_address = "[" + host + "]:" + std::to_string(port);
    }
    else
    {
        opts.bind_address = host + ":" + std::to_string(port);
    }
    opts.grpc_cores = grpc_cores;

    std::signal(SIGTERM, on_signal);
    std::signal(SIGINT, on_signal);

    glm::serve_engine::GlmServeEngineGrpcServer server(std::move(port_impl), std::move(opts));
    int bound = server.start();
    publish_bound_address(report_addr, host, bound);
    std::cerr << "[glm5-serve-grpc] listening on " << host << ":" << bound
              << " (pure C++ gRPC Callback, zero Python/GIL)" << std::endl;

    while (g_stop_signal == 0)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::cerr << "[glm5-serve-grpc] received signal " << g_stop_signal << ", shutting down..." << std::endl;
    server.stop(5.0);
    return 0;
}
