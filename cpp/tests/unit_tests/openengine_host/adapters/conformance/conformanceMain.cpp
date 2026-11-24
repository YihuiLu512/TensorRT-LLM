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

//! Entry point of oehostAdapterConformanceTest: the adapter conformance suite (W31), for any adapter .so.
//!
//!   oehostAdapterConformanceTest [gtest flags] --adapter PATH [--adapter-config JSON|@FILE]
//!       [--death-config JSON|@FILE] [--request-extra-hex HEX] [--max-tokens N] [--long-max-tokens N]
//!       [--prompt-len N] [--terminal-timeout-ms MS] [--non-blocking-ms MS] [--expect-name NAME]
//!       [--fixture NAME] [--fixture-config JSON|@FILE]
//!
//! Each flag also reads from the environment (OEH_CONFORMANCE_ADAPTER, OEH_CONFORMANCE_CONFIG,
//! OEH_CONFORMANCE_DEATH_CONFIG, OEH_CONFORMANCE_REQUEST_EXTRA_HEX, OEH_CONFORMANCE_MAX_TOKENS, ...); the command line
//! wins. Without either, the build's defaults are used (the null adapter of the same build, see CMakeLists.txt).
//! --death-config names a config of the same adapter whose engine dies while streams are open (the null adapter:
//! {"fault":{"dead_after_items":K}}); without it the engine-death tests are skipped unless the fixture kills the
//! engine. --fixture names the engine-side environment the adapter needs (sessionFixture.h; e.g. "trtllm" in
//! oehostTrtllmAdapterConformanceTest: a fake rank0 and launcher) and --fixture-config configures it (environment:
//! OEH_CONFORMANCE_FIXTURE, OEH_CONFORMANCE_FIXTURE_CONFIG; "none" turns a compiled-in fixture off). Its default
//! request fields apply when --request-extra-hex is not given. Without --fixture-config a compiled-in fixture runs
//! nothing (exit 0), so a plain ctest run of that build passes without the machine-specific inputs.

#include "adapterHarness.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>

// Defaults: the null adapter of the same build (OEH_CONFORMANCE_DEFAULT_ADAPTER, set by CMakeLists.txt) with 1 ms
// steps on two step threads, and its fault config for the engine-death tests.
#if defined(OEH_CONFORMANCE_DEFAULT_FIXTURE)
// A build whose default adapter needs a fixture: its configs depend on the machine (template bundle, S-ZR
// templates), so they come from the command line or the environment.
#define OEH_CONFORMANCE_DEFAULT_CONFIG ""
#define OEH_CONFORMANCE_DEFAULT_DEATH_CONFIG ""
#elif defined(OEH_CONFORMANCE_DEFAULT_ADAPTER)
#define OEH_CONFORMANCE_DEFAULT_CONFIG R"({"step_us":1000,"threads":2})"
#define OEH_CONFORMANCE_DEFAULT_DEATH_CONFIG R"({"step_us":1000,"threads":2,"fault":{"dead_after_items":200}})"
#else
#define OEH_CONFORMANCE_DEFAULT_ADAPTER ""
#define OEH_CONFORMANCE_DEFAULT_CONFIG ""
#define OEH_CONFORMANCE_DEFAULT_DEATH_CONFIG ""
#endif
#if !defined(OEH_CONFORMANCE_DEFAULT_FIXTURE)
#define OEH_CONFORMANCE_DEFAULT_FIXTURE ""
#endif

namespace
{

std::string textOrFile(std::string const& v)
{
    if (v.empty() || v[0] != '@')
    {
        return v;
    }
    std::ifstream in(v.substr(1));
    if (!in)
    {
        throw std::runtime_error("cannot read " + v.substr(1));
    }
    std::ostringstream os;
    os << in.rdbuf();
    return os.str();
}

std::string fromHex(std::string const& hex)
{
    if (hex.size() % 2 != 0)
    {
        throw std::runtime_error("--request-extra-hex: odd number of digits");
    }
    std::string out;
    for (std::size_t i = 0; i < hex.size(); i += 2)
    {
        out.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
    }
    return out;
}

char const* env(char const* name)
{
    char const* v = std::getenv(name);
    return v != nullptr && *v != '\0' ? v : nullptr;
}

} // namespace

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv); // removes the gtest flags
    auto& p = oeh::conformance::params();
    p.adapterPath = OEH_CONFORMANCE_DEFAULT_ADAPTER;
    p.adapterConfig = OEH_CONFORMANCE_DEFAULT_CONFIG;
    p.deathConfig = OEH_CONFORMANCE_DEFAULT_DEATH_CONFIG;
    std::string extraHex;
    bool extraGiven = false;
    std::string fixtureName = OEH_CONFORMANCE_DEFAULT_FIXTURE;
    std::string fixtureConfig;
    bool fixtureConfigGiven = false;

    struct Flag
    {
        char const* flag;
        char const* env;
        std::function<void(std::string const&)> set;
    };

    std::vector<Flag> const flags = {
        {"--adapter", "OEH_CONFORMANCE_ADAPTER", [&](std::string const& v) { p.adapterPath = v; }},
        {"--adapter-config", "OEH_CONFORMANCE_CONFIG", [&](std::string const& v) { p.adapterConfig = textOrFile(v); }},
        {"--death-config", "OEH_CONFORMANCE_DEATH_CONFIG",
            [&](std::string const& v) { p.deathConfig = textOrFile(v); }},
        {"--request-extra-hex", "OEH_CONFORMANCE_REQUEST_EXTRA_HEX",
            [&](std::string const& v)
            {
                extraHex = v;
                extraGiven = true;
            }},
        {"--max-tokens", "OEH_CONFORMANCE_MAX_TOKENS",
            [&](std::string const& v) { p.maxTokens = static_cast<std::uint32_t>(std::stoul(v)); }},
        {"--long-max-tokens", "OEH_CONFORMANCE_LONG_MAX_TOKENS",
            [&](std::string const& v) { p.longMaxTokens = static_cast<std::uint32_t>(std::stoul(v)); }},
        {"--prompt-len", "OEH_CONFORMANCE_PROMPT_LEN",
            [&](std::string const& v) { p.promptLen = static_cast<std::uint32_t>(std::stoul(v)); }},
        {"--terminal-timeout-ms", "OEH_CONFORMANCE_TERMINAL_TIMEOUT_MS",
            [&](std::string const& v) { p.terminalTimeoutMs = std::stoi(v); }},
        {"--non-blocking-ms", "OEH_CONFORMANCE_NON_BLOCKING_MS",
            [&](std::string const& v) { p.nonBlockingMs = std::stoi(v); }},
        {"--expect-name", "OEH_CONFORMANCE_EXPECT_NAME", [&](std::string const& v) { p.expectName = v; }},
        {"--fixture", "OEH_CONFORMANCE_FIXTURE", [&](std::string const& v) { fixtureName = v; }},
        {"--fixture-config", "OEH_CONFORMANCE_FIXTURE_CONFIG",
            [&](std::string const& v)
            {
                fixtureConfig = textOrFile(v);
                fixtureConfigGiven = true;
            }},
    };
    try
    {
        for (auto const& f : flags)
        {
            if (auto const* v = env(f.env))
            {
                f.set(v);
            }
        }
        for (int i = 1; i < argc; ++i)
        {
            std::string arg = argv[i];
            std::string value;
            bool matched = false;
            for (auto const& f : flags)
            {
                std::string const name = f.flag;
                if (arg == name && i + 1 < argc)
                {
                    value = argv[++i];
                }
                else if (arg.rfind(name + "=", 0) == 0)
                {
                    value = arg.substr(name.size() + 1);
                }
                else
                {
                    continue;
                }
                f.set(value);
                matched = true;
                break;
            }
            if (!matched)
            {
                std::fprintf(stderr, "oehostAdapterConformanceTest: unknown argument %s\n", arg.c_str());
                return 2;
            }
        }
        p.requestExtra = fromHex(extraHex);
        if (!fixtureName.empty() && fixtureName != "none")
        {
            if (!fixtureConfigGiven)
            {
                // A plain ctest run of a build whose default adapter needs machine-specific inputs.
                std::printf(
                    "[ SKIPPED  ] the '%s' fixture needs --fixture-config (and the adapter its "
                    "--adapter-config): nothing run\n",
                    fixtureName.c_str());
                return 0;
            }
            oeh::conformance::setActiveFixture(oeh::conformance::makeFixture(fixtureName, fixtureConfig));
            if (!extraGiven)
            {
                p.requestExtra = oeh::conformance::activeFixture()->defaultRequestExtra();
            }
        }
    }
    catch (std::exception const& e)
    {
        std::fprintf(stderr, "oehostAdapterConformanceTest: %s\n", e.what());
        return 2;
    }
    auto const* fixture = oeh::conformance::activeFixture();
    std::printf("[ ADAPTER  ] %s\n[ CONFIG   ] %s\n[ DEATH    ] %s\n[ FIXTURE  ] %s %s\n", p.adapterPath.c_str(),
        p.adapterConfig.c_str(),
        !p.deathConfig.empty()                                     ? p.deathConfig.c_str()
            : fixture != nullptr && fixture->supportsEngineDeath() ? "(the fixture kills the engine)"
                                                                   : "(none: engine-death tests skip)",
        fixture != nullptr ? fixtureName.c_str() : "(none)", fixture != nullptr ? fixtureConfig.c_str() : "");
    return RUN_ALL_TESTS();
}
