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

//! Session fixtures of the conformance suite: what an adapter needs outside its .so to start and to stream (the
//! TRT-LLM adapter: a rank0 to attach to and a launcher behind oeh_host.call_unary). A fixture is chosen by name
//! (--fixture, conformanceMain.cpp) and opens one Instance per Session; adapters that need nothing (null, glm with
//! its mock) run without one. Fixtures register themselves from their own translation unit (registerFixture), so
//! the suite's sources stay adapter-agnostic.

#include "tensorrt_llm/openengine_host/oehost_adapter.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace oeh::conformance
{

//! Per-session part of a fixture (its engine side). Created with the Session, destroyed after the adapter.
class FixtureInstance
{
public:
    virtual ~FixtureInstance() = default;

    //! Runs on the test thread right before the adapter's start() (e.g. exports the attach environment).
    virtual void beforeStart() {}

    //! Serves oeh_host.call_unary for this session's adapter. Returns false when the call is not served (the mock
    //! host then fails it with UNAVAILABLE). When it returns true, done has been called or will be called once.
    virtual bool callUnary(char const* /*target*/, char const* /*method*/, std::string_view /*request*/,
        oeh_call_done /*done*/, void* /*doneCtx*/)
    {
        return false;
    }

    //! One line for the test log (counters of the engine side), printed when the session ends.
    [[nodiscard]] virtual std::string summary() const
    {
        return {};
    }
};

struct FixtureOptions
{
    bool engineDeath = false; //!< The engine side dies while streams are open (B-10 tests).
};

class SessionFixture
{
public:
    virtual ~SessionFixture() = default;

    [[nodiscard]] virtual std::unique_ptr<FixtureInstance> open(FixtureOptions const& options) = 0;

    //! The fixture can kill the engine side of a session (FixtureOptions::engineDeath).
    [[nodiscard]] virtual bool supportsEngineDeath() const
    {
        return false;
    }

    //! Serialized GenerateRequest fields every request needs with this engine (used when --request-extra-hex is
    //! not given).
    [[nodiscard]] virtual std::string defaultRequestExtra() const
    {
        return {};
    }
};

//! Builds a fixture from its JSON config text (--fixture-config); throws std::exception on a bad config.
using FixtureFactory = std::function<std::unique_ptr<SessionFixture>(std::string const& config)>;

//! Registers a fixture name (from a static initializer). Returns true.
bool registerFixture(std::string const& name, FixtureFactory factory);

//! Creates the fixture of that name; throws std::runtime_error naming the registered ones when it is unknown.
std::unique_ptr<SessionFixture> makeFixture(std::string const& name, std::string const& config);

//! The fixture of this run (nullptr: none). Set once by main before the tests run.
SessionFixture* activeFixture();
void setActiveFixture(std::unique_ptr<SessionFixture> fixture);

//! Marks the current thread as a host thread calling into the adapter (e.g. a launcher reply delivered from a
//! fixture thread): sink callbacks made from it are not attributed to unregistered adapter threads.
class HostThreadScope
{
public:
    HostThreadScope();
    ~HostThreadScope();
    HostThreadScope(HostThreadScope const&) = delete;
    HostThreadScope& operator=(HostThreadScope const&) = delete;

    [[nodiscard]] static bool active() noexcept;
};

} // namespace oeh::conformance
