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

#include "tensorrt_llm/openengine_host/diag.h"
#include "tensorrt_llm/openengine_host/generateReactor.h"
#include "tensorrt_llm/openengine_host/hostServiceTable.h"
#include "tensorrt_llm/openengine_host/ipcChannel.h"
#include "tensorrt_llm/openengine_host/launcherControl.h"
#include "tensorrt_llm/openengine_host/oehost_adapter.hpp"
#include "tensorrt_llm/openengine_host/trtllmDiag.h"

#include <unistd.h>

namespace tensorrt_llm::oehost
{

namespace
{

LauncherControlConfig launcherConfigOf(ControlConfig const& c)
{
    LauncherControlConfig l;
    l.launcherEndpoint = c.launcherEndpoint;
    l.monitorPeriod = c.monitorPeriod;
    l.monitorTimeout = c.monitorTimeout;
    l.monitorFailureLimit = c.monitorFailureLimit;
    l.forwardTimeout = c.forwardTimeout;
    l.parentPid = c.parentPid;
    l.currentParent = c.currentParent;
    return l;
}

CoreControlConfig coreConfigOf(ControlConfig const& c)
{
    CoreControlConfig k;
    k.loadCacheTtl = c.loadCacheTtl;
    k.probeTimeout = c.probeTimeout;
    k.probeModel = c.probeModel;
    return k;
}

int launcherControlFn(
    void* self, char const* method, oeh_bytes request, std::int64_t deadline, oeh_call_done done, void* doneCtx)
{
    return static_cast<LauncherControl*>(self)->control(method, oeh::viewOf(request), deadline, done, doneCtx) ? 0 : 1;
}

} // namespace

struct ControlPlane::Impl
{
    Impl(ControlConfig cfg, GenerateRuntime* runtime, GoneHandler onGone)
        : config(std::move(cfg))
        , launcher(launcherConfigOf(config), hostTable.get())
        , table(makeTable(&launcher))
        , core(coreConfigOf(config), runtime, adapterControl(&table), std::move(onGone))
    {
        sink.struct_size = sizeof(oeh_sink);
        sink.ctx = this;
        sink.on_health = [](void* ctx, int serving) { static_cast<Impl*>(ctx)->core.setEngineHealth(serving != 0); };
        sink.on_gone = [](void* ctx, oeh_bytes reason, oeh_bytes message, int) {
            static_cast<Impl*>(ctx)->core.markGone(std::string(oeh::viewOf(reason)), std::string(oeh::viewOf(message)));
        };
        launcher.setSink(&sink);
    }

    static oeh_adapter makeTable(LauncherControl* launcher)
    {
        oeh_adapter t{};
        t.struct_size = sizeof(oeh_adapter);
        t.abi_major = OEH_ABI_MAJOR;
        t.abi_minor = OEH_ABI_MINOR;
        t.self = launcher;
        t.control = &launcherControlFn;
        return t;
    }

    ControlConfig config;
    HostServiceTable hostTable;
    LauncherControl launcher;
    oeh_adapter table;
    CoreControl core;
    oeh_sink sink{};
};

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
    return mImpl->core.service();
}

void ControlPlane::bind(HostServices* services)
{
    mImpl->core.bind(services);
}

void ControlPlane::start()
{
    mImpl->launcher.start();
}

void ControlPlane::shutdown()
{
    mImpl->launcher.shutdown();
    mImpl->core.shutdown();
    mImpl->hostTable.cancelAllCalls();
}

void ControlPlane::setReady(bool ready)
{
    mImpl->core.setReady(ready);
}

void ControlPlane::setDraining()
{
    mImpl->core.setDraining();
}

void ControlPlane::onEngineDead()
{
    mImpl->core.onEngineDead();
}

ControlPlane::MonitorState ControlPlane::monitorState() const
{
    auto const l = mImpl->launcher.state();
    auto const c = mImpl->core.state();
    MonitorState s;
    s.launcherConfigured = l.launcherConfigured;
    s.launcherServing = l.launcherServing;
    s.consecutiveFailures = l.consecutiveFailures;
    s.checks = l.checks;
    s.failures = l.failures;
    s.gone = l.gone;
    s.goneReason = l.goneReason;
    s.serving = c.serving;
    return s;
}

void ControlPlane::monitorTick()
{
    mImpl->launcher.tick();
}

nlohmann::json ControlPlane::describe() const
{
    auto out = mImpl->launcher.describe();
    out.update(mImpl->core.describe());
    return out;
}

nlohmann::json sampleHost(CoreRuntime const* runtime, IpcCounters const* ipc, ControlPlane const* control)
{
    auto j = sampleCore(runtime);
    if (ipc != nullptr)
    {
        mergeJson(j, sampleIpc(*ipc));
    }
    if (control != nullptr)
    {
        auto const m = control->monitorState();
        j["health"] = {{"serving", m.serving}, {"launcher_configured", m.launcherConfigured},
            {"launcher_serving", m.launcherServing}, {"launcher_consecutive_failures", m.consecutiveFailures},
            {"launcher_checks", m.checks}, {"launcher_failures", m.failures}, {"gone", m.gone}};
    }
    return j;
}

} // namespace tensorrt_llm::oehost
