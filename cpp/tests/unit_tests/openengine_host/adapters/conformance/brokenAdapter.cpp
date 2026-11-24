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

//! libbroken_oeh_adapter.so (test only): the null adapter with one deliberate defect, the negative controls of the
//! conformance suite (run_negative_controls.sh checks that the suite fails on each). Config:
//! {"defect": NAME, "null": {null adapter config}}. NAME "none" forwards everything unchanged (the wrapper's own
//! positive control). The library is linked without a version script, so it also exports internal symbols.

#include "tensorrt_llm/openengine_host/adapters/null/nullAdapter.h"
#include "tensorrt_llm/openengine_host/oehost_adapter.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace
{

namespace nl = tensorrt_llm::oehost::nulladapter;

struct Broken
{
    std::string defect;
    oeh_adapter const* inner = nullptr;
    oeh_adapter table{};
    oeh_sink outer{};
    oeh_sink proxy{};
    std::atomic<bool> deadCalled{false};
    std::atomic<int> inside{0};
};

Broken* self(void* p)
{
    return static_cast<Broken*>(p);
}

void forward(Broken* b, oeh_event_batch const* batch)
{
    b->outer.on_events(b->outer.ctx, batch);
}

bool anyFinish(oeh_event_batch const* batch)
{
    for (std::uint32_t i = 0; i < batch->n_events; ++i)
    {
        if (batch->finish[i] != OEH_FINISH_NONE)
        {
            return true;
        }
    }
    return false;
}

void proxyEvents(void* ctx, oeh_event_batch const* batch)
{
    auto* b = self(ctx);
    auto const& d = b->defect;
    if (d == "double_terminal")
    {
        // Delivers the batch, then its terminal events once more (nothing else: the other events stay in order).
        forward(b, batch);
        if (anyFinish(batch))
        {
            oeh::EventBatchBuilder again;
            for (std::uint32_t i = 0; i < batch->n_events; ++i)
            {
                if (batch->finish[i] != OEH_FINISH_NONE)
                {
                    oeh::EventBatchBuilder::Event e;
                    e.handle = batch->handle[i];
                    e.finish = batch->finish[i];
                    e.stopKind = batch->stop_kind[i];
                    e.stopToken = batch->stop_token[i];
                    again.add(e);
                }
            }
            forward(b, &again.view());
        }
    }
    else if (d == "unknown_handle")
    {
        forward(b, batch);
        std::vector<std::uint64_t> handles(batch->handle, batch->handle + batch->n_events);
        for (auto& h : handles)
        {
            h += 1'000'000;
        }
        oeh_event_batch copy = *batch;
        copy.handle = handles.data();
        forward(b, &copy);
    }
    else if (d == "unregistered_thread")
    {
        std::thread t([b, batch] { forward(b, batch); });
        t.join();
    }
    else if (d == "dead_twice")
    {
        forward(b, batch);
        if (anyFinish(batch) && !b->deadCalled.exchange(true))
        {
            b->outer.on_engine_dead(b->outer.ctx, oeh::bytesOf("broken"));
            b->outer.on_engine_dead(b->outer.ctx, oeh::bytesOf("broken again"));
        }
    }
    else if (d == "events_after_dead")
    {
        if (!b->deadCalled.exchange(true))
        {
            b->outer.on_engine_dead(b->outer.ctx, oeh::bytesOf("broken"));
        }
        forward(b, batch);
    }
    else if (d == "cancel_deadlock")
    {
        b->inside.fetch_add(1);
        forward(b, batch);
        b->inside.fetch_sub(1);
    }
    else
    {
        forward(b, batch);
    }
}

void proxyDead(void* ctx, oeh_bytes reason)
{
    auto* b = self(ctx);
    b->outer.on_engine_dead(b->outer.ctx, reason);
}

int cStart(void* p, oeh_sink const* sink, oeh_bytes* err)
{
    auto* b = self(p);
    b->outer = oeh_sink{};
    std::memcpy(&b->outer, sink, std::min<std::size_t>(sink->struct_size, sizeof(oeh_sink)));
    b->proxy = oeh_sink{};
    b->proxy.struct_size = offsetof(oeh_sink, on_health);
    b->proxy.ctx = b;
    b->proxy.on_events = &proxyEvents;
    b->proxy.on_engine_dead = &proxyDead;
    if (b->defect == "health_always")
    {
        sink->on_health(sink->ctx, 1); // ignores the sink's struct_size
    }
    return b->inner->start(b->inner->self, &b->proxy, err);
}

int cOnServing(void* p, std::uint32_t port, oeh_bytes* err)
{
    auto* b = self(p);
    return b->inner->on_serving(b->inner->self, port, err);
}

void* const kGarbage = reinterpret_cast<void*>(std::uintptr_t{1});

int cPrepare(
    void* p, std::uint64_t h, oeh_bytes req, oeh_bytes md, std::uint32_t* prompt, void** prepared, oeh_bytes* err)
{
    auto* b = self(p);
    int const rc = b->inner->prepare(b->inner->self, h, req, md, prompt, prepared, err);
    if (rc != 0 && b->defect == "prepare_garbage_ok")
    {
        *prepared = kGarbage;
        *prompt = 0;
        return 0;
    }
    return rc;
}

int cSubmit(void* p, std::uint64_t h, void* prepared)
{
    auto* b = self(p);
    if (prepared == kGarbage)
    {
        return 0;
    }
    if (b->defect == "blocking_submit")
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    }
    return b->inner->submit(b->inner->self, h, prepared);
}

void cDiscard(void* p, void* prepared)
{
    auto* b = self(p);
    if (prepared != kGarbage)
    {
        b->inner->discard(b->inner->self, prepared);
    }
}

int cCancel(void* p, std::uint64_t h)
{
    auto* b = self(p);
    if (b->defect == "cancel_deadlock")
    {
        while (b->inside.load() > 0) // waits for on_events to return: never, when called from inside it (K-4)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    if (b->defect == "blocking_cancel")
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    }
    return b->inner->cancel(b->inner->self, h);
}

int cControl(void* p, char const* method, oeh_bytes req, std::int64_t deadline, oeh_call_done done, void* doneCtx)
{
    auto* b = self(p);
    if (b->defect == "control_done_twice")
    {
        done(doneCtx, 0, oeh_bytes{}, oeh_bytes{});
        done(doneCtx, 0, oeh_bytes{}, oeh_bytes{});
        return 0;
    }
    return b->inner->control(b->inner->self, method, req, deadline, done, doneCtx);
}

int cStats(void* p, int kind, oeh_bytes* json)
{
    auto* b = self(p);
    return b->inner->stats(b->inner->self, kind, json);
}

void cRelease(void* p, oeh_bytes bytes)
{
    auto* b = self(p);
    b->inner->release(b->inner->self, bytes);
}

void cQuiesce(void* p)
{
    auto* b = self(p);
    b->inner->quiesce(b->inner->self);
}

void cStop(void* p)
{
    auto* b = self(p);
    b->inner->stop(b->inner->self);
    if (b->defect == "after_stop")
    {
        // A thread left running past stop(): one more (empty) batch after stop() returned.
        auto const outer = b->outer;
        std::thread(
            [outer]
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                oeh_event_batch empty{};
                empty.struct_size = sizeof(oeh_event_batch);
                outer.on_events(outer.ctx, &empty);
            })
            .detach();
    }
}

void cDestroy(void* p)
{
    auto* b = self(p);
    b->inner->destroy(b->inner->self);
    delete b;
}

} // namespace

extern "C" __attribute__((visibility("default"))) oeh_adapter const* oeh_adapter_create(
    uint32_t abi_major, oeh_bytes config, oeh_host const* host, oeh_bytes* err)
{
    static thread_local std::string error;
    try
    {
        auto const j = nlohmann::json::parse(oeh::viewOf(config));
        auto const defect = j.value("defect", std::string("none"));
        if (abi_major != OEH_ABI_MAJOR && defect != "abi_any")
        {
            error = "broken adapter: ABI major mismatch";
            *err = oeh::bytesOf(error);
            return nullptr;
        }
        auto const inner = j.contains("null") ? j["null"].dump() : std::string("{}");
        auto* b = new Broken;
        b->defect = defect;
        b->inner = nl::createNullAdapter(OEH_ABI_MAJOR, oeh::bytesOf(inner), host, error);
        if (b->inner == nullptr)
        {
            delete b;
            *err = oeh::bytesOf(error);
            return nullptr;
        }
        b->table = *b->inner;
        b->table.name = "broken";
        b->table.self = b;
        b->table.start = &cStart;
        b->table.on_serving = &cOnServing;
        b->table.prepare = &cPrepare;
        b->table.submit = &cSubmit;
        b->table.discard = &cDiscard;
        b->table.cancel = &cCancel;
        b->table.control = &cControl;
        b->table.stats = &cStats;
        b->table.release = &cRelease;
        b->table.quiesce = &cQuiesce;
        b->table.stop = &cStop;
        b->table.destroy = &cDestroy;
        return &b->table;
    }
    catch (std::exception const& e)
    {
        error = std::string("broken adapter: ") + e.what();
        *err = oeh::bytesOf(error);
        return nullptr;
    }
}
