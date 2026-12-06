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

#include "server.h"

#include <grpc/slice.h>
#include <grpcpp/generic/callback_generic_service.h>
#include <grpcpp/security/server_credentials.h>
#include <grpcpp/server_builder.h>
#include <grpcpp/support/byte_buffer.h>
#include <grpcpp/support/slice.h>
#include <grpcpp/support/status.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/v1/control.pb.h"
#include "engine/v1/output.pb.h"
#include "engine/v1/session.pb.h"
#include "grpc/health/v1/health.pb.h"

namespace glm::serve_engine
{

namespace
{

namespace hpb = grpc::health::v1;
using grpc::ByteBuffer;
using grpc::Status;
using grpc::StatusCode;

constexpr std::string_view kSessionStreamMethod = "/trtllm.engine.v1.SessionService/Stream";
constexpr std::string_view kControlPrefix = "/trtllm.engine.v1.ControlService/";
constexpr std::string_view kBlobPrefix = "/trtllm.engine.v1.BlobService/";
constexpr std::string_view kHealthCheckMethod = "/grpc.health.v1.Health/Check";
constexpr std::string_view kHealthWatchMethod = "/grpc.health.v1.Health/Watch";

std::string to_string(ByteBuffer const& buf)
{
    std::string out;
    grpc::Slice single;
    if (buf.TrySingleSlice(&single).ok())
    {
        out.assign(reinterpret_cast<char const*>(single.begin()), single.size());
        return out;
    }
    std::vector<grpc::Slice> slices;
    if (!buf.Dump(&slices).ok())
        return out;
    out.reserve(buf.Length());
    for (auto const& s : slices)
    {
        out.append(reinterpret_cast<char const*>(s.begin()), s.size());
    }
    return out;
}

template <typename MsgT>
bool parse_from_buffer(ByteBuffer const& buf, MsgT& msg)
{
    grpc::Slice single;
    if (buf.TrySingleSlice(&single).ok())
    {
        if (single.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
            return false;
        return msg.ParseFromArray(single.begin(), static_cast<int>(single.size()));
    }
    std::string raw = to_string(buf);
    return msg.ParseFromString(raw);
}

template <typename MsgT>
ByteBuffer serialize_to_buffer(MsgT const& msg, size_t* out_size = nullptr)
{
    size_t const sz = msg.ByteSizeLong();
    if (out_size != nullptr)
        *out_size = sz;
    if (sz == 0)
    {
        grpc::Slice empty_slice;
        return ByteBuffer(&empty_slice, 1);
    }
    grpc::Slice slice(sz);
    msg.SerializeWithCachedSizesToArray(const_cast<uint8_t*>(slice.begin()));
    return ByteBuffer(&slice, 1);
}

uint64_t steady_now_ns()
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

uint64_t wall_now_ns()
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
            .count());
}

uint64_t wall_now_ms()
{
    return wall_now_ns() / 1000000ULL;
}

// Open-addressing linear-probing integer map with backward-shift deletion (no tombstones).
// Avoids std::unordered_map per-node heap allocations and pointer chasing on hot lookup paths.
template <typename KeyT, typename ValT>
class FlatIntMap
{
    static_assert(std::is_integral_v<KeyT>, "FlatIntMap requires an integral key type");

public:
    static uint64_t hash_key(KeyT k) noexcept
    {
        uint64_t x = static_cast<uint64_t>(k);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    size_t size() const noexcept
    {
        return size_;
    }

    bool empty() const noexcept
    {
        return size_ == 0;
    }

    void reserve(size_t n)
    {
        if (n == 0)
            return;
        size_t cap = 16;
        while (cap * 7 / 10 < n)
            cap <<= 1;
        if (cap > slots_.size())
            rehash(cap);
    }

    void clear() noexcept
    {
        for (auto& s : slots_)
        {
            if (s.used)
            {
                s.used = false;
                s.val = ValT{};
            }
        }
        size_ = 0;
    }

    ValT* find(KeyT key) noexcept
    {
        if (size_ == 0)
            return nullptr;
        size_t const mask = slots_.size() - 1;
        size_t i = static_cast<size_t>(hash_key(key)) & mask;
        while (slots_[i].used)
        {
            if (slots_[i].key == key)
                return &slots_[i].val;
            i = (i + 1) & mask;
        }
        return nullptr;
    }

    ValT const* find(KeyT key) const noexcept
    {
        if (size_ == 0)
            return nullptr;
        size_t const mask = slots_.size() - 1;
        size_t i = static_cast<size_t>(hash_key(key)) & mask;
        while (slots_[i].used)
        {
            if (slots_[i].key == key)
                return &slots_[i].val;
            i = (i + 1) & mask;
        }
        return nullptr;
    }

    bool contains(KeyT key) const noexcept
    {
        return find(key) != nullptr;
    }

    ValT& insert_or_assign(KeyT key, ValT val)
    {
        ensure_capacity(size_ + 1);
        size_t const mask = slots_.size() - 1;
        size_t i = static_cast<size_t>(hash_key(key)) & mask;
        while (slots_[i].used)
        {
            if (slots_[i].key == key)
            {
                slots_[i].val = std::move(val);
                return slots_[i].val;
            }
            i = (i + 1) & mask;
        }
        slots_[i].key = key;
        slots_[i].val = std::move(val);
        slots_[i].used = true;
        ++size_;
        return slots_[i].val;
    }

    bool erase(KeyT key, ValT* out_val = nullptr) noexcept
    {
        if (size_ == 0)
            return false;
        size_t const mask = slots_.size() - 1;
        size_t i = static_cast<size_t>(hash_key(key)) & mask;
        while (slots_[i].used)
        {
            if (slots_[i].key == key)
            {
                if (out_val != nullptr)
                    *out_val = std::move(slots_[i].val);
                erase_at(i);
                return true;
            }
            i = (i + 1) & mask;
        }
        return false;
    }

    template <typename Fn>
    void for_each(Fn&& fn)
    {
        for (auto& s : slots_)
        {
            if (s.used)
                fn(s.key, s.val);
        }
    }

    template <typename Fn>
    void for_each(Fn&& fn) const
    {
        for (auto const& s : slots_)
        {
            if (s.used)
                fn(s.key, s.val);
        }
    }

private:
    struct Slot
    {
        KeyT key{};
        ValT val{};
        bool used = false;
    };

    void ensure_capacity(size_t needed)
    {
        if (slots_.empty())
        {
            rehash(64);
            return;
        }
        if (needed * 10 > slots_.size() * 7)
        {
            rehash(slots_.size() * 2);
        }
    }

    void rehash(size_t new_cap)
    {
        std::vector<Slot> next(new_cap);
        size_t const mask = new_cap - 1;
        for (auto& s : slots_)
        {
            if (!s.used)
                continue;
            size_t i = static_cast<size_t>(hash_key(s.key)) & mask;
            while (next[i].used)
                i = (i + 1) & mask;
            next[i].key = s.key;
            next[i].val = std::move(s.val);
            next[i].used = true;
        }
        slots_.swap(next);
    }

    void erase_at(size_t hole) noexcept
    {
        size_t const mask = slots_.size() - 1;
        size_t cur = (hole + 1) & mask;
        while (slots_[cur].used)
        {
            size_t const natural = static_cast<size_t>(hash_key(slots_[cur].key)) & mask;
            // Shift `cur` back into `hole` if `hole` lies cyclically in [natural, cur).
            bool const in_range
                = (hole < cur) ? (natural <= hole || natural > cur) : (natural <= hole && natural > cur);
            if (in_range)
            {
                slots_[hole].key = slots_[cur].key;
                slots_[hole].val = std::move(slots_[cur].val);
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        slots_[hole].used = false;
        slots_[hole].val = ValT{};
        --size_;
    }

    std::vector<Slot> slots_;
    size_t size_ = 0;
};

void apply_core_affinity_once(std::string const& spec)
{
    if (spec.empty())
        return;
    thread_local bool applied = false;
    if (applied)
        return;
    applied = true;
    cpu_set_t set;
    CPU_ZERO(&set);
    int count = 0;
    size_t i = 0;
    while (i < spec.size())
    {
        size_t j = spec.find(',', i);
        if (j == std::string::npos)
            j = spec.size();
        std::string part = spec.substr(i, j - i);
        size_t first = part.find_first_not_of(" \t\r\n");
        if (first != std::string::npos)
        {
            part = part.substr(first);
            size_t dash = part.find('-');
            if (!part.empty() && part[0] >= '0' && part[0] <= '9')
            {
                int a = std::atoi(part.c_str());
                int b = (dash == std::string::npos) ? a : std::atoi(part.c_str() + dash + 1);
                for (int c = a; c <= b && c < CPU_SETSIZE; ++c)
                {
                    if (c >= 0)
                    {
                        CPU_SET(c, &set);
                        ++count;
                    }
                }
            }
        }
        i = j + 1;
    }
    if (count > 0)
    {
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
}

bool map_health_status(std::string const& service, pb::HealthState st, hpb::HealthCheckResponse::ServingStatus* out)
{
    if (service == "liveness")
    {
        *out
            = (st != pb::HEALTH_STATE_DEAD) ? hpb::HealthCheckResponse::SERVING : hpb::HealthCheckResponse::NOT_SERVING;
        return true;
    }
    if (service.empty() || service == "readiness" || service == "inference")
    {
        bool ok = (st == pb::HEALTH_STATE_SERVING || st == pb::HEALTH_STATE_DEGRADED);
        *out = ok ? hpb::HealthCheckResponse::SERVING : hpb::HealthCheckResponse::NOT_SERVING;
        return true;
    }
    return false;
}

int32_t match_stop_sequence(std::vector<int> const& tail_tokens, uint32_t total_output_tokens,
    std::vector<std::vector<int>> const& stop_sequences, int min_tokens)
{
    if (static_cast<int>(total_output_tokens) <= min_tokens || stop_sequences.empty())
        return kNoStopIndex;
    const size_t n = tail_tokens.size();
    for (size_t idx = 0; idx < stop_sequences.size(); ++idx)
    {
        auto const& seq = stop_sequences[idx];
        if (!seq.empty() && seq.size() <= n && std::equal(seq.begin(), seq.end(), tail_tokens.end() - seq.size()))
        {
            return static_cast<int32_t>(idx);
        }
    }
    return kNoStopIndex;
}

struct InflightRequest
{
    uint64_t session_id = 0;
    uint64_t handle = 0;
    int64_t engine_id = 0;
    ValidatedRequest req;
    uint64_t accept_ns = 0;
    uint64_t first_token_ns = 0;
    uint64_t last_token_ns = 0;
    std::atomic<bool> first_row_emitted{false};
    std::atomic<bool> done{false};
    std::atomic<pb::CancelReason> cancel_reason{pb::CANCEL_REASON_UNSPECIFIED};
    uint32_t decoding_iter = 0;
    uint32_t num_output_tokens = 0;
    int last_token_id = -1;
    // Non-streaming requests store all generated tokens; streaming requests with stop_sequences
    // keep only a rolling tail window of length <= req.max_stop_seq_len (empty otherwise).
    std::vector<int> output_tokens;
    std::vector<float> buf_lp_sampled;
    std::vector<std::vector<std::pair<int32_t, float>>> buf_lp_topk;
    std::optional<double> cum_logprob;
    uint32_t cached_tokens = 0;
};

void populate_prompt_info(pb::RowExtra& extra, InflightRequest const& inf)
{
    auto* pi = extra.mutable_prompt_info();
    pi->set_engine_request_id(static_cast<uint64_t>(inf.engine_id));
    pi->set_prompt_len(inf.req.prompt_len);
    pi->set_max_tokens(inf.req.effective_max_tokens);
    pi->set_max_tokens_clamped(inf.req.max_tokens_clamped);
}

void populate_final_usage_and_decoding(pb::FinalInfo* fi, InflightRequest const& inf)
{
    auto* usage = fi->mutable_usage();
    usage->set_prompt_tokens(inf.req.prompt_len);
    usage->set_completion_tokens(inf.num_output_tokens);
    usage->set_cached_tokens(inf.cached_tokens);
    auto* dec = fi->mutable_decoding();
    dec->set_decoding_iter(inf.decoding_iter);
    dec->set_avg_decoded_tokens_per_iter(inf.decoding_iter > 0
            ? static_cast<float>(inf.num_output_tokens) / static_cast<float>(inf.decoding_iter)
            : 0.0f);
}

FrameRow build_synthetic_terminal_row(
    InflightRequest& inf, pb::FinishReason finish, pb::CancelReason cancel_reason, pb::ErrorInfo const* err_info)
{
    FrameRow row;
    row.handle = inf.handle;
    row.seq = 0;
    row.finish = static_cast<uint8_t>(finish);
    row.row_flags = kRowFlagSeqFinal | kRowFlagRequestDone | kRowFlagHasExtra;
    pb::RowExtra& ex = row.mutable_extra();
    if (!inf.first_row_emitted.load(std::memory_order_acquire)
        && !inf.first_row_emitted.exchange(true, std::memory_order_acq_rel))
    {
        row.row_flags |= kRowFlagFirstRow;
        populate_prompt_info(ex, inf);
    }
    auto* fi = ex.mutable_final_info();
    populate_final_usage_and_decoding(fi, inf);
    if (finish == pb::FINISH_REASON_CANCELLED)
    {
        fi->set_cancel_reason(cancel_reason);
    }
    if (err_info != nullptr)
    {
        *ex.mutable_error() = *err_info;
    }
    return row;
}

struct OutboxUnit
{
    enum Kind
    {
        kRows,
        kAck,
        kNotice,
        kIterStats
    } kind
        = kRows;

    std::vector<FrameRow> rows;
    pb::SubmitAck ack;
    pb::SessionNotice notice;
    pb::IterationStats iter_stats;
    uint64_t iter_no = 0;
    size_t approx_bytes = 0;
};

// RAII guard for external reactor holds (matches ServerBidiReactor lifecycle).
// Note: grpc::ServerBidiReactor does not provide client-side AddHold/RemoveHold;
// each reactor class implements its own refcounted AddHold()/RemoveHold() so that
// OnDone() cannot delete `this` while an external thread holds a reference.
template <typename ReactorT>
class ReactorHoldGuard
{
public:
    explicit ReactorHoldGuard(ReactorT* r = nullptr) noexcept
        : r_(r)
    {
    }

    ~ReactorHoldGuard()
    {
        reset();
    }

    ReactorHoldGuard(ReactorHoldGuard const&) = delete;
    ReactorHoldGuard& operator=(ReactorHoldGuard const&) = delete;

    ReactorHoldGuard(ReactorHoldGuard&& other) noexcept
        : r_(other.r_)
    {
        other.r_ = nullptr;
    }

    ReactorHoldGuard& operator=(ReactorHoldGuard&& other) noexcept
    {
        if (this != &other)
        {
            reset();
            r_ = other.r_;
            other.r_ = nullptr;
        }
        return *this;
    }

    ReactorT* get() const noexcept
    {
        return r_;
    }

    explicit operator bool() const noexcept
    {
        return r_ != nullptr;
    }

    void reset() noexcept
    {
        if (r_ != nullptr)
        {
            ReactorT* tmp = r_;
            r_ = nullptr;
            tmp->RemoveHold();
        }
    }

private:
    ReactorT* r_ = nullptr;
};

class GlmSessionReactor;
class GlmHealthWatchReactor;

// Compact session-lifetime handle registry enforcing request.proto's non-reuse invariant
// (handles remain unique for the lifetime of the session, never reused after REQUEST_DONE or rejection).
// Uses O(1) memory for normal monotonically increasing handles via a contiguous interval [base_, watermark_end_)
// plus sparse std::set<uint64_t> for out-of-order handles.
class UsedHandleSet
{
public:
    bool contains(uint64_t handle) const
    {
        if (!initialized_)
            return false;
        if (handle < base_)
            return below_.find(handle) != below_.end();
        if (watermark_saturated_)
            return true;
        return handle < watermark_end_ || above_.find(handle) != above_.end();
    }

    // Returns true if newly claimed, false if already seen in this session.
    bool insert(uint64_t handle)
    {
        if (!initialized_)
        {
            initialized_ = true;
            base_ = handle;
            if (handle == std::numeric_limits<uint64_t>::max())
            {
                watermark_saturated_ = true;
            }
            else
            {
                watermark_end_ = handle + 1;
            }
            return true;
        }
        if (handle < base_)
        {
            if (handle + 1 == base_)
            {
                base_ = handle;
                while (base_ > 0)
                {
                    auto it = below_.find(base_ - 1);
                    if (it == below_.end())
                        break;
                    below_.erase(it);
                    --base_;
                }
                return true;
            }
            return below_.insert(handle).second;
        }
        if (watermark_saturated_ || handle < watermark_end_)
        {
            return false;
        }
        if (handle == watermark_end_)
        {
            if (watermark_end_ == std::numeric_limits<uint64_t>::max())
            {
                watermark_saturated_ = true;
                above_.clear();
                return true;
            }
            ++watermark_end_;
            while (!above_.empty() && *above_.begin() == watermark_end_)
            {
                above_.erase(above_.begin());
                if (watermark_end_ == std::numeric_limits<uint64_t>::max())
                {
                    watermark_saturated_ = true;
                    above_.clear();
                    break;
                }
                ++watermark_end_;
            }
            return true;
        }
        return above_.insert(handle).second;
    }

private:
    bool initialized_ = false;
    bool watermark_saturated_ = false;
    uint64_t base_ = 0;
    uint64_t watermark_end_ = 0;
    std::set<uint64_t> below_;
    std::set<uint64_t> above_;
};

struct SessionCtx
{
    uint64_t session_id = 0;
    std::string frontend_label;
    uint32_t effective_minor = kProtocolMinor;
    bool requested_iteration_stats = false;
    bool want_iteration_stats = false;
    GlmSessionReactor* reactor = nullptr; // guarded by mu

    std::mutex mu;
    uint64_t next_batch_seq = 1;
    FlatIntMap<uint64_t, std::shared_ptr<InflightRequest>> inflight;
    UsedHandleSet used_handles;
    std::deque<OutboxUnit> outbox;
    bool submit_in_progress = false;
    std::deque<OutboxUnit> staged_during_submit;
    size_t outbox_bytes = 0;
    size_t outbox_rows_units = 0;
    std::vector<FrameRow> recycled_rows; // 1-slot buffer recycled from reactor back to response_pump_loop
    uint64_t emitted_frame_seq = 0;
    uint64_t consumed_frame_seq = 0;
    std::deque<std::pair<uint64_t, size_t>> unacked_frames;
    size_t unacked_bytes = 0;
    size_t encoding_bytes = 0; // bytes of frame currently being encoded/serialized outside mu
    uint64_t stall_since_ns = 0;
    bool dead_notice_emitted = false;
    std::string dead_notice_reason;
    std::atomic<bool> closing{false};
    bool abort_with_status = false;
    Status abort_status = Status::OK;

    void push_outbox_locked(OutboxUnit&& u)
    {
        if (u.kind == OutboxUnit::kRows)
            ++outbox_rows_units;
        outbox.push_back(std::move(u));
    }

    void pop_outbox_front_locked()
    {
        if (outbox.front().kind == OutboxUnit::kRows && outbox_rows_units > 0)
            --outbox_rows_units;
        outbox.pop_front();
    }

    void clear_outbox_locked()
    {
        outbox.clear();
        staged_during_submit.clear();
        outbox_bytes = 0;
        outbox_rows_units = 0;
    }

    // Push an OutboxUnit honoring the O1 submit fence. Returns true if pushed directly
    // onto `outbox` (caller should kick the session reactor).
    bool enqueue_unit_locked(OutboxUnit&& u)
    {
        outbox_bytes += u.approx_bytes;
        if (submit_in_progress)
        {
            staged_during_submit.push_back(std::move(u));
            return false;
        }
        push_outbox_locked(std::move(u));
        return true;
    }
};

// Check slow-consumer hard limit (FC-22) and stall timeout (FC-23) under `sess.mu`.
// Returns true iff this call newly tripped slow-consumer termination.
bool check_slow_consumer_locked(SessionCtx& sess, pb::SessionLimits const& lim, uint64_t now_ns)
{
    if (sess.abort_with_status)
        return false;

    size_t const unconsumed = sess.outbox_bytes + sess.unacked_bytes + sess.encoding_bytes;
    if (lim.session_hard_unconsumed_bytes() > 0 && unconsumed > lim.session_hard_unconsumed_bytes())
    {
        sess.closing.store(true, std::memory_order_release);
        sess.abort_with_status = true;
        sess.abort_status = Status(StatusCode::UNAVAILABLE, "slow consumer: session hard unconsumed bytes exceeded");
        sess.clear_outbox_locked();
        return true;
    }

    bool const has_unacked = (sess.emitted_frame_seq > sess.consumed_frame_seq);
    bool const has_backlog = !sess.outbox.empty() || !sess.staged_during_submit.empty()
        || (lim.merge_unconsumed_bytes() > 0 && unconsumed > lim.merge_unconsumed_bytes());
    if (!has_unacked || !has_backlog)
    {
        sess.stall_since_ns = 0;
        return false;
    }

    if (sess.stall_since_ns == 0)
    {
        sess.stall_since_ns = now_ns;
        return false;
    }
    uint64_t const elapsed_ms = (now_ns >= sess.stall_since_ns) ? ((now_ns - sess.stall_since_ns) / 1000000ULL) : 0;
    if (lim.session_stall_timeout_ms() > 0 && elapsed_ms >= lim.session_stall_timeout_ms())
    {
        sess.closing.store(true, std::memory_order_release);
        sess.abort_with_status = true;
        sess.abort_status = Status(StatusCode::UNAVAILABLE, "slow consumer: session stall timeout exceeded");
        sess.clear_outbox_locked();
        return true;
    }
    return false;
}

struct CoreState
{
    std::shared_ptr<EnginePort> engine;
    GrpcServerOptions opts;
    EngineStaticInfo info;
    pb::Capabilities caps;
    uint64_t started_at_unix_ms = wall_now_ms();

    // Global Lock-Order Invariant:
    //   1) st->mu and reactor->write_mu_ NEVER nest in either direction.
    //   2) st->mu -> sess->mu is strictly unidirectional (never acquire st->mu under sess->mu).
    //   3) write_mu_ -> sess->mu is strictly unidirectional (never acquire write_mu_ under sess->mu).
    //   4) probe_mu is a leaf lock (never acquire st->mu, sess->mu, or write_mu_ under probe_mu).
    //   5) NEVER call StartRead, StartWrite, Finish, TryCancel, or abort_stream while holding ANY mutex.
    std::mutex mu;
    pb::HealthState health = pb::HEALTH_STATE_STARTING;
    std::string fatal_reason;
    bool stop_started = false;
    bool draining = false;
    bool resp_stopping = false;
    bool stopping = false;

    uint64_t next_session_id = 1;
    int64_t next_engine_id = 1;
    std::atomic<uint64_t> iter_counter{0};
    std::atomic<uint64_t> coalesced_frames{0};
    std::atomic<uint64_t> dropped_rows{0};
    std::atomic<uint64_t> accepted_aggregated{0};

    // Active sessions & request routing (engine_id -> InflightRequest)
    std::unordered_map<uint64_t, std::shared_ptr<SessionCtx>> sessions;
    FlatIntMap<int64_t, std::shared_ptr<InflightRequest>> by_engine_id;
    // Deferred release queue for non-pump erasures from `by_engine_id` while `response_pump_loop`
    // is active. Lets `response_pump_loop` borrow raw `InflightRequest*` pointers across a single
    // engine step without per-row shared_ptr atomic refcount churn, then drain here at step end.
    bool resp_pump_active = false;
    std::vector<std::shared_ptr<InflightRequest>> retired_inflight;
    uint64_t stats_subscriber_session_id = 0;

    void erase_engine_id_deferred_locked(int64_t eid)
    {
        std::shared_ptr<InflightRequest> removed;
        if (by_engine_id.erase(eid, &removed) && resp_pump_active && removed)
        {
            retired_inflight.push_back(std::move(removed));
        }
    }

    // Health watch streams (guarded by mu)
    std::vector<GlmHealthWatchReactor*> health_watchers;

    // Latest stats & raw iteration ring buffer (converted to pb::IterationStats on demand).
    struct StatsRingEntry
    {
        EngineStats stats;
        uint64_t wall_ms = 0;
    };

    std::deque<StatsRingEntry> iter_stats_ring;
    EngineStats latest_stats;
    bool has_latest_stats = false;
    uint64_t latest_stats_wall_ns = 0;

    // Probe support (1-token health probe; probe_mu is a leaf lock)
    struct ProbeWaiter
    {
        std::function<void(bool, std::string const&)> on_complete;
        std::chrono::steady_clock::time_point deadline;
    };

    std::mutex probe_mu;
    bool probe_shutdown = false;
    std::atomic<uint32_t> pending_probe_count{0};
    std::unordered_map<int64_t, ProbeWaiter> pending_probes;

    void set_health_locked(pb::HealthState st, std::vector<ReactorHoldGuard<GlmHealthWatchReactor>>& to_notify);
    void kick_session(std::shared_ptr<SessionCtx> const& sess);
    void abort_slow_consumer_session(std::shared_ptr<SessionCtx> const& sess);
    void fail_all_probes(std::string const& reason);
    void complete_probe(int64_t pid, bool ok, std::string const& msg);
    bool erase_probe_locked(int64_t pid, ProbeWaiter* out = nullptr);
    void sweep_expired_probes();
};

// ---------------------------------------------------------------------------
// Standard grpc.health.v1 Watch Reactor
// ---------------------------------------------------------------------------

class GlmHealthWatchReactor final : public grpc::ServerGenericBidiReactor
{
public:
    explicit GlmHealthWatchReactor(std::shared_ptr<CoreState> st)
        : st_(std::move(st))
    {
        StartRead(&req_buf_);
    }

    // Returns true if this reactor can still accept external gRPC ops (Finish has not yet run
    // and OnDone has not cleared ctx_). Calling AddHold() while holding st_->mu guarantees
    // OnDone() cannot destroy `this` before the caller's RemoveHold() runs.
    void AddHold() noexcept
    {
        holds_.fetch_add(1, std::memory_order_relaxed);
    }

    void RemoveHold() noexcept
    {
        if (holds_.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            delete this;
        }
    }

    void OnReadDone(bool ok) override
    {
        bool do_write = false;
        bool do_finish = false;
        Status fin_st = Status::OK;

        bool parsed_ok = false;
        std::string parsed_service;
        if (ok)
        {
            hpb::HealthCheckRequest req;
            if (parse_from_buffer(req_buf_, req))
            {
                parsed_ok = true;
                parsed_service = req.service();
            }
        }

        {
            std::lock_guard lk(st_->mu);
            reading_ = false;
            if (!ok)
            {
                if (!writing_ && !finished_)
                {
                    finished_ = true;
                    remove_from_watchers_locked();
                    do_finish = true;
                    fin_st = cancelled_ ? Status(StatusCode::CANCELLED, "watch cancelled") : Status::OK;
                }
            }
            else if (!parsed_ok)
            {
                if (!writing_ && !finished_)
                {
                    finished_ = true;
                    remove_from_watchers_locked();
                    do_finish = true;
                    fin_st = Status(StatusCode::INVALID_ARGUMENT, "invalid HealthCheckRequest");
                }
            }
            else if (st_->stopping || stopping_ || cancelled_)
            {
                if (!writing_ && !finished_)
                {
                    finished_ = true;
                    remove_from_watchers_locked();
                    do_finish = true;
                    fin_st = cancelled_ ? Status(StatusCode::CANCELLED, "watch cancelled") : Status::OK;
                }
            }
            else
            {
                service_ = std::move(parsed_service);
                registered_ = true;
                st_->health_watchers.push_back(this);
                hpb::HealthCheckResponse::ServingStatus ss = hpb::HealthCheckResponse::SERVICE_UNKNOWN;
                map_health_status(service_, st_->health, &ss);
                last_sent_ = ss;
                hpb::HealthCheckResponse resp;
                resp.set_status(ss);
                write_buf_ = serialize_to_buffer(resp);
                writing_ = true;
                do_write = true;
            }
        }

        if (do_write)
        {
            StartWrite(&write_buf_);
        }
        else if (do_finish)
        {
            Finish(fin_st);
        }
    }

    void notify_locked(pb::HealthState hs, std::vector<ReactorHoldGuard<GlmHealthWatchReactor>>& out)
    {
        if (finished_ || cancelled_ || stopping_)
            return;
        hpb::HealthCheckResponse::ServingStatus ss = hpb::HealthCheckResponse::SERVICE_UNKNOWN;
        map_health_status(service_, hs, &ss);
        if (ss == last_sent_)
            return;
        pending_ = ss;
        has_pending_ = true;
        if (!writing_)
        {
            hpb::HealthCheckResponse resp;
            resp.set_status(pending_);
            last_sent_ = pending_;
            has_pending_ = false;
            write_buf_ = serialize_to_buffer(resp);
            writing_ = true;
            AddHold();
            out.emplace_back(this);
        }
    }

    void fire_write()
    {
        StartWrite(&write_buf_);
    }

    void stop_locked(std::vector<ReactorHoldGuard<GlmHealthWatchReactor>>& to_finish)
    {
        stopping_ = true;
        if (!reading_ && !writing_ && !finished_)
        {
            finished_ = true;
            remove_from_watchers_locked();
            AddHold();
            to_finish.emplace_back(this);
        }
    }

    void fire_finish()
    {
        Finish(Status::OK);
    }

    void OnWriteDone(bool ok) override
    {
        bool again = false;
        bool fin = false;
        Status fin_st = Status::OK;
        {
            std::lock_guard lk(st_->mu);
            writing_ = false;
            if (!ok || cancelled_ || stopping_)
            {
                if (!reading_ && !finished_)
                {
                    finished_ = true;
                    remove_from_watchers_locked();
                    fin = true;
                    fin_st = cancelled_ ? Status(StatusCode::CANCELLED, "watch cancelled") : Status::OK;
                }
            }
            else if (has_pending_)
            {
                hpb::HealthCheckResponse resp;
                resp.set_status(pending_);
                last_sent_ = pending_;
                has_pending_ = false;
                write_buf_ = serialize_to_buffer(resp);
                writing_ = true;
                again = true;
            }
        }
        if (again)
            StartWrite(&write_buf_);
        else if (fin)
            Finish(fin_st);
    }

    void OnCancel() override
    {
        bool fin = false;
        {
            std::lock_guard lk(st_->mu);
            cancelled_ = true;
            if (!reading_ && !writing_ && !finished_)
            {
                finished_ = true;
                remove_from_watchers_locked();
                fin = true;
            }
        }
        if (fin)
            Finish(Status(StatusCode::CANCELLED, "watch cancelled"));
    }

    void OnDone() override
    {
        {
            std::lock_guard lk(st_->mu);
            remove_from_watchers_locked();
        }
        RemoveHold();
    }

private:
    void remove_from_watchers_locked()
    {
        if (registered_)
        {
            auto& v = st_->health_watchers;
            v.erase(std::remove(v.begin(), v.end(), this), v.end());
            registered_ = false;
        }
    }

    std::shared_ptr<CoreState> st_;
    ByteBuffer req_buf_;
    ByteBuffer write_buf_;
    std::string service_;
    hpb::HealthCheckResponse::ServingStatus last_sent_ = hpb::HealthCheckResponse::UNKNOWN;
    hpb::HealthCheckResponse::ServingStatus pending_ = hpb::HealthCheckResponse::UNKNOWN;
    std::atomic<int> holds_{1}; // 1 initial hold owned by gRPC until OnDone()
    bool reading_ = true;       // initial StartRead in ctor; guarded by st_->mu
    bool registered_ = false;
    bool writing_ = false;
    bool has_pending_ = false;
    bool cancelled_ = false;
    bool stopping_ = false;
    bool finished_ = false;
};

void CoreState::set_health_locked(pb::HealthState st, std::vector<ReactorHoldGuard<GlmHealthWatchReactor>>& to_notify)
{
    if (health == pb::HEALTH_STATE_DEAD && st != pb::HEALTH_STATE_DEAD)
        return;
    if (health == st)
        return;
    health = st;
    for (auto* w : health_watchers)
    {
        w->notify_locked(st, to_notify);
    }
}

bool CoreState::erase_probe_locked(int64_t pid, ProbeWaiter* out)
{
    auto it = pending_probes.find(pid);
    if (it == pending_probes.end())
        return false;
    if (out != nullptr)
        *out = std::move(it->second);
    pending_probes.erase(it);
    pending_probe_count.store(static_cast<uint32_t>(pending_probes.size()), std::memory_order_release);
    return true;
}

void CoreState::fail_all_probes(std::string const& reason)
{
    std::vector<ProbeWaiter> to_fail;
    std::string const msg = reason.empty() ? "server shutting down" : reason;
    {
        std::lock_guard plk(probe_mu);
        probe_shutdown = true;
        to_fail.reserve(pending_probes.size());
        for (auto& [pid, waiter] : pending_probes)
        {
            to_fail.push_back(std::move(waiter));
        }
        pending_probes.clear();
        pending_probe_count.store(0, std::memory_order_release);
    }
    for (auto& w : to_fail)
    {
        if (w.on_complete)
            w.on_complete(false, msg);
    }
}

void CoreState::complete_probe(int64_t pid, bool ok, std::string const& msg)
{
    ProbeWaiter waiter;
    bool found = false;
    {
        std::lock_guard plk(probe_mu);
        found = erase_probe_locked(pid, &waiter);
    }
    if (found && waiter.on_complete)
    {
        waiter.on_complete(ok, msg);
    }
}

void CoreState::sweep_expired_probes()
{
    if (pending_probe_count.load(std::memory_order_acquire) == 0)
        return;
    auto const now = std::chrono::steady_clock::now();
    std::vector<std::pair<int64_t, ProbeWaiter>> expired;
    {
        std::lock_guard plk(probe_mu);
        for (auto it = pending_probes.begin(); it != pending_probes.end();)
        {
            if (now >= it->second.deadline)
            {
                expired.emplace_back(it->first, std::move(it->second));
                it = pending_probes.erase(it);
            }
            else
            {
                ++it;
            }
        }
        pending_probe_count.store(static_cast<uint32_t>(pending_probes.size()), std::memory_order_release);
    }
    for (auto& [pid, w] : expired)
    {
        engine->abort_request(pid);
        if (w.on_complete)
            w.on_complete(false, "probe timed out");
    }
}

// ---------------------------------------------------------------------------
// Immediate Unary Reactor (ControlService / Health / Unimplemented BlobService)
// ---------------------------------------------------------------------------

class GlmUnaryReactor final : public grpc::ServerGenericBidiReactor
{
public:
    explicit GlmUnaryReactor(std::function<Status(ByteBuffer const&, ByteBuffer*)> fn)
        : fn_(std::move(fn))
    {
        StartRead(&req_buf_);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            Finish(Status(StatusCode::CANCELLED, "read failed"));
            return;
        }
        Status st = fn_(req_buf_, &resp_buf_);
        if (!st.ok())
        {
            Finish(st);
            return;
        }
        StartWriteAndFinish(&resp_buf_, grpc::WriteOptions(), Status::OK);
    }

    void OnDone() override
    {
        delete this;
    }

private:
    std::function<Status(ByteBuffer const&, ByteBuffer*)> fn_;
    ByteBuffer req_buf_;
    ByteBuffer resp_buf_;
};

// ---------------------------------------------------------------------------
// Async ControlService.Health Reactor (never blocks gRPC Callback threads)
// ---------------------------------------------------------------------------

class GlmControlHealthReactor final : public grpc::ServerGenericBidiReactor
{
public:
    explicit GlmControlHealthReactor(std::shared_ptr<CoreState> st)
        : st_(std::move(st))
    {
        StartRead(&req_buf_);
    }

    void AddHold() noexcept
    {
        holds_.fetch_add(1, std::memory_order_relaxed);
    }

    void RemoveHold() noexcept
    {
        if (holds_.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            delete this;
        }
    }

    void OnReadDone(bool ok) override
    {
        AddHold();
        ReactorHoldGuard<GlmControlHealthReactor> read_guard(this);
        bool cancelled_before_read = false;
        {
            std::lock_guard lk(mu_);
            reading_ = false;
            cancelled_before_read = cancelled_;
        }
        if (!ok || cancelled_before_read)
        {
            finish_once(Status(StatusCode::CANCELLED, ok ? "health probe cancelled" : "read failed"), nullptr);
            return;
        }
        pb::HealthRequest req;
        if (!parse_from_buffer(req_buf_, req))
        {
            finish_once(Status(StatusCode::INVALID_ARGUMENT, "invalid HealthRequest"), nullptr);
            return;
        }

        pb::HealthState hs;
        std::string fatal;
        int64_t pid = 0;
        bool probe_aborted_early = false;
        {
            std::lock_guard lk(st_->mu);
            hs = st_->health;
            fatal = st_->fatal_reason;
            bool const engine_ok = (hs == pb::HEALTH_STATE_SERVING || hs == pb::HEALTH_STATE_DEGRADED);
            if (req.probe() && engine_ok)
            {
                if (st_->stopping || st_->health == pb::HEALTH_STATE_DEAD)
                {
                    probe_aborted_early = true;
                }
                else
                {
                    pid = st_->next_engine_id++;
                }
            }
        }

        bool const engine_ok = (hs == pb::HEALTH_STATE_SERVING || hs == pb::HEALTH_STATE_DEGRADED);
        pb::HealthResponse resp;
        auto* c1 = resp.add_checks();
        c1->set_name("executor_loop");
        c1->set_ok(engine_ok);
        c1->set_message(engine_ok ? "ok" : (fatal.empty() ? "not serving" : fatal));
        auto* c2 = resp.add_checks();
        c2->set_name("adapter");
        c2->set_ok(hs != pb::HEALTH_STATE_DEAD);
        c2->set_message(hs != pb::HEALTH_STATE_DEAD ? "ok" : "engine dead");

        if (!req.probe() || !engine_ok)
        {
            resp.set_state(hs);
            ByteBuffer payload = serialize_to_buffer(resp);
            finish_once(Status::OK, &payload);
            return;
        }

        if (probe_aborted_early)
        {
            complete_with_probe_result(hs, std::move(resp), false, "server shutting down");
            return;
        }

        // Register async probe waiter (completed by response_pump_loop, fail_all_probes,
        // or sweep_expired_probes without blocking any gRPC callback thread).
        {
            std::lock_guard lk(mu_);
            if (finished_ || cancelled_)
            {
                if (!finished_)
                {
                    finished_ = true;
                    cancelled_before_read = true;
                }
                else
                {
                    return;
                }
            }
            else
            {
                base_state_ = hs;
                base_resp_ = std::move(resp);
                probe_id_ = pid;
            }
        }
        if (cancelled_before_read)
        {
            Finish(Status(StatusCode::CANCELLED, "health probe cancelled"));
            return;
        }

        AddHold();
        ReactorHoldGuard<GlmControlHealthReactor> cb_guard(this);
        bool already_shutdown = false;
        {
            std::lock_guard plk(st_->probe_mu);
            if (st_->probe_shutdown)
            {
                already_shutdown = true;
            }
            else
            {
                auto holder = std::make_shared<ReactorHoldGuard<GlmControlHealthReactor>>(std::move(cb_guard));
                st_->pending_probes[pid] = CoreState::ProbeWaiter{
                    [this, holder = std::move(holder)](bool probe_ok, std::string const& probe_msg)
                    {
                        pb::HealthState hs_copy;
                        pb::HealthResponse resp_copy;
                        {
                            std::lock_guard lk(mu_);
                            if (finished_)
                                return;
                            hs_copy = base_state_;
                            resp_copy = base_resp_;
                        }
                        complete_with_probe_result(hs_copy, std::move(resp_copy), probe_ok, probe_msg);
                    },
                    std::chrono::steady_clock::now() + std::chrono::seconds(30),
                };
                st_->pending_probe_count.store(
                    static_cast<uint32_t>(st_->pending_probes.size()), std::memory_order_release);
            }
        }
        if (already_shutdown)
        {
            pb::HealthState hs_copy;
            pb::HealthResponse resp_copy;
            {
                std::lock_guard lk(mu_);
                hs_copy = base_state_;
                resp_copy = base_resp_;
            }
            complete_with_probe_result(hs_copy, std::move(resp_copy), false, "server shutting down");
            return;
        }

        // Re-check cancelled_ in case OnCancel() fired between setting probe_id_ and
        // inserting into pending_probes.
        bool cancelled_after_insert = false;
        {
            std::lock_guard lk(mu_);
            cancelled_after_insert = cancelled_;
        }
        if (cancelled_after_insert)
        {
            CoreState::ProbeWaiter dropped;
            {
                std::lock_guard plk(st_->probe_mu);
                st_->erase_probe_locked(pid, &dropped);
            }
            finish_once(Status(StatusCode::CANCELLED, "health probe cancelled"), nullptr);
            return;
        }

        SamplingConfig sp;
        sp.max_tokens = 1;
        sp.temperature = 0.0f;
        sp.ignore_eos = true;
        try
        {
            st_->engine->add_request(pid, std::vector<int>{1}, sp);
        }
        catch (std::exception const& e)
        {
            st_->complete_probe(pid, false, e.what());
            return;
        }

        // If OnCancel() fired concurrently while add_request() ran, abort the newly submitted probe.
        bool abort_after_add = false;
        {
            std::lock_guard lk(mu_);
            abort_after_add = cancelled_;
        }
        if (abort_after_add)
        {
            CoreState::ProbeWaiter dropped;
            {
                std::lock_guard plk(st_->probe_mu);
                st_->erase_probe_locked(pid, &dropped);
            }
            st_->engine->abort_request(pid);
        }
    }

    void OnCancel() override
    {
        AddHold();
        ReactorHoldGuard<GlmControlHealthReactor> cancel_guard(this);
        int64_t pid_to_abort = 0;
        bool still_reading = false;
        {
            std::lock_guard lk(mu_);
            cancelled_ = true;
            still_reading = reading_;
            pid_to_abort = probe_id_;
        }
        if (pid_to_abort != 0)
        {
            CoreState::ProbeWaiter dropped;
            bool erased = false;
            {
                std::lock_guard plk(st_->probe_mu);
                erased = st_->erase_probe_locked(pid_to_abort, &dropped);
            }
            if (erased)
            {
                st_->engine->abort_request(pid_to_abort);
            }
        }
        if (!still_reading)
        {
            finish_once(Status(StatusCode::CANCELLED, "health probe cancelled"), nullptr);
        }
    }

    void OnDone() override
    {
        RemoveHold();
    }

private:
    void complete_with_probe_result(
        pb::HealthState hs, pb::HealthResponse resp, bool probe_ok, std::string const& probe_msg)
    {
        auto* cp = resp.add_checks();
        cp->set_name("inference_probe");
        cp->set_ok(probe_ok);
        cp->set_message(probe_msg);
        if (!probe_ok && hs == pb::HEALTH_STATE_SERVING)
        {
            hs = pb::HEALTH_STATE_DEGRADED;
        }
        resp.set_state(hs);
        ByteBuffer payload = serialize_to_buffer(resp);
        finish_once(Status::OK, &payload);
    }

    void finish_once(Status const& st, ByteBuffer* payload)
    {
        bool do_write_finish = false;
        bool do_finish = false;
        {
            std::lock_guard lk(mu_);
            if (finished_)
                return;
            finished_ = true;
            if (payload != nullptr && st.ok())
            {
                resp_buf_ = std::move(*payload);
                do_write_finish = true;
            }
            else
            {
                do_finish = true;
            }
        }
        if (do_write_finish)
        {
            StartWriteAndFinish(&resp_buf_, grpc::WriteOptions(), Status::OK);
        }
        else if (do_finish)
        {
            Finish(st);
        }
    }

    std::shared_ptr<CoreState> st_;
    std::mutex mu_;
    std::atomic<int> holds_{1};
    bool reading_ = true;
    bool finished_ = false;
    bool cancelled_ = false;
    int64_t probe_id_ = 0;
    pb::HealthState base_state_ = pb::HEALTH_STATE_UNSPECIFIED;
    pb::HealthResponse base_resp_;
    ByteBuffer req_buf_;
    ByteBuffer resp_buf_;
};

// ---------------------------------------------------------------------------
// SessionService.Stream Bidi Reactor (pure C++, zero GIL, direct EnginePort)
// ---------------------------------------------------------------------------

class GlmSessionReactor final : public grpc::ServerGenericBidiReactor
{
public:
    GlmSessionReactor(std::shared_ptr<CoreState> st, grpc::GenericCallbackServerContext* ctx)
        : st_(std::move(st))
        , ctx_(ctx)
    {
        apply_core_affinity_once(st_->opts.grpc_cores);
        StartRead(&read_buf_);
    }

    // External hold refcount so OnDone() cannot delete `this` while background threads
    // (kick_session / abort_slow_consumer_session) are calling methods on this reactor.
    // AddHold() is invoked while holding sess_->mu with sess_->reactor == this.
    void AddHold() noexcept
    {
        holds_.fetch_add(1, std::memory_order_relaxed);
    }

    void RemoveHold() noexcept
    {
        if (holds_.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            delete this;
        }
    }

    void kick_write()
    {
        bool do_write = false;
        bool do_finish = false;
        bool tripped_sc = false;
        Status fin_st = Status::OK;
        {
            std::lock_guard lk(write_mu_);
            prepare_next_locked(&do_write, &do_finish, &fin_st, &tripped_sc);
        }
        if (tripped_sc)
        {
            abort_inflight_requests_only();
        }
        if (do_write)
            StartWrite(&write_buf_);
        else if (do_finish)
            Finish(fin_st);
    }

    // Invoked under AddHold when slow-consumer protection (FC-22 / FC-23) tripped.
    // Cancels any stuck HTTP/2 write or drives stream Finish, and immediately aborts
    // in-flight engine requests without waiting for OnDone().
    void force_abort_slow_consumer()
    {
        abort_inflight_requests_only();

        bool do_finish = false;
        bool do_cancel = false;
        Status fin_st(StatusCode::UNAVAILABLE, "slow consumer");
        {
            std::lock_guard lk(write_mu_);
            if (done_)
                return;
            if (sess_)
            {
                std::lock_guard slk(sess_->mu);
                if (sess_->abort_with_status)
                    fin_st = sess_->abort_status;
            }
            record_pending_finish_locked(fin_st);
            if (writing_ && !finished_)
            {
                // Writing is blocked (e.g. HTTP/2 flow-control backpressure): TryCancel()
                // interrupts the stuck StartWrite so OnWriteDone(false)/OnReadDone(false)
                // can unwind and call Finish(final_status_).
                if (!try_cancelled_ && ctx_ != nullptr)
                {
                    try_cancelled_ = true;
                    do_cancel = true;
                    ++active_ctx_ops_;
                }
            }
            else if (try_claim_finish_locked(&fin_st))
            {
                // No write in flight and OnReadDone is not executing (either idle in StartRead
                // or already EOF): Finish(UNAVAILABLE) terminates the stream with exact
                // UNAVAILABLE slow-consumer status and cancels any idle StartRead cleanly.
                // OnReadDone(false) will observe finished_ == true and never call StartRead/Finish again.
                do_finish = true;
            }
            // If in_read_callback_ or starting_read_ is true, OnReadDone will observe abort_pending_
            // at its exit (in maybe_continue_reading_or_finish) and drive the single Finish(final_status_).
        }
        if (do_finish)
        {
            Finish(fin_st);
        }
        else if (do_cancel)
        {
            ctx_->TryCancel();
            release_ctx_op();
        }
    }

    void OnReadDone(bool ok) override
    {
        AddHold();
        ReactorHoldGuard<GlmSessionReactor> read_guard(this);
        apply_core_affinity_once(st_->opts.grpc_cores);
        {
            std::lock_guard lk(write_mu_);
            reading_ = false;
            in_read_callback_ = true;
        }

        if (!ok)
        {
            handle_client_eof();
            return;
        }
        pb::ClientMessage msg;
        if (!parse_from_buffer(read_buf_, msg))
        {
            abort_stream(Status(StatusCode::INVALID_ARGUMENT, "malformed ClientMessage"));
            return;
        }

        if (!opened_)
        {
            if (msg.payload_case() != pb::ClientMessage::kOpen)
            {
                abort_stream(Status(StatusCode::INVALID_ARGUMENT, "first message must be SessionOpen"));
                return;
            }
            if (!handle_session_open(msg.open()))
                return;
            maybe_continue_reading_or_finish();
            return;
        }

        switch (msg.payload_case())
        {
        case pb::ClientMessage::kOpen:
            abort_stream(Status(StatusCode::INVALID_ARGUMENT, "duplicate SessionOpen"));
            return;
        case pb::ClientMessage::kSubmitBatch:
            if (!handle_submit_batch(msg.submit_batch()))
                return;
            break;
        case pb::ClientMessage::kCancelBatch: handle_cancel_batch(msg.cancel_batch()); break;
        case pb::ClientMessage::kProgress: handle_progress(msg.progress().consumed_frame_seq()); break;
        default: break;
        }

        maybe_continue_reading_or_finish();
    }

    void OnWriteDone(bool ok) override
    {
        bool do_write = false;
        bool do_finish = false;
        bool tripped_sc = false;
        Status fin_st = Status::OK;
        {
            std::lock_guard lk(write_mu_);
            writing_ = false;
            if (!ok)
            {
                cancelled_ = true;
                record_pending_finish_locked(Status(StatusCode::CANCELLED, "write failed"));
                do_finish = try_claim_finish_locked(&fin_st);
            }
            else if (last_was_dead_)
            {
                record_pending_finish_locked(Status::OK);
                do_finish = try_claim_finish_locked(&fin_st);
            }
            else if (abort_pending_)
            {
                // A previous abort_stream / force_abort_slow_consumer / handle_client_eof
                // recorded final_status_ while this write was in flight; do not start another write.
                do_finish = try_claim_finish_locked(&fin_st);
            }
            else
            {
                prepare_next_locked(&do_write, &do_finish, &fin_st, &tripped_sc);
            }
        }
        if (tripped_sc)
        {
            abort_inflight_requests_only();
        }
        if (do_write)
            StartWrite(&write_buf_);
        else if (do_finish)
            Finish(fin_st);
    }

    void OnCancel() override
    {
        bool do_finish = false;
        Status fin_st(StatusCode::CANCELLED, "session cancelled");
        {
            std::lock_guard lk(write_mu_);
            cancelled_ = true;
            record_pending_finish_locked(Status(StatusCode::CANCELLED, "session cancelled"));
            if (!reading_)
            {
                do_finish = try_claim_finish_locked(&fin_st);
            }
        }
        cleanup_session(/*detach_reactor=*/false);
        if (do_finish)
            Finish(fin_st);
    }

    void OnDone() override
    {
        // Wait for any concurrent external ctx_->TryCancel() call (acquired under write_mu_
        // before done_ was set) to return before gRPC releases GenericCallbackServerContext*
        // immediately after OnDone() returns.
        {
            std::unique_lock lk(write_mu_);
            done_ = true;
            ctx_ops_cv_.wait(lk, [&] { return active_ctx_ops_ == 0; });
        }
        cleanup_session(/*detach_reactor=*/true);
        RemoveHold();
    }

private:
    void release_ctx_op()
    {
        std::lock_guard lk(write_mu_);
        if (active_ctx_ops_ > 0 && --active_ctx_ops_ == 0 && done_)
        {
            ctx_ops_cv_.notify_all();
        }
    }

    void record_pending_finish_locked(Status const& st)
    {
        if (!abort_pending_)
        {
            abort_pending_ = true;
            final_status_ = st;
        }
    }

    bool try_claim_finish_locked(Status* out_status)
    {
        if (in_read_callback_ || starting_read_ || writing_ || finished_)
            return false;
        finished_ = true;
        *out_status = final_status_;
        return true;
    }

    void maybe_continue_reading_or_finish()
    {
        bool do_read = false;
        bool do_write = false;
        bool do_finish = false;
        bool tripped_sc = false;
        Status fin_st = Status::OK;
        {
            std::lock_guard lk(write_mu_);
            bool const closing = (sess_ && sess_->closing.load(std::memory_order_acquire));
            if (!finished_ && !cancelled_ && !abort_pending_ && !closing)
            {
                // Release in_read_callback_ and hold starting_read_ across StartRead(&read_buf_)
                // so a concurrent next OnReadDone can safely set in_read_callback_ = true without
                // clobbering, while concurrent writers/cancels still defer Finish() until StartRead
                // returns.
                in_read_callback_ = false;
                starting_read_ = true;
                reading_ = true;
                do_read = true;
            }
            else
            {
                in_read_callback_ = false;
                if (!writing_ && !finished_)
                {
                    prepare_next_locked(&do_write, &do_finish, &fin_st, &tripped_sc);
                    if (!do_write && !do_finish && !finished_)
                    {
                        bool should_finish = abort_pending_;
                        if (!should_finish && cancelled_)
                        {
                            record_pending_finish_locked(Status(StatusCode::CANCELLED, "session cancelled"));
                            should_finish = true;
                        }
                        if (should_finish && !reading_)
                        {
                            do_finish = try_claim_finish_locked(&fin_st);
                        }
                    }
                }
            }
        }
        if (do_read)
        {
            StartRead(&read_buf_);
            bool deferred_finish = false;
            Status deferred_st = Status::OK;
            {
                std::lock_guard lk(write_mu_);
                starting_read_ = false;
                if ((abort_pending_ || cancelled_) && !in_read_callback_ && !writing_ && !finished_)
                {
                    if (!abort_pending_)
                    {
                        record_pending_finish_locked(Status(StatusCode::CANCELLED, "session cancelled"));
                    }
                    deferred_finish = try_claim_finish_locked(&deferred_st);
                }
            }
            if (deferred_finish)
            {
                Finish(deferred_st);
            }
            return;
        }
        if (tripped_sc)
        {
            abort_inflight_requests_only();
        }
        if (do_write)
            StartWrite(&write_buf_);
        else if (do_finish)
            Finish(fin_st);
    }

    // Abort in-flight engine requests immediately without tearing down sess_->reactor
    // (safe to call while Finish() is still pending).
    void abort_inflight_requests_only()
    {
        if (!sess_)
            return;
        std::vector<int64_t> to_abort;
        {
            std::lock_guard slk(sess_->mu);
            sess_->inflight.for_each(
                [&to_abort](uint64_t, std::shared_ptr<InflightRequest>& inf)
                {
                    if (!inf->done.exchange(true, std::memory_order_acq_rel))
                    {
                        to_abort.push_back(inf->engine_id);
                    }
                });
            sess_->inflight.clear();
        }
        if (!to_abort.empty())
        {
            {
                std::lock_guard lk(st_->mu);
                for (int64_t eid : to_abort)
                {
                    st_->erase_engine_id_deferred_locked(eid);
                }
            }
            for (int64_t eid : to_abort)
            {
                st_->engine->abort_request(eid);
            }
        }
    }

    void abort_stream(Status status)
    {
        bool do_finish = false;
        bool do_cancel = false;
        Status fin_st = status;
        {
            std::lock_guard lk(write_mu_);
            in_read_callback_ = false;
            if (sess_)
            {
                std::lock_guard slk(sess_->mu);
                sess_->closing.store(true, std::memory_order_release);
                sess_->abort_with_status = true;
                sess_->abort_status = status;
                sess_->clear_outbox_locked();
            }
            record_pending_finish_locked(status);
            if (!reading_ && !writing_ && !finished_)
            {
                finished_ = true;
                do_finish = true;
                fin_st = final_status_;
            }
            else if (writing_ && !finished_ && !try_cancelled_ && !done_ && ctx_ != nullptr)
            {
                try_cancelled_ = true;
                do_cancel = true;
                ++active_ctx_ops_;
            }
        }
        cleanup_session(/*detach_reactor=*/false);
        if (do_finish)
            Finish(fin_st);
        else if (do_cancel)
        {
            ctx_->TryCancel();
            release_ctx_op();
        }
    }

    void handle_client_eof()
    {
        bool do_finish = false;
        Status fin_st = Status::OK;
        {
            std::lock_guard lk(write_mu_);
            in_read_callback_ = false;
            if (sess_)
            {
                std::lock_guard slk(sess_->mu);
                sess_->closing.store(true, std::memory_order_release);
                if (!sess_->abort_with_status)
                {
                    sess_->abort_with_status = true;
                    sess_->abort_status = Status::OK;
                }
            }
            record_pending_finish_locked(cancelled_ ? Status(StatusCode::CANCELLED, "session cancelled") : Status::OK);
            if (!reading_ && !writing_ && !finished_)
            {
                finished_ = true;
                do_finish = true;
                fin_st = final_status_;
            }
        }
        cleanup_session(/*detach_reactor=*/false);
        if (do_finish)
            Finish(fin_st);
    }

    bool handle_session_open(pb::SessionOpen const& open)
    {
        if (open.version().major() != kProtocolMajor)
        {
            abort_stream(Status(StatusCode::FAILED_PRECONDITION,
                "unsupported protocol major version " + std::to_string(open.version().major()) + " (expected 1)"));
            return false;
        }

        // Step 1: check st_->mu for stopping / DEAD; unlock st_->mu BEFORE calling abort_stream().
        bool reject_dead = false;
        bool reject_stopping = false;
        std::string dead_reason;
        pb::Capabilities caps_snapshot;
        uint64_t sid = 0;
        {
            std::lock_guard lk(st_->mu);
            if (st_->stopping)
            {
                reject_stopping = true;
            }
            else if (st_->health == pb::HEALTH_STATE_DEAD)
            {
                reject_dead = true;
                dead_reason = st_->fatal_reason;
            }
            else
            {
                sid = st_->next_session_id++;
                caps_snapshot = st_->caps;
            }
        }
        if (reject_stopping)
        {
            abort_stream(Status(StatusCode::UNAVAILABLE, "server shutting down"));
            return false;
        }
        if (reject_dead)
        {
            abort_stream(Status(StatusCode::UNAVAILABLE, "engine dead: " + dead_reason));
            return false;
        }

        auto new_sess = std::make_shared<SessionCtx>();
        new_sess->session_id = sid;
        new_sess->frontend_label = open.frontend_label();
        new_sess->effective_minor = std::min<uint32_t>(open.version().minor(), kProtocolMinor);
        new_sess->reactor = this;

        // Build SessionAccepted message directly into a gRPC ByteBuffer.
        pb::ServerMessage resp_msg;
        auto* acc = resp_msg.mutable_accepted();
        acc->set_session_id(new_sess->session_id);
        acc->mutable_version()->set_major(kProtocolMajor);
        acc->mutable_version()->set_minor(new_sess->effective_minor);
        *acc->mutable_capabilities() = std::move(caps_snapshot);
        *acc->mutable_limits() = st_->opts.session_limits;
        acc->set_host_clock_ns(steady_now_ns());
        ByteBuffer acc_buf = serialize_to_buffer(resp_msg);

        // Step 2: reserve writing_ = true under write_mu_ BEFORE publishing into st_->sessions
        // so SessionAccepted is strictly the first ServerMessage on the wire.
        bool can_write = false;
        bool do_finish = false;
        Status fin_st = Status::OK;
        {
            std::lock_guard lk(write_mu_);
            if (finished_ || cancelled_ || abort_pending_ || writing_)
            {
                in_read_callback_ = false;
                if (!reading_)
                {
                    record_pending_finish_locked(
                        cancelled_ ? Status(StatusCode::CANCELLED, "session cancelled") : Status::OK);
                    do_finish = try_claim_finish_locked(&fin_st);
                }
            }
            else
            {
                sess_ = new_sess;
                opened_ = true;
                write_buf_ = std::move(acc_buf);
                writing_ = true;
                can_write = true;
            }
        }
        if (!can_write)
        {
            if (do_finish)
                Finish(fin_st);
            return false;
        }

        // Step 3: register in st_->sessions under st_->mu (write_mu_ is NOT held).
        // Re-check stopping / DEAD in case they transitioned between Step 1 and Step 3.
        bool aborted_on_register = false;
        Status reg_err_status = Status::OK;
        {
            std::lock_guard lk(st_->mu);
            if (st_->stopping)
            {
                aborted_on_register = true;
                reg_err_status = Status(StatusCode::UNAVAILABLE, "server shutting down");
            }
            else if (st_->health == pb::HEALTH_STATE_DEAD)
            {
                aborted_on_register = true;
                reg_err_status = Status(StatusCode::UNAVAILABLE, "engine dead: " + st_->fatal_reason);
            }
            else
            {
                bool const req_stats = open.has_want() && open.want().want_iteration_stats();
                new_sess->requested_iteration_stats = req_stats;
                bool grant_stats = false;
                if (req_stats && st_->stats_subscriber_session_id == 0)
                {
                    st_->stats_subscriber_session_id = new_sess->session_id;
                    grant_stats = true;
                }
                new_sess->want_iteration_stats = grant_stats;
                st_->sessions[new_sess->session_id] = new_sess;
            }
        }

        if (aborted_on_register)
        {
            {
                std::lock_guard lk(write_mu_);
                writing_ = false;
                write_buf_.Clear();
            }
            abort_stream(reg_err_status);
            return false;
        }

        // Step 4: start write outside all locks.
        StartWrite(&write_buf_);
        return true;
    }

    void handle_progress(uint64_t consumed_seq)
    {
        if (!sess_ || consumed_seq == 0)
            return;
        std::lock_guard slk(sess_->mu);
        if (consumed_seq <= sess_->consumed_frame_seq)
            return;
        sess_->consumed_frame_seq = std::min(consumed_seq, sess_->emitted_frame_seq);
        while (!sess_->unacked_frames.empty() && sess_->unacked_frames.front().first <= sess_->consumed_frame_seq)
        {
            size_t sz = sess_->unacked_frames.front().second;
            sess_->unacked_frames.pop_front();
            sess_->unacked_bytes = (sess_->unacked_bytes > sz) ? (sess_->unacked_bytes - sz) : 0;
        }
        sess_->stall_since_ns = 0;
    }

    bool handle_submit_batch(pb::SubmitBatch const& batch)
    {
        if (!sess_)
            return true;

        auto const& lim = st_->opts.session_limits;
        if (lim.max_submit_batch() > 0 && static_cast<uint32_t>(batch.requests_size()) > lim.max_submit_batch())
        {
            abort_stream(Status(StatusCode::INVALID_ARGUMENT, "SubmitBatch exceeds max_submit_batch"));
            return false;
        }
        if (lim.max_submit_bytes() > 0 && batch.ByteSizeLong() > lim.max_submit_bytes())
        {
            abort_stream(Status(StatusCode::INVALID_ARGUMENT, "SubmitBatch exceeds max_submit_bytes"));
            return false;
        }

        if (batch.consumed_frame_seq() > 0)
        {
            handle_progress(batch.consumed_frame_seq());
        }

        // O1 fence: activate before registering any handle in sess_->inflight / st_->by_engine_id
        // or calling add_request(), so concurrent response_pump_loop / handle_engine_dead / stop()
        // cannot emit rows for this batch ahead of its SubmitAck.
        struct SubmitFenceGuard
        {
            SessionCtx* s = nullptr;
            bool committed = false;

            explicit SubmitFenceGuard(SessionCtx* sess)
                : s(sess)
            {
            }

            ~SubmitFenceGuard()
            {
                if (!committed && s != nullptr)
                {
                    std::lock_guard slk(s->mu);
                    if (!s->closing.load(std::memory_order_acquire))
                    {
                        for (auto& u : s->staged_during_submit)
                        {
                            s->push_outbox_locked(std::move(u));
                        }
                    }
                    s->staged_during_submit.clear();
                    s->submit_in_progress = false;
                }
            }
        };

        pb::SubmitAck ack;
        auto add_rej_simple
            = [&ack](uint32_t idx, uint64_t h, pb::ErrorCode code, char const* msg,
                  pb::RetryScope retry = pb::RETRY_SCOPE_NONE, bool fatal = false, char const* field = nullptr)
        {
            auto* rej = ack.add_rejected();
            rej->set_index(idx);
            rej->set_handle(h);
            auto* err = rej->mutable_error();
            err->set_code(code);
            if (retry != pb::RETRY_SCOPE_NONE)
                err->set_retry_scope(retry);
            err->set_message(msg);
            if (fatal)
                err->set_engine_fatal(true);
            if (field != nullptr)
                err->set_field(field);
        };

        uint32_t const n_reqs = static_cast<uint32_t>(batch.requests_size());
        std::vector<uint8_t> dup_handle_flags;
        dup_handle_flags.reserve(n_reqs);
        bool soft_overloaded = false;
        bool session_closing = false;
        {
            std::lock_guard slk(sess_->mu);
            session_closing = sess_->closing.load(std::memory_order_acquire);
            if (!session_closing)
            {
                sess_->submit_in_progress = true;
                ack.set_batch_seq(sess_->next_batch_seq++);
                size_t const unconsumed = sess_->outbox_bytes + sess_->unacked_bytes + sess_->encoding_bytes;
                if (lim.session_soft_unconsumed_bytes() > 0 && unconsumed > lim.session_soft_unconsumed_bytes())
                {
                    soft_overloaded = true;
                }
                // Reserve all explicitly present handles in the session-lifetime UsedHandleSet up front
                // so handles are never reused after REQUEST_DONE or rejection (request.proto).
                for (uint32_t idx = 0; idx < n_reqs; ++idx)
                {
                    auto const& req = batch.requests(static_cast<int>(idx));
                    bool is_dup = false;
                    if (req.has_handle())
                    {
                        uint64_t const h = req.handle();
                        bool const already_inflight = sess_->inflight.contains(h);
                        bool const newly_claimed = sess_->used_handles.insert(h);
                        is_dup = already_inflight || !newly_claimed;
                    }
                    dup_handle_flags.push_back(static_cast<uint8_t>(is_dup ? 1 : 0));
                }
            }
        }
        if (session_closing)
            return true;

        SubmitFenceGuard fence(sess_.get());

        bool engine_dead = false;
        bool draining = false;
        std::string dead_reason;
        {
            std::lock_guard lk(st_->mu);
            engine_dead = (st_->health == pb::HEALTH_STATE_DEAD);
            draining = st_->draining;
            dead_reason = st_->fatal_reason;
        }

        struct Candidate
        {
            uint32_t idx = 0;
            uint64_t handle = 0;
            ValidatedRequest vr;
        };

        std::vector<Candidate> candidates;
        if (!engine_dead && !draining && !soft_overloaded)
        {
            candidates.reserve(n_reqs);
        }

        for (uint32_t idx = 0; idx < n_reqs; ++idx)
        {
            auto const& req = batch.requests(static_cast<int>(idx));
            if (!req.has_handle())
            {
                add_rej_simple(idx, 0, pb::ERROR_CODE_INVALID_ARGUMENT, "request.handle is required",
                    pb::RETRY_SCOPE_NONE, false, "handle");
                continue;
            }
            uint64_t const h = req.handle();
            if (dup_handle_flags[idx] != 0)
            {
                add_rej_simple(idx, h, pb::ERROR_CODE_DUPLICATE_HANDLE, "duplicate handle in session",
                    pb::RETRY_SCOPE_NONE, false, "handle");
                continue;
            }
            if (engine_dead)
            {
                add_rej_simple(idx, h, pb::ERROR_CODE_ENGINE_DEAD,
                    dead_reason.empty() ? "engine dead" : dead_reason.c_str(), pb::RETRY_SCOPE_SAME_REQUEST,
                    /*fatal=*/true);
                continue;
            }
            if (draining)
            {
                add_rej_simple(idx, h, pb::ERROR_CODE_DRAINING, "server is draining", pb::RETRY_SCOPE_SAME_REQUEST);
                continue;
            }
            if (soft_overloaded)
            {
                add_rej_simple(idx, h, pb::ERROR_CODE_OVERLOADED, "session soft backpressure threshold exceeded",
                    pb::RETRY_SCOPE_SAME_REQUEST);
                continue;
            }
            if (lim.max_request_bytes() > 0 && req.ByteSizeLong() > lim.max_request_bytes())
            {
                add_rej_simple(idx, h, pb::ERROR_CODE_INVALID_ARGUMENT, "request exceeds max_request_bytes");
                continue;
            }

            ValidatedRequest vr;
            RejectError rerr;
            if (!validate_request(req, st_->info, st_->caps, vr, rerr))
            {
                auto* rej = ack.add_rejected();
                rej->set_index(idx);
                rej->set_handle(h);
                *rej->mutable_error() = rerr.to_proto();
                continue;
            }
            candidates.push_back(Candidate{idx, h, std::move(vr)});
        }

        struct SubmitEntry
        {
            uint32_t idx = 0;
            std::shared_ptr<InflightRequest> inf;
            bool submitted = false;
        };

        std::vector<SubmitEntry> to_submit;

        // Pass 2: max_inflight_requests check & InflightRequest creation under one sess_->mu lock.
        if (!candidates.empty())
        {
            to_submit.reserve(candidates.size());

            uint64_t const accept_ns = steady_now_ns();
            uint32_t const max_inf = lim.max_inflight_requests();
            {
                std::lock_guard slk(sess_->mu);
                if (sess_->closing.load(std::memory_order_acquire))
                {
                    session_closing = true;
                }
                else
                {
                    size_t const cur_inflight = sess_->inflight.size();
                    for (auto& c : candidates)
                    {
                        if (max_inf > 0 && cur_inflight + to_submit.size() >= max_inf)
                        {
                            add_rej_simple(c.idx, c.handle, pb::ERROR_CODE_OVERLOADED, "max_inflight_requests reached",
                                pb::RETRY_SCOPE_SAME_REQUEST);
                            continue;
                        }

                        auto inf = std::make_shared<InflightRequest>();
                        inf->session_id = sess_->session_id;
                        inf->handle = c.handle;
                        inf->req = std::move(c.vr);
                        inf->accept_ns = accept_ns;
                        to_submit.push_back(SubmitEntry{c.idx, std::move(inf), false});
                    }
                }
            }
        }

        // Pass 3: allocate engine_ids & register st_->by_engine_id under one st_->mu lock,
        // then submit into glm::Engine moving prompt_tokens + sampling (zero copy).
        std::vector<int64_t> failed_eids;
        std::vector<int64_t> orphan_eids;
        if (!session_closing && !to_submit.empty())
        {
            bool dead_now = false;
            bool draining_now = false;
            std::string dead_msg;
            {
                std::lock_guard lk(st_->mu);
                if (st_->health == pb::HEALTH_STATE_DEAD)
                {
                    dead_now = true;
                    dead_msg = st_->fatal_reason;
                }
                else if (st_->draining)
                {
                    draining_now = true;
                }
                else
                {
                    st_->by_engine_id.reserve(st_->by_engine_id.size() + to_submit.size());
                    for (auto& entry : to_submit)
                    {
                        entry.inf->engine_id = st_->next_engine_id++;
                        st_->by_engine_id.insert_or_assign(entry.inf->engine_id, entry.inf);
                    }
                }
            }

            if (dead_now || draining_now)
            {
                for (auto const& entry : to_submit)
                {
                    if (dead_now)
                    {
                        add_rej_simple(entry.idx, entry.inf->handle, pb::ERROR_CODE_ENGINE_DEAD,
                            dead_msg.empty() ? "engine dead" : dead_msg.c_str(), pb::RETRY_SCOPE_SAME_REQUEST,
                            /*fatal=*/true);
                    }
                    else
                    {
                        add_rej_simple(entry.idx, entry.inf->handle, pb::ERROR_CODE_DRAINING, "server is draining",
                            pb::RETRY_SCOPE_SAME_REQUEST);
                    }
                }
                to_submit.clear();
            }
            else
            {
                uint64_t accepted_cnt = 0;
                for (size_t i = 0; i < to_submit.size(); ++i)
                {
                    auto& entry = to_submit[i];
                    auto& inf = entry.inf;
                    if (sess_->closing.load(std::memory_order_acquire))
                    {
                        session_closing = true;
                        for (size_t j = i; j < to_submit.size(); ++j)
                            failed_eids.push_back(to_submit[j].inf->engine_id);
                        break;
                    }
                    try
                    {
                        st_->engine->add_request(
                            inf->engine_id, std::move(inf->req.prompt_tokens), std::move(inf->req.sampling));
                        entry.submitted = true;
                        ++accepted_cnt;
                    }
                    catch (std::exception const& e)
                    {
                        failed_eids.push_back(inf->engine_id);
                        add_rej_simple(entry.idx, inf->handle, pb::ERROR_CODE_INVALID_ARGUMENT, e.what());
                    }
                }
                if (accepted_cnt > 0)
                {
                    st_->accepted_aggregated.fetch_add(accepted_cnt, std::memory_order_relaxed);
                }
            }
        }

        // Pass 4: register submitted requests in sess_->inflight and atomically commit SubmitAck +
        // staged rows (O1 fence) under one sess_->mu lock.
        std::vector<std::pair<uint32_t, uint64_t>> dead_after_add_rejs;
        std::vector<FrameRow> dead_after_add_rows;
        bool need_kick = false;
        {
            std::lock_guard slk(sess_->mu);
            bool const closing_now = sess_->closing.load(std::memory_order_acquire);
            bool const dead_emitted = sess_->dead_notice_emitted;
            std::string const& dead_why = !sess_->dead_notice_reason.empty() ? sess_->dead_notice_reason : dead_reason;
            pb::ErrorInfo dead_err_pb;
            if (dead_emitted)
            {
                dead_err_pb.set_code(pb::ERROR_CODE_ENGINE_DEAD);
                dead_err_pb.set_retry_scope(pb::RETRY_SCOPE_SAME_REQUEST);
                dead_err_pb.set_message(dead_why.empty() ? "engine dead" : dead_why);
                dead_err_pb.set_engine_fatal(true);
            }
            for (auto& entry : to_submit)
            {
                if (!entry.submitted)
                    continue;
                auto& inf = entry.inf;
                if (closing_now)
                {
                    if (!inf->done.exchange(true, std::memory_order_acq_rel))
                        orphan_eids.push_back(inf->engine_id);
                }
                else if (dead_emitted)
                {
                    if (!inf->done.exchange(true, std::memory_order_acq_rel))
                    {
                        orphan_eids.push_back(inf->engine_id);
                        if (!inf->first_row_emitted.load(std::memory_order_acquire))
                        {
                            dead_after_add_rejs.emplace_back(entry.idx, inf->handle);
                        }
                        else
                        {
                            dead_after_add_rows.push_back(build_synthetic_terminal_row(
                                *inf, pb::FINISH_REASON_ERROR, pb::CANCEL_REASON_UNSPECIFIED, &dead_err_pb));
                        }
                    }
                }
                else if (!inf->done.load(std::memory_order_acquire))
                {
                    sess_->inflight.insert_or_assign(inf->handle, inf);
                }
            }

            if (!closing_now)
            {
                if (!dead_after_add_rejs.empty())
                {
                    for (auto const& [idx, h] : dead_after_add_rejs)
                    {
                        add_rej_simple(idx, h, pb::ERROR_CODE_ENGINE_DEAD,
                            dead_why.empty() ? "engine dead" : dead_why.c_str(), pb::RETRY_SCOPE_SAME_REQUEST,
                            /*fatal=*/true);
                    }
                }
                // Preserve rejected index order for Protocol-1 clients when rejections came from multiple passes.
                if (ack.rejected_size() > 1)
                {
                    auto* rejs = ack.mutable_rejected();
                    std::sort(
                        rejs->begin(), rejs->end(), [](auto const& a, auto const& b) { return a.index() < b.index(); });
                }
                OutboxUnit u;
                u.kind = OutboxUnit::kAck;
                u.ack = std::move(ack);
                u.approx_bytes = u.ack.ByteSizeLong() + 16;
                sess_->outbox_bytes += u.approx_bytes;
                sess_->push_outbox_locked(std::move(u));
                if (!dead_after_add_rows.empty())
                {
                    OutboxUnit du;
                    du.kind = OutboxUnit::kRows;
                    du.iter_no = st_->iter_counter.fetch_add(1, std::memory_order_relaxed) + 1;
                    size_t approx = 64;
                    for (auto const& row : dead_after_add_rows)
                        approx += estimate_row_bytes(row);
                    du.approx_bytes = approx;
                    du.rows = std::move(dead_after_add_rows);
                    sess_->outbox_bytes += du.approx_bytes;
                    // Insert terminal error rows ahead of any staged ENGINE_DEAD notice so clients
                    // close out handles that already received a non-final row before the dead notice.
                    bool inserted = false;
                    for (auto& su : sess_->staged_during_submit)
                    {
                        if (!inserted && su.kind == OutboxUnit::kNotice
                            && su.notice.kind() == pb::SESSION_NOTICE_KIND_ENGINE_DEAD)
                        {
                            sess_->push_outbox_locked(std::move(du));
                            inserted = true;
                        }
                        sess_->push_outbox_locked(std::move(su));
                    }
                    if (!inserted)
                        sess_->push_outbox_locked(std::move(du));
                }
                else
                {
                    for (auto& su : sess_->staged_during_submit)
                    {
                        sess_->push_outbox_locked(std::move(su));
                    }
                }
                need_kick = true;
            }
            sess_->staged_during_submit.clear();
            sess_->submit_in_progress = false;
            fence.committed = true;
        }

        if (!failed_eids.empty() || !orphan_eids.empty())
        {
            {
                std::lock_guard lk(st_->mu);
                for (int64_t eid : failed_eids)
                    st_->erase_engine_id_deferred_locked(eid);
                for (int64_t eid : orphan_eids)
                    st_->erase_engine_id_deferred_locked(eid);
            }
            for (int64_t eid : orphan_eids)
            {
                st_->engine->abort_request(eid);
            }
        }
        if (need_kick)
            kick_write();
        return true;
    }

    void handle_cancel_batch(pb::CancelBatch const& cb)
    {
        if (!sess_)
            return;
        if (cb.consumed_frame_seq() > 0)
        {
            handle_progress(cb.consumed_frame_seq());
        }
        std::vector<int64_t> engine_ids_to_abort;
        {
            std::lock_guard slk(sess_->mu);
            if (cb.all())
            {
                pb::CancelReason r = cb.all_reason() != pb::CANCEL_REASON_UNSPECIFIED
                    ? cb.all_reason()
                    : pb::CANCEL_REASON_CLIENT_DISCONNECTED;
                sess_->inflight.for_each(
                    [r, &engine_ids_to_abort](uint64_t, std::shared_ptr<InflightRequest>& inf)
                    {
                        if (!inf->done.load(std::memory_order_acquire))
                        {
                            inf->cancel_reason.store(r, std::memory_order_release);
                            engine_ids_to_abort.push_back(inf->engine_id);
                        }
                    });
            }
            else
            {
                for (auto const& item : cb.cancels())
                {
                    auto* inf_ptr = sess_->inflight.find(item.handle());
                    if (inf_ptr != nullptr && !(*inf_ptr)->done.load(std::memory_order_acquire))
                    {
                        pb::CancelReason r = item.reason() != pb::CANCEL_REASON_UNSPECIFIED
                            ? item.reason()
                            : pb::CANCEL_REASON_CLIENT_DISCONNECTED;
                        (*inf_ptr)->cancel_reason.store(r, std::memory_order_release);
                        engine_ids_to_abort.push_back((*inf_ptr)->engine_id);
                    }
                }
            }
        }
        for (int64_t eid : engine_ids_to_abort)
        {
            st_->engine->abort_request(eid);
        }
    }

    // Idempotent teardown. Never nests sess_->mu and st_->mu (acquires them sequentially
    // in separate scopes, matching the global lock order).
    void cleanup_session(bool detach_reactor)
    {
        if (!sess_)
            return;
        std::vector<int64_t> to_abort;
        uint64_t sid = sess_->session_id;
        {
            std::lock_guard slk(sess_->mu);
            if (detach_reactor)
                sess_->reactor = nullptr;
            sess_->closing.store(true, std::memory_order_release);
            sess_->inflight.for_each(
                [&to_abort](uint64_t, std::shared_ptr<InflightRequest>& inf)
                {
                    if (!inf->done.exchange(true, std::memory_order_acq_rel))
                    {
                        to_abort.push_back(inf->engine_id);
                    }
                });
            sess_->inflight.clear();
        }
        {
            std::lock_guard lk(st_->mu);
            st_->sessions.erase(sid);
            if (st_->stats_subscriber_session_id == sid)
            {
                st_->stats_subscriber_session_id = 0;
                uint64_t best_sid = 0;
                std::shared_ptr<SessionCtx> promoted;
                for (auto const& [other_sid, other_sess] : st_->sessions)
                {
                    if (other_sess->requested_iteration_stats && !other_sess->closing.load(std::memory_order_acquire))
                    {
                        if (best_sid == 0 || other_sid < best_sid)
                        {
                            best_sid = other_sid;
                            promoted = other_sess;
                        }
                    }
                }
                if (promoted)
                {
                    st_->stats_subscriber_session_id = best_sid;
                    promoted->want_iteration_stats = true;
                }
            }
            for (int64_t eid : to_abort)
            {
                st_->erase_engine_id_deferred_locked(eid);
            }
        }
        for (int64_t eid : to_abort)
        {
            st_->engine->abort_request(eid);
        }
    }

    void prepare_next_locked(bool* do_write, bool* do_finish, Status* fin_st, bool* tripped_slow_consumer)
    {
        *do_write = false;
        *do_finish = false;
        *tripped_slow_consumer = false;
        if (writing_ || finished_ || done_)
            return;
        if (cancelled_)
        {
            record_pending_finish_locked(Status(StatusCode::CANCELLED, "session cancelled"));
            *do_finish = try_claim_finish_locked(fin_st);
            return;
        }
        if (abort_pending_)
        {
            *do_finish = try_claim_finish_locked(fin_st);
            return;
        }
        if (!sess_)
            return;

        auto const& lim = st_->opts.session_limits;

        // Stage 1: pop units under sess_->mu (fast pointer/vector moves only; no protobuf serialization).
        enum class SendKind
        {
            kNone,
            kStandalone,
            kFrame
        } send_kind
            = SendKind::kNone;

        OutboxUnit standalone_unit;
        std::vector<FrameRow> rows;
        std::vector<pb::SubmitAck> acks;
        std::vector<pb::IterationStats> stats;
        uint64_t iter_first = std::numeric_limits<uint64_t>::max();
        uint64_t iter_last = 0;
        uint64_t fseq = 0;
        uint64_t units_merged = 0;
        size_t reserved_encoding_bytes = 0;

        {
            std::lock_guard slk(sess_->mu);
            uint64_t const now_ns = steady_now_ns();
            if (check_slow_consumer_locked(*sess_, lim, now_ns))
            {
                *tripped_slow_consumer = true;
            }

            if (sess_->outbox.empty())
            {
                if (sess_->abort_with_status)
                {
                    record_pending_finish_locked(sess_->abort_status);
                    *do_finish = try_claim_finish_locked(fin_st);
                }
                return;
            }

            // If front is a barrier SessionNotice, emit standalone (never merged across barrier).
            if (sess_->outbox.front().kind == OutboxUnit::kNotice)
            {
                standalone_unit = std::move(sess_->outbox.front());
                sess_->pop_outbox_front_locked();
                sess_->outbox_bytes = (sess_->outbox_bytes > standalone_unit.approx_bytes)
                    ? (sess_->outbox_bytes - standalone_unit.approx_bytes)
                    : 0;
                send_kind = SendKind::kStandalone;
            }
            else
            {
                // O(1) fast check when front is kRows or no kRows exists in outbox; only scan
                // ahead of a kAck / kIterStats when kRows units are present to check notice barriers.
                bool has_rows_before_barrier = false;
                if (sess_->outbox.front().kind == OutboxUnit::kRows)
                {
                    has_rows_before_barrier = true;
                }
                else if (sess_->outbox_rows_units > 0)
                {
                    for (auto const& unit : sess_->outbox)
                    {
                        if (unit.kind == OutboxUnit::kNotice)
                            break;
                        if (unit.kind == OutboxUnit::kRows)
                        {
                            has_rows_before_barrier = true;
                            break;
                        }
                    }
                }

                if (!has_rows_before_barrier)
                {
                    // Emit standalone submit_ack or iteration_stats without occupying a frame_seq.
                    standalone_unit = std::move(sess_->outbox.front());
                    sess_->pop_outbox_front_locked();
                    sess_->outbox_bytes = (sess_->outbox_bytes > standalone_unit.approx_bytes)
                        ? (sess_->outbox_bytes - standalone_unit.approx_bytes)
                        : 0;
                    send_kind = SendKind::kStandalone;
                }
                else
                {
                    // Pack a columnar Frame (coalescing consecutive non-barrier units under backlog).
                    size_t const max_rows = lim.max_rows_per_frame() > 0 ? lim.max_rows_per_frame() : 0;
                    size_t const max_bytes = lim.max_frame_bytes() > 0 ? lim.max_frame_bytes() : 0;
                    size_t const unconsumed = sess_->outbox_bytes + sess_->unacked_bytes + sess_->encoding_bytes;

                    uint64_t const unconsumed_frames = (sess_->emitted_frame_seq > sess_->consumed_frame_seq)
                        ? (sess_->emitted_frame_seq - sess_->consumed_frame_seq)
                        : 0;
                    bool const backlog_merge
                        = (lim.merge_unconsumed_frames() > 0 && unconsumed_frames >= lim.merge_unconsumed_frames())
                        || (lim.merge_unconsumed_bytes() > 0 && unconsumed >= lim.merge_unconsumed_bytes());

                    FlatIntMap<uint64_t, size_t> row_idx_by_handle;
                    size_t est_bytes = 64;
                    uint64_t row_units_taken = 0;

                    while (!sess_->outbox.empty())
                    {
                        auto& front = sess_->outbox.front();
                        if (front.kind == OutboxUnit::kNotice)
                            break; // Never cross SessionNotice barrier

                        // Never pull a later batch's SubmitAck onto a Frame that already contains rows,
                        // because the frontend applies Frame.acks[] BEFORE Frame rows.
                        if (front.kind == OutboxUnit::kAck && !rows.empty())
                            break;

                        if (front.kind == OutboxUnit::kRows)
                        {
                            if (row_units_taken > 0 && !backlog_merge)
                            {
                                break; // Keep per-step latency tight when not backlogged
                            }

                            // Non-backlog fast path: O(1) move of the whole unit when it fits within limits
                            // and no rows have been taken yet (avoids per-row estimate_row_bytes and hash map).
                            if (!backlog_merge && rows.empty() && !front.rows.empty()
                                && (max_rows == 0 || front.rows.size() <= max_rows)
                                && (max_bytes == 0 || est_bytes + front.approx_bytes <= max_bytes))
                            {
                                rows = std::move(front.rows);
                                if (front.iter_no > 0)
                                {
                                    iter_first = std::min(iter_first, front.iter_no);
                                    iter_last = std::max(iter_last, front.iter_no);
                                }
                                size_t const ub = front.approx_bytes;
                                sess_->pop_outbox_front_locked();
                                sess_->outbox_bytes = (sess_->outbox_bytes > ub) ? (sess_->outbox_bytes - ub) : 0;
                                est_bytes += ub;
                                ++units_merged;
                                ++row_units_taken;
                                continue;
                            }

                            if (backlog_merge && row_idx_by_handle.empty() && !front.rows.empty())
                            {
                                row_idx_by_handle.reserve(front.rows.size());
                            }

                            size_t taken = 0;
                            size_t consumed_row_bytes = 0;
                            for (size_t i = 0; i < front.rows.size(); ++i)
                            {
                                auto& r = front.rows[i];
                                size_t const rb = estimate_row_bytes(r);
                                bool merges_existing = false;
                                size_t merge_idx = 0;
                                if (backlog_merge)
                                {
                                    if (size_t* idx_ptr = row_idx_by_handle.find(r.handle))
                                    {
                                        merges_existing = true;
                                        merge_idx = *idx_ptr;
                                    }
                                }
                                size_t const next_rows = merges_existing ? rows.size() : (rows.size() + 1);
                                if (!rows.empty()
                                    && ((max_rows > 0 && next_rows > max_rows)
                                        || (max_bytes > 0 && est_bytes + rb > max_bytes)))
                                {
                                    break;
                                }
                                if (merges_existing)
                                {
                                    merge_row_into(rows[merge_idx], std::move(r));
                                }
                                else
                                {
                                    if (backlog_merge)
                                        row_idx_by_handle.insert_or_assign(r.handle, rows.size());
                                    rows.push_back(std::move(r));
                                }
                                est_bytes += rb;
                                consumed_row_bytes += rb;
                                ++taken;
                            }

                            if (taken == 0)
                                break;

                            if (front.iter_no > 0)
                            {
                                iter_first = std::min(iter_first, front.iter_no);
                                iter_last = std::max(iter_last, front.iter_no);
                            }
                            ++units_merged;
                            ++row_units_taken;

                            if (taken == front.rows.size())
                            {
                                size_t const ub = front.approx_bytes;
                                sess_->pop_outbox_front_locked();
                                sess_->outbox_bytes = (sess_->outbox_bytes > ub) ? (sess_->outbox_bytes - ub) : 0;
                            }
                            else
                            {
                                // Split oversized kRows unit in place so every Frame stays within SessionLimits.
                                front.rows.erase(
                                    front.rows.begin(), front.rows.begin() + static_cast<std::ptrdiff_t>(taken));
                                size_t const new_approx = (front.approx_bytes > consumed_row_bytes)
                                    ? (front.approx_bytes - consumed_row_bytes)
                                    : 64;
                                size_t const delta
                                    = (front.approx_bytes > new_approx) ? (front.approx_bytes - new_approx) : 0;
                                front.approx_bytes = new_approx;
                                sess_->outbox_bytes = (sess_->outbox_bytes > delta) ? (sess_->outbox_bytes - delta) : 0;
                                break;
                            }
                        }
                        else
                        {
                            // kAck (only when rows.empty()) or kIterStats
                            if (units_merged > 0 && max_bytes > 0 && est_bytes + front.approx_bytes > max_bytes)
                            {
                                break;
                            }
                            OutboxUnit u = std::move(front);
                            sess_->pop_outbox_front_locked();
                            sess_->outbox_bytes
                                = (sess_->outbox_bytes > u.approx_bytes) ? (sess_->outbox_bytes - u.approx_bytes) : 0;
                            est_bytes += u.approx_bytes;
                            ++units_merged;
                            if (u.kind == OutboxUnit::kAck)
                            {
                                acks.push_back(std::move(u.ack));
                            }
                            else if (u.kind == OutboxUnit::kIterStats)
                            {
                                stats.push_back(std::move(u.iter_stats));
                            }
                        }
                    }

                    // Reserve encoding_bytes under sess_->mu so concurrent slow-consumer checks do not see a
                    // transient drop in unconsumed bytes while we encode and serialize outside sess_->mu.
                    // Because write_mu_ serializes all writers for this session, fseq is strictly monotonic.
                    fseq = sess_->emitted_frame_seq + 1;
                    reserved_encoding_bytes = est_bytes;
                    sess_->encoding_bytes += reserved_encoding_bytes;
                    send_kind = SendKind::kFrame;
                }
            }
        }

        if (send_kind == SendKind::kNone)
            return;

        // Stage 2: encode columnar Frame and serialize directly into gRPC ByteBuffer OUTSIDE sess_->mu.
        // Reuse tx_msg_ (guarded by write_mu_) across frames so protobuf keeps column string capacities
        // warm and avoids per-frame heap churn during steady-state decode.
        bool is_dead_notice = false;
        size_t wire_bytes = 0;
        ByteBuffer out_buf;
        if (send_kind == SendKind::kStandalone)
        {
            pb::ServerMessage msg;
            if (standalone_unit.kind == OutboxUnit::kNotice)
            {
                *msg.mutable_notice() = std::move(standalone_unit.notice);
                is_dead_notice = (msg.notice().kind() == pb::SESSION_NOTICE_KIND_ENGINE_DEAD);
            }
            else if (standalone_unit.kind == OutboxUnit::kAck)
            {
                *msg.mutable_submit_ack() = std::move(standalone_unit.ack);
            }
            else if (standalone_unit.kind == OutboxUnit::kIterStats)
            {
                *msg.mutable_iteration_stats() = std::move(standalone_unit.iter_stats);
            }
            out_buf = serialize_to_buffer(msg, &wire_bytes);
        }
        else
        {
            if (units_merged > 1)
            {
                st_->coalesced_frames.fetch_add(units_merged - 1, std::memory_order_relaxed);
            }
            if (iter_first == std::numeric_limits<uint64_t>::max())
                iter_first = iter_last;

            pb::Frame* fr = tx_frame_msg_.mutable_frame();
            fr->Clear();
            encode_frame_into(*fr, fseq, iter_first, iter_last, steady_now_ns(), rows, acks, stats);
            out_buf = serialize_to_buffer(tx_frame_msg_, &wire_bytes);
            if (wire_bytes > 256 * 1024)
            {
                // Release oversized transient column buffers after a burst frame.
                tx_frame_msg_ = pb::ServerMessage{};
            }

            // Clear rows outside sess_->mu, then recycle its capacity back to sess_->recycled_rows.
            rows.clear();
            bool const recycle_rows = (rows.capacity() > 0 && rows.capacity() <= 8192);

            // Stage 3: commit exact wire_bytes and advance emitted_frame_seq under sess_->mu.
            {
                std::lock_guard slk(sess_->mu);
                sess_->encoding_bytes = (sess_->encoding_bytes > reserved_encoding_bytes)
                    ? (sess_->encoding_bytes - reserved_encoding_bytes)
                    : 0;
                if (!sess_->closing.load(std::memory_order_acquire))
                {
                    sess_->emitted_frame_seq = fseq;
                    sess_->unacked_frames.emplace_back(fseq, wire_bytes);
                    sess_->unacked_bytes += wire_bytes;
                    if (recycle_rows && sess_->recycled_rows.capacity() < rows.capacity())
                    {
                        sess_->recycled_rows = std::move(rows);
                    }
                }
            }
        }

        last_was_dead_ = is_dead_notice;
        write_buf_ = std::move(out_buf);
        writing_ = true;
        *do_write = true;
    }

    std::shared_ptr<CoreState> st_;
    grpc::GenericCallbackServerContext* ctx_ = nullptr;
    std::shared_ptr<SessionCtx> sess_;
    bool opened_ = false;
    ByteBuffer read_buf_;
    ByteBuffer write_buf_;
    pb::ServerMessage tx_frame_msg_; // reusable Frame envelope; guarded by write_mu_
    std::mutex write_mu_;
    std::condition_variable ctx_ops_cv_;
    int active_ctx_ops_ = 0;        // concurrent ctx_->TryCancel() calls in flight; guarded by write_mu_
    bool done_ = false;             // set in OnDone() before ctx_ is released; guarded by write_mu_
    std::atomic<int> holds_{1};     // 1 initial hold owned by gRPC until OnDone()
    bool reading_ = true;           // initial StartRead in ctor; guarded by write_mu_
    bool in_read_callback_ = false; // true while OnReadDone is running; guarded by write_mu_
    bool starting_read_ = false;    // true while StartRead() call itself is in flight; guarded by write_mu_
    bool writing_ = false;
    bool finished_ = false;
    bool cancelled_ = false;
    bool abort_pending_ = false;
    bool try_cancelled_ = false;
    Status final_status_ = Status::OK;
    bool last_was_dead_ = false;
};

void CoreState::kick_session(std::shared_ptr<SessionCtx> const& sess)
{
    ReactorHoldGuard<GlmSessionReactor> hold;
    {
        std::lock_guard slk(sess->mu);
        if (sess->reactor != nullptr)
        {
            sess->reactor->AddHold();
            hold = ReactorHoldGuard<GlmSessionReactor>(sess->reactor);
        }
    }
    if (hold)
    {
        hold.get()->kick_write();
    }
}

void CoreState::abort_slow_consumer_session(std::shared_ptr<SessionCtx> const& sess)
{
    ReactorHoldGuard<GlmSessionReactor> hold;
    {
        std::lock_guard slk(sess->mu);
        if (sess->reactor != nullptr)
        {
            sess->reactor->AddHold();
            hold = ReactorHoldGuard<GlmSessionReactor>(sess->reactor);
        }
    }
    if (hold)
    {
        hold.get()->force_abort_slow_consumer();
    }
}

// ---------------------------------------------------------------------------
// Generic Callback Service Dispatcher
// ---------------------------------------------------------------------------

class GlmGenericService final : public grpc::CallbackGenericService
{
public:
    explicit GlmGenericService(std::shared_ptr<CoreState> st)
        : st_(std::move(st))
    {
    }

    grpc::ServerGenericBidiReactor* CreateReactor(grpc::GenericCallbackServerContext* ctx) override
    {
        apply_core_affinity_once(st_->opts.grpc_cores);
        const std::string method = ctx->method();

        if (method == kHealthCheckMethod)
        {
            auto st = st_;
            return new GlmUnaryReactor(
                [st](ByteBuffer const& req_buf, ByteBuffer* resp_buf)
                {
                    hpb::HealthCheckRequest req;
                    if (!parse_from_buffer(req_buf, req))
                    {
                        return Status(StatusCode::INVALID_ARGUMENT, "invalid HealthCheckRequest");
                    }
                    pb::HealthState hs;
                    {
                        std::lock_guard lk(st->mu);
                        hs = st->health;
                    }
                    hpb::HealthCheckResponse::ServingStatus ss = hpb::HealthCheckResponse::UNKNOWN;
                    if (!map_health_status(req.service(), hs, &ss))
                    {
                        return Status(StatusCode::NOT_FOUND, "unknown health service: " + req.service());
                    }
                    hpb::HealthCheckResponse resp;
                    resp.set_status(ss);
                    *resp_buf = serialize_to_buffer(resp);
                    return Status::OK;
                });
        }

        if (method == kHealthWatchMethod)
        {
            return new GlmHealthWatchReactor(st_);
        }

        if (method == kSessionStreamMethod)
        {
            return new GlmSessionReactor(st_, ctx);
        }

        if (method.rfind(kControlPrefix, 0) == 0)
        {
            std::string rpc = method.substr(kControlPrefix.size());
            if (rpc == "Health")
            {
                return new GlmControlHealthReactor(st_);
            }
            auto st = st_;
            return new GlmUnaryReactor([st, rpc = std::move(rpc)](ByteBuffer const& req_buf, ByteBuffer* resp_buf)
                { return handle_control_rpc(*st, rpc, req_buf, resp_buf); });
        }

        if (method.rfind(kBlobPrefix, 0) == 0)
        {
            return new GlmUnaryReactor([](ByteBuffer const&, ByteBuffer*)
                { return Status(StatusCode::UNIMPLEMENTED, "BlobService is not supported by glm-5.3-flash"); });
        }

        return new GlmUnaryReactor([method](ByteBuffer const&, ByteBuffer*)
            { return Status(StatusCode::UNIMPLEMENTED, "unknown method: " + method); });
    }

private:
    static Status handle_control_rpc(
        CoreState& st, std::string const& rpc, ByteBuffer const& req_buf, ByteBuffer* resp_buf)
    {
        if (rpc == "GetInfo")
        {
            pb::GetInfoResponse resp;
            {
                std::lock_guard lk(st.mu);
                *resp.mutable_capabilities() = st.caps;
                auto* srv = resp.mutable_server();
                srv->mutable_version()->set_major(kProtocolMajor);
                srv->mutable_version()->set_minor(kProtocolMinor);
                srv->set_host_build(st.info.host_build.empty() ? "glm5-serve-grpc-cpp" : st.info.host_build);
                srv->set_started_at_unix_ms(st.started_at_unix_ms);
                srv->set_host_clock_ns(steady_now_ns());
                if (st.info.model_load_ms > 0.0)
                {
                    (*srv->mutable_startup_metrics_ms())["model_load_ms"] = st.info.model_load_ms;
                }
            }
            *resp_buf = serialize_to_buffer(resp);
            return Status::OK;
        }

        if (rpc == "GetLoad")
        {
            pb::LoadInfo load;
            uint32_t inflight = 0;
            {
                std::lock_guard lk(st.mu);
                for (auto const& [sid, s] : st.sessions)
                {
                    std::lock_guard slk(s->mu);
                    inflight += static_cast<uint32_t>(s->inflight.size());
                }
                load.set_inflight_handles(inflight);
                load.set_dropped_rows(st.dropped_rows.load(std::memory_order_relaxed));
                load.mutable_disagg()->set_accepted_aggregated(st.accepted_aggregated.load(std::memory_order_relaxed));
                int const dp = std::max(1, st.info.dp_size);
                load.set_kv_blocks_host_total(static_cast<uint32_t>(std::max(0, st.info.host_pages) * dp));
                if (st.has_latest_stats)
                {
                    auto const& s = st.latest_stats;
                    uint32_t tot = static_cast<uint32_t>(std::max(0, s.total_pages));
                    uint32_t fre = static_cast<uint32_t>(std::max(0, s.free_pages));
                    load.set_kv_blocks_total(tot);
                    load.set_kv_blocks_used(tot >= fre ? (tot - fre) : 0);
                    if (inflight == 0)
                    {
                        load.set_running_requests(0);
                        load.set_queued_requests(0);
                        load.set_running_tokens(0);
                        load.set_prefill_batch_size(0);
                        load.set_decode_batch_size(0);
                    }
                    else
                    {
                        load.set_running_requests(static_cast<uint32_t>(std::max(0, s.num_active)));
                        load.set_queued_requests(static_cast<uint32_t>(std::max(0, s.num_waiting)));
                        load.set_running_tokens(
                            static_cast<uint64_t>(std::max(0, s.num_ctx_tokens + s.num_gen_tokens)));
                        load.set_prefill_batch_size(static_cast<uint32_t>(std::max(0, s.num_ctx_requests)));
                        load.set_decode_batch_size(static_cast<uint32_t>(std::max(0, s.num_gen_requests)));
                    }
                    if (!s.dp_ranks.empty())
                    {
                        uint32_t const rank_blocks = static_cast<uint32_t>(std::max(0, st.info.total_pages));
                        for (size_t rk = 0; rk < s.dp_ranks.size(); ++rk)
                        {
                            auto const& dr = s.dp_ranks[rk];
                            auto* out_rk = load.add_per_dp_rank();
                            out_rk->set_dp_rank(static_cast<uint32_t>(rk));
                            out_rk->set_running_requests(inflight == 0
                                    ? 0u
                                    : static_cast<uint32_t>(std::max(0, dr.gen_requests + dr.ctx_requests)));
                            out_rk->set_kv_blocks_total(rank_blocks);
                            out_rk->set_running_tokens(
                                inflight == 0 ? 0ULL : static_cast<uint64_t>(std::max(0, dr.tokens)));
                            out_rk->set_sampled_at_unix_nanos(st.latest_stats_wall_ns);
                        }
                    }
                    load.set_sampled_at_unix_nanos(st.latest_stats_wall_ns);
                }
                else
                {
                    load.set_running_requests(inflight);
                    load.set_kv_blocks_total(static_cast<uint32_t>(st.info.total_pages * dp));
                    load.set_sampled_at_unix_nanos(wall_now_ns());
                }
            }
            *resp_buf = serialize_to_buffer(load);
            return Status::OK;
        }

        if (rpc == "GetKvCapacity")
        {
            pb::KvCapacityResponse resp;
            {
                std::lock_guard lk(st.mu);
                int const dp = std::max(1, st.info.dp_size);
                uint32_t blocks = static_cast<uint32_t>(st.info.total_pages * dp);
                uint32_t tpb = static_cast<uint32_t>(st.info.tokens_per_block);
                resp.set_max_blocks(blocks);
                resp.set_tokens_per_block(tpb);
                resp.set_max_tokens(static_cast<uint64_t>(blocks) * tpb);
                resp.set_host_blocks(static_cast<uint32_t>(std::max(0, st.info.host_pages) * dp));
            }
            *resp_buf = serialize_to_buffer(resp);
            return Status::OK;
        }

        if (rpc == "GetIterationStats")
        {
            pb::GetIterationStatsRequest req;
            if (!parse_from_buffer(req_buf, req))
            {
                return Status(StatusCode::INVALID_ARGUMENT, "invalid GetIterationStatsRequest");
            }
            std::vector<CoreState::StatsRingEntry> snapshot;
            EngineStaticInfo info_copy;
            {
                std::lock_guard lk(st.mu);
                info_copy = st.info;
                uint32_t count = 0;
                for (auto const& item : st.iter_stats_ring)
                {
                    if (req.has_since_iter() && static_cast<uint64_t>(item.stats.iter) <= req.since_iter())
                        continue;
                    snapshot.push_back(item);
                    ++count;
                    if (req.max_count() > 0 && count >= req.max_count())
                        break;
                }
            }
            pb::GetIterationStatsResponse resp;
            for (auto const& item : snapshot)
            {
                *resp.add_stats() = to_iteration_stats_pb(item.stats, info_copy, item.wall_ms);
            }
            *resp_buf = serialize_to_buffer(resp);
            return Status::OK;
        }

        return Status(StatusCode::UNIMPLEMENTED, "ControlService." + rpc + " is not supported by glm-5.3-flash");
    }

    std::shared_ptr<CoreState> st_;
};

} // namespace

// ---------------------------------------------------------------------------
// GlmServeEngineGrpcServer::Impl (response pump + stats pump + gRPC server)
// ---------------------------------------------------------------------------

struct GlmServeEngineGrpcServer::Impl
{
    std::shared_ptr<CoreState> st;
    std::unique_ptr<GlmGenericService> service;
    std::unique_ptr<grpc::Server> server;
    int bound_port = 0;
    std::thread resp_thread;
    std::thread stats_thread;

    void response_pump_loop()
    {
        apply_core_affinity_once(st->opts.grpc_cores);

        struct PumpActiveGuard
        {
            CoreState* s = nullptr;

            explicit PumpActiveGuard(CoreState* st_in)
                : s(st_in)
            {
                std::lock_guard lk(s->mu);
                s->resp_pump_active = true;
            }

            ~PumpActiveGuard()
            {
                std::vector<std::shared_ptr<InflightRequest>> drain;
                {
                    std::lock_guard lk(s->mu);
                    s->resp_pump_active = false;
                    drain.swap(s->retired_inflight);
                }
            }
        } pump_guard(st.get());

        struct SessionBatch
        {
            uint64_t sid = 0;
            std::vector<FrameRow> rows;
            std::vector<std::pair<uint64_t, int64_t>> finished_handles; // (handle, engine_id)
        };

        std::vector<SessionBatch> session_batches;
        size_t active_batches = 0;
        std::vector<InflightRequest*> resolved_infs;
        std::vector<int64_t> extra_aborts;
        std::vector<int64_t> finished_eids;
        std::vector<std::shared_ptr<SessionCtx>> to_kick;
        std::vector<std::shared_ptr<SessionCtx>> to_abort_sc;
        std::vector<std::shared_ptr<InflightRequest>> retired_drain;

        auto find_or_add_batch = [&session_batches, &active_batches](uint64_t sid, size_t reserve_hint) -> SessionBatch&
        {
            for (size_t i = 0; i < active_batches; ++i)
            {
                if (session_batches[i].sid == sid)
                    return session_batches[i];
            }
            if (active_batches < session_batches.size())
            {
                auto& sb = session_batches[active_batches++];
                sb.sid = sid;
                sb.rows.clear();
                sb.finished_handles.clear();
                if (sb.rows.capacity() < reserve_hint)
                    sb.rows.reserve(reserve_hint);
                return sb;
            }
            session_batches.push_back(SessionBatch{sid, {}, {}});
            ++active_batches;
            session_batches.back().rows.reserve(reserve_hint);
            return session_batches.back();
        };

        while (true)
        {
            {
                std::lock_guard lk(st->mu);
                if (!st->retired_inflight.empty())
                {
                    retired_drain.swap(st->retired_inflight);
                }
                if (st->stopping || st->resp_stopping)
                    break;
            }
            retired_drain.clear();

            std::vector<Response> resps = st->engine->get_responses(50);

            // Fast lock-free fatal check every wakeup (1 atomic load on glm::Engine / false on MockG1);
            // only lock and copy fatal_error() string when a fatal condition is actually signaled.
            if (st->engine->has_fatal_error())
            {
                std::string fatal = st->engine->fatal_error();
                if (!fatal.empty())
                {
                    handle_engine_dead(fatal);
                    break;
                }
            }
            if (resps.empty())
                continue;

            uint64_t const iter_no = st->iter_counter.fetch_add(1, std::memory_order_relaxed) + 1;
            uint64_t const now_ns = steady_now_ns();

            active_batches = 0;
            extra_aborts.clear();
            finished_eids.clear();
            resolved_infs.resize(resps.size());

            // Fast-skip probe_mu in the steady-state case where no Health(probe=true) is active.
            bool const have_probes = (st->pending_probe_count.load(std::memory_order_acquire) != 0);
            if (have_probes)
            {
                for (size_t i = 0; i < resps.size(); ++i)
                {
                    auto const& r = resps[i];
                    bool is_probe = false;
                    {
                        std::lock_guard plk(st->probe_mu);
                        is_probe = (st->pending_probes.find(r.request_id) != st->pending_probes.end());
                    }
                    if (is_probe)
                    {
                        if (r.finished)
                        {
                            bool const probe_ok = r.error.empty();
                            st->complete_probe(r.request_id, probe_ok, probe_ok ? "ok" : r.error);
                        }
                        // Mark probe response handled by clearing its request_id sentinel.
                        resps[i].request_id = -1;
                    }
                }
            }

            // Batch lookup in st->by_engine_id under a single st->mu acquisition per engine step.
            // Raw pointers stay valid until the end of this step because non-pump erasures defer
            // shared_ptr destruction onto st->retired_inflight while resp_pump_active is true.
            {
                std::lock_guard lk(st->mu);
                for (size_t i = 0; i < resps.size(); ++i)
                {
                    int64_t const rid = resps[i].request_id;
                    if (rid < 0)
                    {
                        resolved_infs[i] = nullptr;
                        continue;
                    }
                    auto* found = st->by_engine_id.find(rid);
                    resolved_infs[i] = (found != nullptr) ? found->get() : nullptr;
                }
            }

            for (size_t idx = 0; idx < resps.size(); ++idx)
            {
                auto& r = resps[idx];
                InflightRequest* const inf = resolved_infs[idx];
                if (inf == nullptr || inf->done.load(std::memory_order_acquire))
                    continue;

                if (!r.token_ids.empty())
                {
                    if (inf->first_token_ns == 0)
                        inf->first_token_ns = now_ns;
                    inf->last_token_ns = now_ns;
                    ++inf->decoding_iter;
                }
                if (r.num_cached_tokens > 0)
                {
                    inf->cached_tokens = static_cast<uint32_t>(r.num_cached_tokens);
                }

                // Update token counters / rolling stop-sequence tail.
                int32_t matched_stop_idx = kNoStopIndex;
                size_t const tok_n = r.token_ids.size();
                size_t kept_count = tok_n;
                bool const keep_full_history = !inf->req.streaming;
                size_t const max_stop_len = inf->req.max_stop_seq_len;
                bool const has_stops = !inf->req.stop_sequences.empty();

                if (!has_stops)
                {
                    if (tok_n > 0)
                    {
                        inf->num_output_tokens += static_cast<uint32_t>(tok_n);
                        inf->last_token_id = r.token_ids.back();
                        if (keep_full_history)
                        {
                            inf->output_tokens.insert(inf->output_tokens.end(), r.token_ids.begin(), r.token_ids.end());
                        }
                    }
                }
                else
                {
                    for (size_t i = 0; i < tok_n; ++i)
                    {
                        int const tid = r.token_ids[i];
                        ++inf->num_output_tokens;
                        inf->last_token_id = tid;
                        if (keep_full_history)
                        {
                            inf->output_tokens.push_back(tid);
                        }
                        else if (max_stop_len > 0)
                        {
                            if (inf->output_tokens.size() == max_stop_len)
                            {
                                if (max_stop_len > 1)
                                {
                                    std::memmove(inf->output_tokens.data(), inf->output_tokens.data() + 1,
                                        (max_stop_len - 1) * sizeof(int));
                                }
                                inf->output_tokens.back() = tid;
                            }
                            else
                            {
                                inf->output_tokens.push_back(tid);
                            }
                        }
                        int32_t const sidx = match_stop_sequence(
                            inf->output_tokens, inf->num_output_tokens, inf->req.stop_sequences, inf->req.min_tokens);
                        if (sidx != kNoStopIndex)
                        {
                            matched_stop_idx = sidx;
                            kept_count = i + 1;
                            if (!r.finished)
                            {
                                extra_aborts.push_back(inf->engine_id);
                            }
                            break;
                        }
                    }
                }

                bool const is_final = r.finished || (matched_stop_idx != kNoStopIndex);
                pb::FinishReason finish_reason = pb::FINISH_REASON_NOT_FINISHED;
                if (is_final)
                {
                    if (matched_stop_idx != kNoStopIndex)
                    {
                        finish_reason = pb::FINISH_REASON_STOP_SEQUENCE;
                    }
                    else if (r.finish_reason == "stop")
                    {
                        if (!inf->req.ignore_eos && inf->num_output_tokens > 0 && inf->last_token_id == inf->req.end_id)
                        {
                            finish_reason = pb::FINISH_REASON_END_ID;
                        }
                        else
                        {
                            // Single-token stop_sequence matched by engine
                            int32_t const sidx = match_stop_sequence(
                                inf->output_tokens, inf->num_output_tokens, inf->req.stop_sequences, 0);
                            if (sidx != kNoStopIndex)
                            {
                                matched_stop_idx = sidx;
                                finish_reason = pb::FINISH_REASON_STOP_SEQUENCE;
                            }
                            else
                            {
                                finish_reason = pb::FINISH_REASON_END_ID;
                            }
                        }
                    }
                    else if (r.finish_reason == "length")
                    {
                        finish_reason = pb::FINISH_REASON_LENGTH;
                    }
                    else if (r.finish_reason == "abort")
                    {
                        finish_reason = pb::FINISH_REASON_CANCELLED;
                    }
                    else if (r.finish_reason == "error" || !r.error.empty())
                    {
                        finish_reason = pb::FINISH_REASON_ERROR;
                    }
                    else
                    {
                        finish_reason = pb::FINISH_REASON_LENGTH;
                    }
                }

                // Parse per-token logprobs (sampled + up to top_k candidates)
                std::vector<float> step_lp_sampled;
                std::vector<std::vector<std::pair<int32_t, float>>> step_lp_topk;
                if (inf->req.want_logprobs && kept_count > 0)
                {
                    step_lp_sampled.reserve(kept_count);
                    step_lp_topk.reserve(kept_count);
                    float const nan_f = std::numeric_limits<float>::quiet_NaN();
                    for (size_t i = 0; i < kept_count; ++i)
                    {
                        if (i < r.logprobs.size() && !r.logprobs[i].empty())
                        {
                            float sv = r.logprobs[i][0].second;
                            step_lp_sampled.push_back(sv);
                            if (!inf->cum_logprob.has_value())
                                inf->cum_logprob = 0.0;
                            *inf->cum_logprob += static_cast<double>(sv);
                            std::vector<std::pair<int32_t, float>> cands;
                            size_t lim_k = std::min<size_t>(r.logprobs[i].size() > 1 ? (r.logprobs[i].size() - 1) : 0,
                                static_cast<size_t>(std::max(0, inf->req.logprobs_top_k)));
                            cands.reserve(lim_k);
                            for (size_t c = 0; c < lim_k; ++c)
                            {
                                cands.emplace_back(
                                    static_cast<int32_t>(r.logprobs[i][1 + c].first), r.logprobs[i][1 + c].second);
                            }
                            step_lp_topk.push_back(std::move(cands));
                        }
                        else
                        {
                            step_lp_sampled.push_back(nan_f);
                            step_lp_topk.emplace_back();
                        }
                    }
                }

                // Non-streaming requests buffer until terminal step.
                if (!inf->req.streaming && !is_final)
                {
                    if (inf->req.want_logprobs && kept_count > 0)
                    {
                        inf->buf_lp_sampled.insert(
                            inf->buf_lp_sampled.end(), step_lp_sampled.begin(), step_lp_sampled.end());
                        for (auto& v : step_lp_topk)
                            inf->buf_lp_topk.push_back(std::move(v));
                    }
                    continue;
                }

                if (is_final)
                {
                    // Atomically claim terminal emission so only one producer (response_pump_loop,
                    // handle_engine_dead, stop, or cleanup_session) can emit the final row.
                    if (inf->done.exchange(true, std::memory_order_acq_rel))
                    {
                        continue;
                    }
                    finished_eids.push_back(inf->engine_id);
                }
                else if (inf->done.load(std::memory_order_acquire))
                {
                    continue;
                }

                auto& sb = find_or_add_batch(inf->session_id, resps.size());
                FrameRow& row = sb.rows.emplace_back();
                row.handle = inf->handle;
                row.seq = 0;
                row.finish = static_cast<uint8_t>(finish_reason);
                row.stop_index = matched_stop_idx;
                row.decoding_iter = inf->req.want_decoding_stats ? inf->decoding_iter : 0;
                row.cached_tokens = inf->cached_tokens;

                if (!inf->req.streaming)
                {
                    if constexpr (std::is_same_v<int, int32_t>)
                    {
                        row.set_tokens_vec(std::move(inf->output_tokens));
                    }
                    else
                    {
                        row.set_tokens_from_ints(inf->output_tokens.data(), inf->output_tokens.size());
                        inf->output_tokens.clear();
                    }
                    if (inf->cum_logprob.has_value())
                    {
                        row.mutable_logprobs().cum_logprob = inf->cum_logprob;
                    }
                    if (inf->req.want_logprobs && row.token_count() > 0)
                    {
                        RowLogprobs& lp = row.mutable_logprobs();
                        lp.has_token_logprobs = true;
                        lp.sampled = std::move(inf->buf_lp_sampled);
                        lp.sampled.insert(lp.sampled.end(), step_lp_sampled.begin(), step_lp_sampled.end());
                        lp.topk = std::move(inf->buf_lp_topk);
                        for (auto& v : step_lp_topk)
                            lp.topk.push_back(std::move(v));
                    }
                }
                else
                {
                    if (kept_count > 0)
                    {
                        if (kept_count <= FrameRow::kInlineTokens)
                        {
                            row.set_tokens_from_ints(r.token_ids.data(), kept_count);
                        }
                        else if constexpr (std::is_same_v<int, int32_t>)
                        {
                            if (kept_count < r.token_ids.size())
                                r.token_ids.resize(kept_count);
                            row.set_tokens_vec(std::move(r.token_ids));
                        }
                        else
                        {
                            row.set_tokens_from_ints(r.token_ids.data(), kept_count);
                        }
                    }
                    if (inf->cum_logprob.has_value())
                    {
                        row.mutable_logprobs().cum_logprob = inf->cum_logprob;
                    }
                    if (inf->req.want_logprobs && row.token_count() > 0)
                    {
                        RowLogprobs& lp = row.mutable_logprobs();
                        lp.has_token_logprobs = true;
                        lp.sampled = std::move(step_lp_sampled);
                        lp.topk = std::move(step_lp_topk);
                    }
                }

                // Read-first check avoids an atomic RMW (exchange) on every steady-state decode row.
                bool const emit_first = !inf->first_row_emitted.load(std::memory_order_acquire)
                    && !inf->first_row_emitted.exchange(true, std::memory_order_acq_rel);
                if (emit_first || is_final)
                {
                    pb::RowExtra& extra = row.mutable_extra();
                    if (emit_first)
                    {
                        row.row_flags |= kRowFlagFirstRow;
                        populate_prompt_info(extra, *inf);
                    }
                    if (is_final)
                    {
                        row.row_flags |= (kRowFlagSeqFinal | kRowFlagRequestDone);
                        auto* fi = extra.mutable_final_info();
                        populate_final_usage_and_decoding(fi, *inf);
                        if (inf->req.want_perf)
                        {
                            auto* tm = fi->mutable_timing();
                            tm->set_host_accept_ns(inf->accept_ns);
                            if (inf->first_token_ns >= inf->accept_ns && inf->first_token_ns > 0)
                            {
                                tm->set_first_token_us((inf->first_token_ns - inf->accept_ns) / 1000ULL);
                            }
                            if (inf->last_token_ns >= inf->accept_ns && inf->last_token_ns > 0)
                            {
                                tm->set_last_token_us((inf->last_token_ns - inf->accept_ns) / 1000ULL);
                            }
                            tm->set_last_iter(iter_no);
                        }
                        if (finish_reason == pb::FINISH_REASON_CANCELLED)
                        {
                            pb::CancelReason const cr = inf->cancel_reason.load(std::memory_order_acquire);
                            fi->set_cancel_reason(
                                cr != pb::CANCEL_REASON_UNSPECIFIED ? cr : pb::CANCEL_REASON_CLIENT_DISCONNECTED);
                        }
                        if (finish_reason == pb::FINISH_REASON_ERROR)
                        {
                            auto* er = extra.mutable_error();
                            er->set_code(pb::ERROR_CODE_INTERNAL);
                            er->set_message(r.error.empty() ? "engine error" : r.error);
                        }
                    }
                    row.row_flags |= kRowFlagHasExtra;
                }

                if (is_final)
                {
                    sb.finished_handles.emplace_back(inf->handle, inf->engine_id);
                }
            }

            // Raw pointers in resolved_infs are no longer dereferenced past this point.
            for (int64_t eid : extra_aborts)
            {
                st->engine->abort_request(eid);
            }

            // Remove completed requests, swap out deferred retired_inflight, and enqueue per-session
            // Frames (single st->mu + single sess->mu lock per session).
            to_kick.clear();
            to_abort_sc.clear();
            retired_drain.clear();
            {
                std::lock_guard lk(st->mu);
                if (!st->retired_inflight.empty())
                {
                    retired_drain.swap(st->retired_inflight);
                }
                for (int64_t eid : finished_eids)
                {
                    std::shared_ptr<InflightRequest> removed;
                    if (st->by_engine_id.erase(eid, &removed) && removed)
                    {
                        retired_drain.push_back(std::move(removed));
                    }
                }
                for (size_t bi = 0; bi < active_batches; ++bi)
                {
                    auto& sb = session_batches[bi];
                    auto sit = st->sessions.find(sb.sid);
                    if (sit == st->sessions.end())
                        continue;
                    auto sess = sit->second;
                    size_t approx = 64;
                    for (auto const& row : sb.rows)
                        approx += estimate_row_bytes(row);
                    bool tripped = false;
                    bool should_kick = false;
                    {
                        std::lock_guard slk(sess->mu);
                        for (auto const& [h, eid] : sb.finished_handles)
                        {
                            auto* inf_ptr = sess->inflight.find(h);
                            if (inf_ptr != nullptr && (*inf_ptr)->engine_id == eid)
                            {
                                sess->inflight.erase(h);
                            }
                        }
                        if (sess->closing.load(std::memory_order_acquire))
                            continue;
                        OutboxUnit u;
                        u.kind = OutboxUnit::kRows;
                        u.rows = std::move(sb.rows);
                        u.iter_no = iter_no;
                        u.approx_bytes = approx;
                        should_kick = sess->enqueue_unit_locked(std::move(u));
                        tripped = check_slow_consumer_locked(*sess, st->opts.session_limits, now_ns);
                    }
                    if (tripped)
                        to_abort_sc.push_back(std::move(sess));
                    else if (should_kick)
                        to_kick.push_back(std::move(sess));
                }
            }
            // Destroy retired InflightRequests outside all mutexes.
            retired_drain.clear();

            for (auto const& sess : to_abort_sc)
            {
                st->abort_slow_consumer_session(sess);
            }
            for (auto const& sess : to_kick)
            {
                st->kick_session(sess);
            }
            // Reclaim recycled row-buffer capacity AFTER kick_session so the vector returned by
            // prepare_next_locked (during the synchronous kick above) is ready for the next step
            // without an extra st->mu lookup (reuse the already-resolved SessionCtx pointers).
            for (auto const& sess : to_kick)
            {
                for (size_t bi = 0; bi < active_batches; ++bi)
                {
                    if (session_batches[bi].sid == sess->session_id && session_batches[bi].rows.capacity() == 0)
                    {
                        std::lock_guard slk(sess->mu);
                        if (sess->recycled_rows.capacity() > 0)
                        {
                            session_batches[bi].rows = std::move(sess->recycled_rows);
                            session_batches[bi].rows.clear();
                        }
                        break;
                    }
                }
            }
        }
    }

    void stats_pump_loop()
    {
        apply_core_affinity_once(st->opts.grpc_cores);
        while (true)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            {
                std::lock_guard lk(st->mu);
                if (st->stopping)
                    break;
            }

            // Periodic slow-consumer sweep (FC-22 / FC-23) covers idle / write-blocked sessions.
            uint64_t const sweep_now_ns = steady_now_ns();
            std::vector<std::shared_ptr<SessionCtx>> stalled_sessions;
            {
                std::lock_guard lk(st->mu);
                for (auto& [sid, sess] : st->sessions)
                {
                    std::lock_guard slk(sess->mu);
                    if (check_slow_consumer_locked(*sess, st->opts.session_limits, sweep_now_ns))
                    {
                        stalled_sessions.push_back(sess);
                    }
                }
            }
            for (auto const& sess : stalled_sessions)
            {
                st->abort_slow_consumer_session(sess);
            }

            // Sweep timed-out async ControlService.Health(probe=true) requests off callback threads.
            st->sweep_expired_probes();

            auto drained = st->engine->drain_stats();
            if (drained.empty())
                continue;

            uint64_t const now_wall_ns = wall_now_ns();
            uint64_t const now_wall_ms = now_wall_ns / 1000000ULL;

            // Store raw EngineStats in iter_stats_ring and only build pb::IterationStats when a
            // session has subscribed to live iteration stats (GetIterationStats converts on demand).
            std::shared_ptr<SessionCtx> subscriber;
            EngineStaticInfo info_copy;
            {
                std::lock_guard lk(st->mu);
                st->latest_stats = drained.back();
                st->has_latest_stats = true;
                st->latest_stats_wall_ns = now_wall_ns;
                for (auto const& s : drained)
                {
                    if (st->iter_stats_ring.size() >= kIterationStatsMax)
                    {
                        st->iter_stats_ring.pop_front();
                    }
                    st->iter_stats_ring.push_back(CoreState::StatsRingEntry{s, now_wall_ms});
                }
                if (st->stats_subscriber_session_id != 0)
                {
                    auto it = st->sessions.find(st->stats_subscriber_session_id);
                    if (it != st->sessions.end())
                    {
                        subscriber = it->second;
                        info_copy = st->info;
                    }
                }
            }

            if (subscriber)
            {
                std::vector<pb::IterationStats> pb_items;
                pb_items.reserve(drained.size());
                for (auto const& s : drained)
                {
                    pb_items.push_back(to_iteration_stats_pb(s, info_copy, now_wall_ms));
                }

                bool tripped = false;
                bool enqueued = false;
                {
                    std::lock_guard slk(subscriber->mu);
                    if (!subscriber->closing.load(std::memory_order_acquire))
                    {
                        for (auto& item : pb_items)
                        {
                            OutboxUnit u;
                            u.kind = OutboxUnit::kIterStats;
                            u.approx_bytes = item.ByteSizeLong() + 16;
                            u.iter_stats = std::move(item);
                            if (subscriber->enqueue_unit_locked(std::move(u)))
                                enqueued = true;
                        }
                        tripped = check_slow_consumer_locked(*subscriber, st->opts.session_limits, steady_now_ns());
                    }
                }
                if (tripped)
                    st->abort_slow_consumer_session(subscriber);
                else if (enqueued)
                    st->kick_session(subscriber);
            }
        }
    }

    void handle_engine_dead(std::string const& reason)
    {
        st->fail_all_probes(reason.empty() ? "engine dead" : reason);

        std::vector<ReactorHoldGuard<GlmHealthWatchReactor>> watchers;
        std::vector<std::shared_ptr<SessionCtx>> sessions;
        {
            std::lock_guard lk(st->mu);
            if (st->health == pb::HEALTH_STATE_DEAD)
                return;
            st->fatal_reason = reason;
            st->set_health_locked(pb::HEALTH_STATE_DEAD, watchers);
            for (auto& [sid, sess] : st->sessions)
            {
                sessions.push_back(sess);
            }
        }
        for (auto& w : watchers)
            w.get()->fire_write();
        watchers.clear();

        uint64_t const iter_no = st->iter_counter.fetch_add(1, std::memory_order_relaxed) + 1;
        pb::ErrorInfo dead_err;
        dead_err.set_code(pb::ERROR_CODE_ENGINE_DEAD);
        dead_err.set_retry_scope(pb::RETRY_SCOPE_SAME_REQUEST);
        dead_err.set_message(reason);
        dead_err.set_engine_fatal(true);

        std::vector<int64_t> terminated_eids;
        for (auto& sess : sessions)
        {
            std::vector<FrameRow> err_rows;
            bool should_kick = false;
            {
                std::lock_guard slk(sess->mu);
                sess->inflight.for_each(
                    [&](uint64_t, std::shared_ptr<InflightRequest>& inf)
                    {
                        if (inf->done.exchange(true, std::memory_order_acq_rel))
                            return;
                        terminated_eids.push_back(inf->engine_id);
                        err_rows.push_back(build_synthetic_terminal_row(
                            *inf, pb::FINISH_REASON_ERROR, pb::CANCEL_REASON_UNSPECIFIED, &dead_err));
                    });
                sess->inflight.clear();
                sess->dead_notice_emitted = true;
                sess->dead_notice_reason = reason;
                if (!sess->closing.load(std::memory_order_acquire))
                {
                    if (!err_rows.empty())
                    {
                        OutboxUnit u;
                        u.kind = OutboxUnit::kRows;
                        u.iter_no = iter_no;
                        size_t approx = 64;
                        for (auto const& row : err_rows)
                            approx += estimate_row_bytes(row);
                        u.approx_bytes = approx;
                        u.rows = std::move(err_rows);
                        if (sess->enqueue_unit_locked(std::move(u)))
                            should_kick = true;
                    }
                    OutboxUnit nu;
                    nu.kind = OutboxUnit::kNotice;
                    nu.notice.set_kind(pb::SESSION_NOTICE_KIND_ENGINE_DEAD);
                    nu.notice.set_message(reason);
                    nu.approx_bytes = 64 + reason.size();
                    if (sess->enqueue_unit_locked(std::move(nu)))
                        should_kick = true;
                }
            }
            if (should_kick)
                st->kick_session(sess);
        }

        if (!terminated_eids.empty())
        {
            std::lock_guard lk(st->mu);
            for (int64_t eid : terminated_eids)
            {
                st->by_engine_id.erase(eid);
            }
        }
    }
};

GlmServeEngineGrpcServer::GlmServeEngineGrpcServer(std::shared_ptr<EnginePort> engine, GrpcServerOptions opts)
    : impl_(std::make_unique<Impl>())
{
    impl_->st = std::make_shared<CoreState>();
    impl_->st->engine = std::move(engine);
    impl_->st->opts = std::move(opts);
    impl_->st->info = impl_->st->engine->static_info();
    impl_->st->caps = build_capabilities(impl_->st->info);
    impl_->service = std::make_unique<GlmGenericService>(impl_->st);
}

GlmServeEngineGrpcServer::~GlmServeEngineGrpcServer()
{
    stop(1.0);
}

int GlmServeEngineGrpcServer::start()
{
    auto const t0 = std::chrono::steady_clock::now();
    impl_->st->engine->start();
    auto const t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    {
        std::lock_guard lk(impl_->st->mu);
        impl_->st->info = impl_->st->engine->static_info();
        impl_->st->info.model_load_ms = load_ms;
        populate_disk_metadata(impl_->st->info);
        impl_->st->caps = build_capabilities(impl_->st->info);
    }

    grpc::ServerBuilder builder;
    builder.AddListeningPort(impl_->st->opts.bind_address, grpc::InsecureServerCredentials(), &impl_->bound_port);
    builder.RegisterCallbackGenericService(impl_->service.get());
    builder.SetMaxReceiveMessageSize(impl_->st->opts.max_message_bytes);
    builder.SetMaxSendMessageSize(impl_->st->opts.max_message_bytes);
    builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIME_MS, 30000);
    builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, 10000);
    builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
    builder.AddChannelArgument(GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA, 0);
    builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS, 10000);
    builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);

    impl_->server = builder.BuildAndStart();
    if (!impl_->server || impl_->bound_port <= 0)
    {
        impl_->st->engine->shutdown();
        throw std::runtime_error("Failed to bind GlmServeEngineGrpcServer on " + impl_->st->opts.bind_address);
    }

    std::vector<ReactorHoldGuard<GlmHealthWatchReactor>> watchers;
    {
        std::lock_guard lk(impl_->st->mu);
        impl_->st->set_health_locked(pb::HEALTH_STATE_SERVING, watchers);
    }
    for (auto& w : watchers)
        w.get()->fire_write();
    watchers.clear();

    impl_->resp_thread = std::thread([this] { impl_->response_pump_loop(); });
    impl_->stats_thread = std::thread([this] { impl_->stats_pump_loop(); });
    return impl_->bound_port;
}

void GlmServeEngineGrpcServer::stop(double grace_seconds)
{
    if (!impl_)
        return;

    // Phase 1: enter DRAINING, flip health to NOT_SERVING, notify health watchers and
    // send SESSION_NOTICE_KIND_DRAINING to active sessions while keeping resp_thread running
    // so in-flight requests can finish within the drain window.
    std::vector<ReactorHoldGuard<GlmHealthWatchReactor>> drain_notify;
    std::vector<std::shared_ptr<SessionCtx>> drain_sessions;
    {
        std::lock_guard lk(impl_->st->mu);
        if (impl_->st->stop_started || impl_->st->stopping)
            return;
        if (!impl_->server && !impl_->resp_thread.joinable() && !impl_->stats_thread.joinable())
            return;
        impl_->st->stop_started = true;
        impl_->st->draining = true;
        impl_->st->set_health_locked(pb::HEALTH_STATE_NOT_SERVING, drain_notify);
        for (auto& [sid, sess] : impl_->st->sessions)
        {
            drain_sessions.push_back(sess);
        }
    }
    for (auto& w : drain_notify)
        w.get()->fire_write();
    drain_notify.clear();

    for (auto& sess : drain_sessions)
    {
        bool should_kick = false;
        {
            std::lock_guard slk(sess->mu);
            if (!sess->closing.load(std::memory_order_acquire))
            {
                OutboxUnit nu;
                nu.kind = OutboxUnit::kNotice;
                nu.notice.set_kind(pb::SESSION_NOTICE_KIND_DRAINING);
                nu.notice.set_message("server shutting down");
                nu.approx_bytes = 64;
                should_kick = sess->enqueue_unit_locked(std::move(nu));
            }
        }
        if (should_kick)
            impl_->st->kick_session(sess);
    }

    // Wait up to max(0, grace_seconds - 0.3) in 20ms steps for in-flight requests to drain.
    double const drain_wait_s = std::max(0.0, grace_seconds - 0.3);
    auto const drain_deadline = std::chrono::steady_clock::now()
        + std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(drain_wait_s));
    while (std::chrono::steady_clock::now() < drain_deadline)
    {
        bool empty = false;
        {
            std::lock_guard lk(impl_->st->mu);
            empty = impl_->st->by_engine_id.empty() || impl_->st->health == pb::HEALTH_STATE_DEAD;
        }
        if (empty)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    // Stop and join response_pump_loop BEFORE scanning sess->inflight in Phase 2 so no
    // concurrent pump iteration can mutate InflightRequest::output_tokens / decoding_iter /
    // cached_tokens or enqueue a non-final row after Phase 2's CANCEL_REASON_SHUTDOWN row.
    {
        std::lock_guard lk(impl_->st->mu);
        impl_->st->resp_stopping = true;
    }
    if (impl_->resp_thread.joinable())
    {
        impl_->resp_thread.join();
    }

    // Phase 2: cancel any remaining in-flight requests with CANCEL_REASON_SHUTDOWN terminal rows.
    std::vector<std::shared_ptr<SessionCtx>> active_sessions;
    {
        std::lock_guard lk(impl_->st->mu);
        for (auto& [sid, sess] : impl_->st->sessions)
        {
            active_sessions.push_back(sess);
        }
    }

    uint64_t const cancel_iter_no = impl_->st->iter_counter.fetch_add(1, std::memory_order_relaxed) + 1;
    std::vector<int64_t> aborted_eids;
    bool queued_shutdown_rows = false;
    for (auto& sess : active_sessions)
    {
        std::vector<FrameRow> cancel_rows;
        bool sess_queued_rows = false;
        {
            std::lock_guard slk(sess->mu);
            sess->inflight.for_each(
                [&](uint64_t, std::shared_ptr<InflightRequest>& inf)
                {
                    if (inf->done.exchange(true, std::memory_order_acq_rel))
                        return;
                    inf->cancel_reason.store(pb::CANCEL_REASON_SHUTDOWN, std::memory_order_release);
                    aborted_eids.push_back(inf->engine_id);
                    cancel_rows.push_back(build_synthetic_terminal_row(
                        *inf, pb::FINISH_REASON_CANCELLED, pb::CANCEL_REASON_SHUTDOWN, nullptr));
                });
            sess->inflight.clear();
            if (!cancel_rows.empty() && !sess->closing.load(std::memory_order_acquire))
            {
                OutboxUnit u;
                u.kind = OutboxUnit::kRows;
                u.iter_no = cancel_iter_no;
                size_t approx = 64;
                for (auto const& row : cancel_rows)
                    approx += estimate_row_bytes(row);
                u.approx_bytes = approx;
                u.rows = std::move(cancel_rows);
                sess_queued_rows = sess->enqueue_unit_locked(std::move(u));
                queued_shutdown_rows = true;
            }
        }
        if (sess_queued_rows)
            impl_->st->kick_session(sess);
    }

    if (!aborted_eids.empty())
    {
        {
            std::lock_guard lk(impl_->st->mu);
            for (int64_t eid : aborted_eids)
            {
                impl_->st->by_engine_id.erase(eid);
            }
        }
        for (int64_t eid : aborted_eids)
        {
            impl_->st->engine->abort_request(eid);
        }
    }

    if (queued_shutdown_rows)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    // Phase 3: stop health watchers, wake any in-flight Health(probe=true), mark sessions closing,
    // shut down gRPC server, join pump threads, and finally shut down the engine.
    std::vector<ReactorHoldGuard<GlmHealthWatchReactor>> to_finish;
    std::vector<std::shared_ptr<SessionCtx>> final_sessions;
    {
        std::lock_guard lk(impl_->st->mu);
        impl_->st->stopping = true;
        // Iterate over a copy since stop_locked() erases finished watchers from health_watchers.
        auto watchers_copy = impl_->st->health_watchers;
        for (auto* w : watchers_copy)
        {
            w->stop_locked(to_finish);
        }
        for (auto& [sid, sess] : impl_->st->sessions)
        {
            final_sessions.push_back(sess);
        }
    }
    impl_->st->fail_all_probes("server shutting down");

    for (auto& w : to_finish)
        w.get()->fire_finish();
    to_finish.clear();

    for (auto& sess : final_sessions)
    {
        {
            std::lock_guard slk(sess->mu);
            sess->closing.store(true, std::memory_order_release);
            if (!sess->abort_with_status)
            {
                sess->abort_with_status = true;
                sess->abort_status = Status::OK;
            }
        }
        impl_->st->kick_session(sess);
    }

    if (impl_->server)
    {
        double const rpc_grace_s = std::clamp(grace_seconds, 0.1, 0.5);
        auto deadline = std::chrono::system_clock::now()
            + std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(rpc_grace_s));
        impl_->server->Shutdown(deadline);
        impl_->server->Wait();
        impl_->server.reset();
    }

    if (impl_->resp_thread.joinable())
        impl_->resp_thread.join();
    if (impl_->stats_thread.joinable())
        impl_->stats_thread.join();

    impl_->st->engine->shutdown();
}

void GlmServeEngineGrpcServer::wait()
{
    if (impl_ && impl_->server)
        impl_->server->Wait();
}

int GlmServeEngineGrpcServer::port() const
{
    return impl_ ? impl_->bound_port : 0;
}

uint64_t GlmServeEngineGrpcServer::coalesced_frames() const
{
    return impl_ ? impl_->st->coalesced_frames.load(std::memory_order_relaxed) : 0;
}

pb::Capabilities GlmServeEngineGrpcServer::capabilities() const
{
    if (!impl_)
        return {};
    std::lock_guard lk(impl_->st->mu);
    return impl_->st->caps;
}

} // namespace glm::serve_engine
