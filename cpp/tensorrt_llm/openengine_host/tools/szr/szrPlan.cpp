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

#include "szrPlan.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace tensorrt_llm::oehost::szr
{

namespace
{

//! Python's -(-a // b) for b > 0: ceil(a / b), also for negative a.
std::int64_t ceilDiv(std::int64_t a, std::int64_t b)
{
    std::int64_t q = a / b;
    if (a % b != 0 && a > 0)
    {
        ++q;
    }
    return q;
}

//! Python's a // b for b > 0.
std::int64_t floorDiv(std::int64_t a, std::int64_t b)
{
    std::int64_t q = a / b;
    if (a % b != 0 && a < 0)
    {
        --q;
    }
    return q;
}

} // namespace

StepClock::StepClock(std::int64_t beatNs, std::int64_t anchorNs)
    : mBeatNs(beatNs)
    , mAnchorNs(anchorNs)
{
    if (beatNs <= 0)
    {
        throw std::invalid_argument("szr: beat_ns must be > 0");
    }
}

StepClock StepClock::fromTimetableJson(std::string_view text)
{
    StepClock c;
    try
    {
        auto const j = nlohmann::json::parse(text);
        if (j.value("schema", "") != "capkit.szr_timetable/1")
        {
            throw std::runtime_error("szr timetable: schema must be capkit.szr_timetable/1");
        }
        c.mHasTable = true;
        c.mOriginNs = j.at("origin_ns").get<std::int64_t>();
        c.mEndRelNs = j.at("end_rel_ns").get<std::int64_t>();
        c.mPreBeatNs = j.at("pre_beat_ns").get<std::int64_t>();
        c.mPostBeatNs = j.at("post_beat_ns").get<std::int64_t>();
        c.mStreamInterval = j.at("stream_interval").get<int>();
        for (auto const& s : j.at("segments"))
        {
            Segment seg{s.at(0).get<std::int64_t>(), s.at(1).get<std::int64_t>(), s.at(2).get<std::int64_t>(),
                s.at(3).get<std::int64_t>(), s.at(4).get<int>()};
            if (seg.beatNs <= 0 || seg.nSteps < 0 || seg.firstStep != c.mNSteps)
            {
                throw std::runtime_error("szr timetable: segments must be contiguous with beat_ns > 0");
            }
            c.mNSteps += seg.nSteps;
            c.mSegments.push_back(seg);
        }
        for (auto const& [k, v] : j.at("beat_of_tier").items())
        {
            c.mBeatOf[std::stoi(k)] = v.get<std::int64_t>();
        }
        for (auto const& [k, v] : j.at("k_of_tier").items())
        {
            c.mKOf[std::stoi(k)] = v.get<int>();
        }
    }
    catch (nlohmann::json::exception const& e)
    {
        throw std::runtime_error(std::string("szr timetable: ") + e.what());
    }
    if (c.mPreBeatNs <= 0 || c.mPostBeatNs <= 0 || c.mStreamInterval < 1 || c.mSegments.empty())
    {
        throw std::runtime_error("szr timetable: needs pre/post beats > 0, stream_interval >= 1 and segments");
    }
    return c;
}

std::int64_t StepClock::plannedRelNs(std::int64_t step, int* seq) const
{
    // bisect_right(firsts, step) - 1
    auto it = std::upper_bound(
        mSegments.begin(), mSegments.end(), step, [](std::int64_t s, Segment const& seg) { return s < seg.firstStep; });
    Segment const& seg = *(it - 1);
    *seq = seg.seq;
    return seg.startNs + (step - seg.firstStep) * seg.beatNs;
}

bool StepClock::stepAtOrAfter(std::int64_t relNs, std::int64_t* step) const
{
    // k = max(0, bisect_right(starts, rel) - 1)
    auto it = std::upper_bound(
        mSegments.begin(), mSegments.end(), relNs, [](std::int64_t r, Segment const& seg) { return r < seg.startNs; });
    std::size_t k = it == mSegments.begin() ? 0 : static_cast<std::size_t>(it - mSegments.begin()) - 1;
    for (; k < mSegments.size(); ++k)
    {
        Segment const& seg = mSegments[k];
        if (relNs <= seg.startNs)
        {
            *step = seg.firstStep;
            return true;
        }
        std::int64_t const j = ceilDiv(relNs - seg.startNs, seg.beatNs);
        if (j < seg.nSteps)
        {
            *step = seg.firstStep + j;
            return true;
        }
    }
    return false;
}

GridPoint StepClock::atOrAfter(std::int64_t tNs) const
{
    if (!mHasTable)
    {
        std::int64_t const n = ceilDiv(tNs - mAnchorNs, mBeatNs);
        return {mAnchorNs + n * mBeatNs, kPreSeq, mBeatNs};
    }
    std::int64_t rel = tNs - mOriginNs;
    if (rel < 0)
    {
        std::int64_t const cand = -floorDiv(-rel, mPreBeatNs) * mPreBeatNs;
        if (cand < 0)
        {
            return {mOriginNs + cand, kPreSeq, mPreBeatNs};
        }
        rel = 0;
    }
    if (rel < mEndRelNs)
    {
        std::int64_t step = 0;
        if (stepAtOrAfter(rel, &step) && step < mNSteps)
        {
            int seq = 0;
            std::int64_t const p = plannedRelNs(step, &seq);
            auto const b = mBeatOf.find(seq);
            return {mOriginNs + p, seq, b == mBeatOf.end() ? 0 : b->second};
        }
    }
    std::int64_t const n = rel > mEndRelNs ? ceilDiv(rel - mEndRelNs, mPostBeatNs) : 0;
    return {mOriginNs + mEndRelNs + n * mPostBeatNs, kPostSeq, mPostBeatNs};
}

int StepClock::tokensPerStep(int seq, int fallback) const
{
    auto const it = mKOf.find(seq);
    return it == mKOf.end() ? fallback : it->second;
}

FrameSizePolicy::FrameSizePolicy(int maxPerFrame, std::string_view distributionJson, std::uint64_t seed)
    : mMaxPerFrame(maxPerFrame)
    , mRng(seed)
{
    if (maxPerFrame < 0)
    {
        throw std::invalid_argument("szr: max-per-frame must be >= 0");
    }
    if (distributionJson.empty())
    {
        return;
    }
    std::vector<double> weights;
    try
    {
        auto const j = nlohmann::json::parse(distributionJson);
        if (j.value("schema", "") != "capkit.szr_frame_sizes/1")
        {
            throw std::runtime_error("szr frame sizes: schema must be capkit.szr_frame_sizes/1");
        }
        for (auto const& e : j.at("sizes"))
        {
            auto const size = e.at(0).get<std::int64_t>();
            auto const w = e.at(1).get<double>();
            if (size < 1 || !(w > 0))
            {
                throw std::runtime_error("szr frame sizes: entries are [size >= 1, weight > 0]");
            }
            mSizes.push_back(static_cast<std::size_t>(size));
            weights.push_back(w);
        }
    }
    catch (nlohmann::json::exception const& e)
    {
        throw std::runtime_error(std::string("szr frame sizes: ") + e.what());
    }
    if (mSizes.empty())
    {
        throw std::runtime_error("szr frame sizes: empty distribution");
    }
    mDist = std::discrete_distribution<std::size_t>(weights.begin(), weights.end());
}

void FrameSizePolicy::split(std::size_t released, std::vector<std::size_t>& sizes)
{
    sizes.clear();
    std::size_t left = released;
    while (left > 0)
    {
        std::size_t m = left;
        if (!mSizes.empty())
        {
            m = std::min(m, mSizes[mDist(mRng)]);
        }
        if (mMaxPerFrame > 0)
        {
            m = std::min(m, static_cast<std::size_t>(mMaxPerFrame));
        }
        sizes.push_back(m);
        left -= m;
    }
}

} // namespace tensorrt_llm::oehost::szr
