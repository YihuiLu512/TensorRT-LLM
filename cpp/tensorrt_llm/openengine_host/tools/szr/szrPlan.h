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

//! S-ZR replay plan: the S-NX step grid (capstubs.null_executor.StepClock over capcommon.schedule.BeatSchedule) and
//! the policy that cuts one step's released responses into frames.

#include <cstdint>
#include <map>
#include <random>
#include <string_view>
#include <vector>

namespace tensorrt_llm::oehost::szr
{

constexpr int kPreSeq = -1;  //!< Grid before the tier table origin.
constexpr int kPostSeq = -2; //!< Grid after the last tier.

struct GridPoint
{
    std::int64_t plannedNs = 0; //!< Absolute CLOCK_MONOTONIC ns.
    int seq = kPreSeq;          //!< Tier seq, kPreSeq or kPostSeq.
    std::int64_t beatNs = 0;
};

//! Planned step times, as S-NX's StepClock: without a timetable anchor + n * beat; with one, the tier table's beat
//! schedule from the origin, and outside it a grid of pre / post beats.
class StepClock
{
public:
    struct Segment
    {
        std::int64_t firstStep = 0;
        std::int64_t startNs = 0; //!< Relative to the origin.
        std::int64_t beatNs = 0;
        std::int64_t nSteps = 0;
        int seq = 0;
    };

    //! Fixed grid (no tier table).
    StepClock(std::int64_t beatNs, std::int64_t anchorNs);

    //! Parses a capkit.szr_timetable/1 document (written by capstubs.szr_launch from the tier table). Throws
    //! std::runtime_error.
    [[nodiscard]] static StepClock fromTimetableJson(std::string_view text);

    [[nodiscard]] GridPoint atOrAfter(std::int64_t tNs) const;

    [[nodiscard]] GridPoint nextAfter(std::int64_t plannedNs) const
    {
        return atOrAfter(plannedNs + 1);
    }

    //! tokens_per_step of a tier; fallback for the pre / post grid and unknown tiers.
    [[nodiscard]] int tokensPerStep(int seq, int fallback) const;

    [[nodiscard]] int streamInterval() const noexcept
    {
        return mStreamInterval;
    }

    [[nodiscard]] bool hasTimetable() const noexcept
    {
        return mHasTable;
    }

private:
    StepClock() = default;
    [[nodiscard]] std::int64_t plannedRelNs(std::int64_t step, int* seq) const;
    [[nodiscard]] bool stepAtOrAfter(std::int64_t relNs, std::int64_t* step) const;

    bool mHasTable = false;
    std::int64_t mBeatNs = 0;
    std::int64_t mAnchorNs = 0;
    std::int64_t mOriginNs = 0;
    std::int64_t mEndRelNs = 0;
    std::int64_t mPreBeatNs = 0;
    std::int64_t mPostBeatNs = 0;
    std::int64_t mNSteps = 0;
    int mStreamInterval = 0;
    std::vector<Segment> mSegments;
    std::map<int, std::int64_t> mBeatOf;
    std::map<int, int> mKOf;
};

//! How many responses go into each frame of one step.
class FrameSizePolicy
{
public:
    //! maxPerFrame 0 = no cap. distributionJson: capkit.szr_frame_sizes/1 {"sizes": [[size, weight], ...]} or empty.
    FrameSizePolicy(int maxPerFrame, std::string_view distributionJson, std::uint64_t seed);

    //! Frame sizes for a step that released `released` responses (sum == released).
    void split(std::size_t released, std::vector<std::size_t>& sizes);

private:
    int mMaxPerFrame;
    std::vector<std::size_t> mSizes;
    std::discrete_distribution<std::size_t> mDist;
    std::mt19937_64 mRng;
};

} // namespace tensorrt_llm::oehost::szr
