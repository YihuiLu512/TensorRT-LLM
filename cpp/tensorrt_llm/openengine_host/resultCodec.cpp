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

#include "tensorrt_llm/openengine_host/resultCodec.h"

#include "tensorrt_llm/executor/serialization.h"

#include <sstream>
#include <stdexcept>

namespace tensorrt_llm::oehost
{

std::size_t probeResultCodec()
{
    namespace tle = tensorrt_llm::executor;
    tle::Result r;
    r.isFinal = true;
    r.outputTokenIds = {{1, 2, 3}};
    r.finishReasons = {tle::FinishReason::kLENGTH};
    std::ostringstream os;
    tle::Serialization::serialize(r, os);
    std::string const bytes = os.str();
    std::istringstream is(bytes);
    auto const back = tle::Serialization::deserializeResult(is);
    if (!back.isFinal || back.outputTokenIds != r.outputTokenIds || back.finishReasons != r.finishReasons
        || bytes.size() != tle::Serialization::serializedSize(r))
    {
        throw std::runtime_error("libtensorrt_llm Result round trip mismatch");
    }
    return bytes.size();
}

} // namespace tensorrt_llm::oehost
