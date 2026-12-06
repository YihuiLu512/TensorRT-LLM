// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// NVTX v3 is a header-only C library (the push / pop entry points resolve through an injection table filled by a
// tool such as nsys on first use); this file instantiates it for engine::nvtx_push / nvtx_pop (src/engine.rs).
#include <nvtx3/nvToolsExt.h>

void q36k_nvtx_range_push(const char* message) { nvtxRangePushA(message); }

void q36k_nvtx_range_pop(void) { nvtxRangePop(); }
