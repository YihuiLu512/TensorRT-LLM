// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Qwen3.6-35B-A3B model executor: checkpoint loading and weight preparation, memory planning, the target and
//! MTP forward passes and sampling over a scheduler [`q36_sched::StepPlan`].

pub mod config;
pub mod die;
pub mod executor;
pub mod forward;
pub mod memory;
pub mod meta;
pub mod rubikv;
pub mod safetensors;
pub mod weights;
pub mod workspace;
