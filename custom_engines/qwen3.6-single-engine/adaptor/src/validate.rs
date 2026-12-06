// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict request validation and translation from `trtllm.engine.v1.Request` to `q36_sched::Request`.

use q36_sched::{prompt_fits_kv, Request as EngineRequest, SamplingParams as EngineSampling};

use crate::capabilities::EngineStaticInfo;
use crate::pb;
use crate::{ENGINE_NAME, MAX_REQUEST_ID_BYTES, MAX_STOP_SEQUENCES, MAX_STOP_SEQUENCE_LEN};

const MIN_SAMPLING_TEMPERATURE: f32 = 1e-30;

#[derive(Clone, Debug)]
pub struct RejectError {
    pub code: pb::ErrorCode,
    pub retry_scope: pb::RetryScope,
    pub field: Option<String>,
    pub message: String,
    pub engine_fatal: bool,
}

impl RejectError {
    pub fn invalid(field: impl Into<String>, msg: impl Into<String>) -> Self {
        Self {
            code: pb::ErrorCode::InvalidArgument,
            retry_scope: pb::RetryScope::None,
            field: Some(field.into()),
            message: msg.into(),
            engine_fatal: false,
        }
    }

    pub fn unsupported(field: impl Into<String>, msg: impl Into<String>) -> Self {
        Self {
            code: pb::ErrorCode::Unsupported,
            retry_scope: pb::RetryScope::None,
            field: Some(field.into()),
            message: format!("{} (not supported by {ENGINE_NAME})", msg.into()),
            engine_fatal: false,
        }
    }

    pub fn context_too_long(msg: impl Into<String>) -> Self {
        Self {
            code: pb::ErrorCode::ContextTooLong,
            retry_scope: pb::RetryScope::None,
            field: Some("prompt_tokens".to_string()),
            message: msg.into(),
            engine_fatal: false,
        }
    }

    pub fn to_proto(&self) -> pb::ErrorInfo {
        pb::ErrorInfo {
            code: self.code as i32,
            retry_scope: self.retry_scope as i32,
            field: self.field.clone(),
            message: self.message.clone(),
            engine_fatal: self.engine_fatal,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ValidatedRequest {
    pub handle: u64,
    pub prompt_len: u32,
    pub streaming: bool,
    pub effective_max_tokens: u32,
    pub max_tokens_clamped: bool,
    pub end_id: i32,
    pub ignore_eos: bool,
    pub stop_sequences: Vec<Vec<i32>>,
    pub max_stop_seq_len: usize,
    pub want_perf: bool,
    pub want_decoding_stats: bool,
    pub engine_request: EngineRequest,
}

fn check_float_domain(field: &str, val: f32, dom: Option<&pb::FloatParamDomain>) -> Result<(), RejectError> {
    if !val.is_finite() {
        return Err(RejectError::invalid(
            field,
            format!("{field} must be a finite 32-bit float"),
        ));
    }
    let Some(dom) = dom else {
        return Err(RejectError::unsupported(field, format!("{field} is unsupported")));
    };
    match pb::ParamDomainKind::try_from(dom.kind).unwrap_or(pb::ParamDomainKind::Unsupported) {
        pb::ParamDomainKind::Unsupported => Err(RejectError::unsupported(
            field,
            format!("{field} is unsupported"),
        )),
        pb::ParamDomainKind::Any => Ok(()),
        pb::ParamDomainKind::Values | pb::ParamDomainKind::NoEffectOnly => {
            let ok = if !dom.values.is_empty() {
                dom.values.iter().any(|&v| val == v)
            } else {
                dom.default_value.is_some_and(|v| val == v)
            };
            if ok {
                Ok(())
            } else {
                Err(RejectError::unsupported(
                    field,
                    format!("{field}={val} is not accepted"),
                ))
            }
        }
        pb::ParamDomainKind::Range => {
            if let Some(lo) = dom.min_value {
                if if dom.min_exclusive { val <= lo } else { val < lo } {
                    return Err(RejectError::unsupported(
                        field,
                        format!("{field}={val} is below allowed range"),
                    ));
                }
            }
            if let Some(hi) = dom.max_value {
                if if dom.max_exclusive { val >= hi } else { val > hi } {
                    return Err(RejectError::unsupported(
                        field,
                        format!("{field}={val} is above allowed range"),
                    ));
                }
            }
            Ok(())
        }
    }
}

fn check_u32_domain(field: &str, val: u32, dom: Option<&pb::Uint32ParamDomain>) -> Result<(), RejectError> {
    let Some(dom) = dom else {
        return Err(RejectError::unsupported(field, format!("{field} is unsupported")));
    };
    match pb::ParamDomainKind::try_from(dom.kind).unwrap_or(pb::ParamDomainKind::Unsupported) {
        pb::ParamDomainKind::Unsupported => Err(RejectError::unsupported(
            field,
            format!("{field} is unsupported"),
        )),
        pb::ParamDomainKind::Any => Ok(()),
        pb::ParamDomainKind::Values | pb::ParamDomainKind::NoEffectOnly => {
            let ok = if !dom.values.is_empty() {
                dom.values.contains(&val)
            } else {
                dom.default_value == Some(val)
            };
            if ok {
                Ok(())
            } else {
                Err(RejectError::unsupported(
                    field,
                    format!("{field}={val} is not accepted"),
                ))
            }
        }
        pb::ParamDomainKind::Range => {
            if let Some(lo) = dom.min_value {
                if val < lo {
                    return Err(RejectError::unsupported(
                        field,
                        format!("{field}={val} is below allowed range"),
                    ));
                }
            }
            if let Some(hi) = dom.max_value {
                if val > hi {
                    return Err(RejectError::unsupported(
                        field,
                        format!("{field}={val} is above allowed range"),
                    ));
                }
            }
            Ok(())
        }
    }
}

/// Validates `req` against `info` and `caps` (rejecting any undeclared/unsupported field without
/// silent drops) and builds a ready-to-submit `q36_sched::Request` with pre-computed block hashes
/// and pre-reserved output capacity off the engine thread.
pub fn validate_request(
    req: &pb::Request,
    info: &EngineStaticInfo,
    caps: &pb::Capabilities,
) -> Result<ValidatedRequest, RejectError> {
    let handle = req
        .handle
        .ok_or_else(|| RejectError::invalid("handle", "request.handle is required"))?;

    if req.request_id.len() > MAX_REQUEST_ID_BYTES {
        return Err(RejectError::invalid(
            "request_id",
            "request_id UTF-8 length exceeds 128 bytes",
        ));
    }

    // REQ-05 phase
    let phase = pb::Phase::try_from(req.phase)
        .map_err(|_| RejectError::unsupported("phase", "unknown phase enum value"))?;
    let is_disagg = matches!(phase, pb::Phase::ContextOnly | pb::Phase::GenerationOnly);
    let disagg_cap = caps.disagg.as_ref();
    let disagg_available = disagg_cap.is_some_and(|d| !d.transfer_backend.is_empty());
    if is_disagg && !disagg_available {
        return Err(RejectError {
            code: pb::ErrorCode::DisaggUnavailable,
            retry_scope: pb::RetryScope::None,
            field: Some("phase".to_string()),
            message: "engine has no KV cache transceiver configured for disaggregated requests".to_string(),
            engine_fatal: false,
        });
    }
    let phase_ok = disagg_cap.is_some_and(|d| d.phases.contains(&(phase as i32)));
    if !phase_ok {
        return Err(RejectError {
            code: pb::ErrorCode::PhaseNotSupported,
            retry_scope: pb::RetryScope::None,
            field: Some("phase".to_string()),
            message: "phase is not in declared phases".to_string(),
            engine_fatal: false,
        });
    }

    // REQ-70..73 disagg forbidden for AGGREGATED
    if let Some(d) = &req.disagg {
        if d.request_id.is_some()
            || d.schedule_style != pb::ScheduleStyle::Unspecified as i32
            || d.handoff.is_some()
            || d.prefill_usage.is_some()
        {
            return Err(RejectError::invalid(
                "disagg",
                "disagg fields must not be set for PHASE_AGGREGATED",
            ));
        }
    }

    // REQ-03 prompt_tokens
    if req.prompt_tokens.is_empty() {
        return Err(RejectError::invalid(
            "prompt_tokens",
            "prompt_tokens must not be empty",
        ));
    }
    let vocab_i32 = info.vocab_size as i32;
    let prompt_len = req.prompt_tokens.len() as u32;
    if prompt_len >= info.max_seq_len {
        return Err(RejectError::context_too_long(format!(
            "prompt length {prompt_len} meets or exceeds max_seq_len {}",
            info.max_seq_len
        )));
    }
    if !prompt_fits_kv(prompt_len, &info.cache_cfg, &info.policy) {
        return Err(RejectError::context_too_long(format!(
            "prompt length {prompt_len} exceeds KV pool capacity ({} pages of {} tokens, watermark {})",
            info.cache_cfg.num_kv_pages,
            info.cache_cfg.page_size,
            info.policy.admission_watermark_pages
        )));
    }
    // Branchless single-pass range check (maps negative i32 to >= u32::MAX/2 >= vocab_size).
    let vocab_u32 = info.vocab_size;
    let mut bad_tok: Option<i32> = None;
    for &t in &req.prompt_tokens {
        if (t as u32) >= vocab_u32 {
            bad_tok = Some(t);
            break;
        }
    }
    if let Some(t) = bad_tok {
        return Err(RejectError::invalid(
            "prompt_tokens",
            format!("prompt_tokens contains token {t} out of vocabulary range [0, {vocab_i32})"),
        ));
    }

    // REQ-04, 07, 10..17, 53..55, 60..68 unsupported capability groups
    if !req.encoder_input_tokens.is_empty() {
        return Err(RejectError::unsupported(
            "encoder_input_tokens",
            "encoder-decoder is not supported",
        ));
    }
    if req.queue_age_us.is_some() {
        return Err(RejectError::unsupported(
            "queue_age_us",
            "queue_age_us is not supported",
        ));
    }
    if let Some(mm) = &req.mm {
        let io_non_empty = mm
            .io_options
            .as_ref()
            .is_some_and(|e| !e.ext_namespace.is_empty() || !e.entries.is_empty());
        let proc_non_empty = mm
            .processor_options
            .as_ref()
            .is_some_and(|e| !e.ext_namespace.is_empty() || !e.entries.is_empty());
        if mm.mode != pb::MultimodalMode::None as i32
            || !mm.media.is_empty()
            || !mm.items.is_empty()
            || !mm.model_inputs.is_empty()
            || !mm.embeddings.is_empty()
            || mm.item_metadata.is_some()
            || io_non_empty
            || proc_non_empty
        {
            return Err(RejectError::unsupported("mm", "multimodal inputs are not supported"));
        }
    }
    if !req.logits_processors.is_empty() {
        return Err(RejectError::unsupported(
            "logits_processors",
            "logits_processors is not supported",
        ));
    }
    if let Some(g) = &req.guided {
        if g.kind.is_some() {
            return Err(RejectError::unsupported(
                "guided",
                "guided decoding is not supported",
            ));
        }
    }
    if req.lora.is_some() {
        return Err(RejectError::unsupported("lora", "LoRA adapters are not supported"));
    }
    if let Some(sc) = &req.sched {
        if sc.priority.is_some() {
            return Err(RejectError::unsupported("sched.priority", "priority unsupported"));
        }
        if sc.attention_dp_rank.is_some() {
            return Err(RejectError::unsupported(
                "sched.attention_dp_rank",
                "attention_dp_rank unsupported",
            ));
        }
        if sc.attention_dp_relax.is_some() {
            return Err(RejectError::unsupported(
                "sched.attention_dp_relax",
                "attention_dp_relax unsupported",
            ));
        }
        if !sc.agent_hierarchy.is_empty() {
            return Err(RejectError::unsupported(
                "sched.agent_hierarchy",
                "agent_hierarchy unsupported",
            ));
        }
        if sc.subagent_affinity_id.is_some() {
            return Err(RejectError::unsupported(
                "sched.subagent_affinity_id",
                "subagent_affinity_id unsupported",
            ));
        }
        if sc.conversation_id.is_some() {
            return Err(RejectError::unsupported(
                "sched.conversation_id",
                "conversation_id unsupported",
            ));
        }
    }
    if let Some(kv) = &req.kv {
        if kv.cache_salt.is_some() {
            return Err(RejectError::unsupported("kv.cache_salt", "cache_salt unsupported"));
        }
        if kv.retention.is_some() {
            return Err(RejectError::unsupported("kv.retention", "retention unsupported"));
        }
        if kv.hints.is_some() {
            return Err(RejectError::unsupported("kv.hints", "hints unsupported"));
        }
    }

    // REQ-20..35 SamplingParams
    // Protocol defaults: temperature=1.0, top_k=0 -> q36 -1 (disabled), top_p=1.0,
    // presence_penalty=0.0, repetition_penalty=1.0, seed=None.
    let mut sp = EngineSampling::default();
    if let Some(s) = &req.sampling {
        let sc = caps.sampling.as_ref();
        let use_beam_search = s.use_beam_search == Some(true);
        if s.num_sequences > 1 && (s.beam_width > 1 || use_beam_search) {
            return Err(RejectError::invalid(
                if use_beam_search {
                    "sampling.use_beam_search"
                } else {
                    "sampling.num_sequences"
                },
                "sampling.num_sequences must be 1 when beam search is enabled",
            ));
        }
        if use_beam_search {
            return Err(RejectError::unsupported(
                "sampling.use_beam_search",
                "use_beam_search unsupported",
            ));
        }
        if s.num_sequences > 1 {
            return Err(RejectError::unsupported(
                "sampling.num_sequences",
                "num_sequences > 1 unsupported",
            ));
        }
        if s.beam_width > 1 {
            return Err(RejectError::unsupported(
                "sampling.beam_width",
                "beam_width > 1 unsupported",
            ));
        }
        if let Some(nrb) = s.num_return_beams {
            if nrb == 0 {
                return Err(RejectError::invalid(
                    "sampling.num_return_beams",
                    "num_return_beams must be >= 1",
                ));
            }
            if nrb > 1 {
                return Err(RejectError::unsupported(
                    "sampling.num_return_beams",
                    "num_return_beams > 1 unsupported",
                ));
            }
        }
        if !s.beam_width_array.is_empty() {
            return Err(RejectError::unsupported(
                "sampling.beam_width_array",
                "beam_width_array unsupported",
            ));
        }
        if let Some(t) = s.temperature {
            if !t.is_finite() || t < 0.0 {
                return Err(RejectError::invalid(
                    "sampling.temperature",
                    "temperature must be finite and >= 0",
                ));
            }
            check_float_domain(
                "sampling.temperature",
                t,
                sc.and_then(|c| c.temperature.as_ref()),
            )?;
            sp.temperature = if t > 0.0 && t < MIN_SAMPLING_TEMPERATURE { 0.0 } else { t };
        }
        if let Some(k) = s.top_k {
            if k > i32::MAX as u32 {
                return Err(RejectError::invalid(
                    "sampling.top_k",
                    "top_k exceeds INT32_MAX",
                ));
            }
            check_u32_domain("sampling.top_k", k, sc.and_then(|c| c.top_k.as_ref()))?;
            // Critical engine.v1 -> q36 mapping: 0 means "no top-k limit", which in q36 is -1.
            sp.top_k = if k == 0 { -1 } else { k as i32 };
        }
        if let Some(p) = s.top_p {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                return Err(RejectError::invalid(
                    "sampling.top_p",
                    "top_p must be in (0, 1]",
                ));
            }
            check_float_domain("sampling.top_p", p, sc.and_then(|c| c.top_p.as_ref()))?;
            sp.top_p = p;
        }
        if s.top_p_decay.is_some() {
            return Err(RejectError::unsupported("sampling.top_p_decay", "unsupported"));
        }
        if s.top_p_min.is_some() {
            return Err(RejectError::unsupported("sampling.top_p_min", "unsupported"));
        }
        if s.top_p_reset_ids.is_some() {
            return Err(RejectError::unsupported("sampling.top_p_reset_ids", "unsupported"));
        }
        if let Some(mp) = s.min_p {
            if !mp.is_finite() || !(0.0..=1.0).contains(&mp) {
                return Err(RejectError::invalid(
                    "sampling.min_p",
                    "min_p must be in [0, 1]",
                ));
            }
            check_float_domain("sampling.min_p", mp, sc.and_then(|c| c.min_p.as_ref()))?;
        }
        if let Some(seed) = s.seed {
            sp.seed = Some(seed);
        }
        if let Some(rp) = s.repetition_penalty {
            if !rp.is_finite() || rp <= 0.0 {
                return Err(RejectError::invalid(
                    "sampling.repetition_penalty",
                    "repetition_penalty must be finite and > 0",
                ));
            }
            check_float_domain(
                "sampling.repetition_penalty",
                rp,
                sc.and_then(|c| c.repetition_penalty.as_ref()),
            )?;
            sp.repetition_penalty = rp;
        }
        if let Some(pp) = s.presence_penalty {
            check_float_domain(
                "sampling.presence_penalty",
                pp,
                sc.and_then(|c| c.presence_penalty.as_ref()),
            )?;
            sp.presence_penalty = pp;
        }
        if let Some(fp) = s.frequency_penalty {
            check_float_domain(
                "sampling.frequency_penalty",
                fp,
                sc.and_then(|c| c.frequency_penalty.as_ref()),
            )?;
        }
        if s.prompt_ignore_length.is_some() {
            return Err(RejectError::unsupported(
                "sampling.prompt_ignore_length",
                "unsupported",
            ));
        }
        if s.no_repeat_ngram_size.is_some() {
            return Err(RejectError::unsupported(
                "sampling.no_repeat_ngram_size",
                "unsupported",
            ));
        }
        if s.length_penalty.is_some() {
            return Err(RejectError::unsupported("sampling.length_penalty", "unsupported"));
        }
        if s.early_stopping.is_some() {
            return Err(RejectError::unsupported("sampling.early_stopping", "unsupported"));
        }
        if s.beam_search_diversity_rate.is_some() {
            return Err(RejectError::unsupported(
                "sampling.beam_search_diversity_rate",
                "unsupported",
            ));
        }
        if !s.logit_bias.is_empty() {
            return Err(RejectError::unsupported("sampling.logit_bias", "unsupported"));
        }
        if s.logprobs_mode != pb::LogprobsMode::Unspecified as i32 {
            let mode_ok = caps
                .logprobs
                .as_ref()
                .is_some_and(|lp| lp.modes.contains(&s.logprobs_mode));
            if !mode_ok {
                return Err(RejectError::unsupported(
                    "sampling.logprobs_mode",
                    "logprobs_mode not supported",
                ));
            }
        }
    }

    // REQ-40..46 StopParams
    let Some(st) = &req.stop else {
        return Err(RejectError::invalid("stop.end_id", "stop.end_id is required"));
    };
    let Some(end_id) = st.end_id else {
        return Err(RejectError::invalid("stop.end_id", "stop.end_id is required"));
    };
    if end_id < 0 || end_id >= vocab_i32 {
        return Err(RejectError::invalid(
            "stop.end_id",
            "stop.end_id out of vocabulary range",
        ));
    }
    if let Some(pad_id) = st.pad_id {
        if pad_id < 0 || pad_id >= vocab_i32 {
            return Err(RejectError::invalid(
                "stop.pad_id",
                "stop.pad_id out of vocabulary range",
            ));
        }
    }

    let budget = info.max_seq_len - prompt_len;
    let (effective_max_tokens, max_tokens_clamped) = match st.max_tokens {
        Some(0) => {
            return Err(RejectError::invalid(
                "stop.max_tokens",
                "stop.max_tokens must be >= 1",
            ));
        }
        Some(m) if m > budget => (budget, true),
        Some(m) => (m, false),
        None => (budget, false),
    };

    if let Some(min_tok) = st.min_tokens {
        if let Some(m) = st.max_tokens {
            if min_tok > m {
                return Err(RejectError::invalid(
                    "stop.min_tokens",
                    "stop.min_tokens exceeds stop.max_tokens",
                ));
            }
        }
        check_u32_domain(
            "stop.min_tokens",
            min_tok,
            caps.stop.as_ref().and_then(|c| c.min_tokens.as_ref()),
        )?;
    }

    if !st.bad_sequences.is_empty() {
        return Err(RejectError::unsupported(
            "stop.bad_sequences",
            "bad_sequences is not supported",
        ));
    }
    if st.sequences.len() as u32 > MAX_STOP_SEQUENCES {
        return Err(RejectError::invalid(
            "stop.sequences",
            "too many stop.sequences",
        ));
    }

    let mut engine_stop_ids: Vec<u32> = Vec::with_capacity(
        st.sequences.len() + usize::from(!st.ignore_eos),
    );
    if !st.ignore_eos {
        engine_stop_ids.push(end_id as u32);
    }
    let mut stop_sequences: Vec<Vec<i32>> = if st.sequences.is_empty() {
        Vec::new()
    } else {
        Vec::with_capacity(st.sequences.len())
    };
    let mut max_stop_seq_len = 0usize;
    for seq in &st.sequences {
        if seq.tokens.is_empty() {
            return Err(RejectError::invalid(
                "stop.sequences",
                "stop sequence must not be empty",
            ));
        }
        if seq.tokens.len() as u32 > MAX_STOP_SEQUENCE_LEN {
            return Err(RejectError::invalid(
                "stop.sequences",
                "stop sequence exceeds max_sequence_len",
            ));
        }
        for &t in &seq.tokens {
            if (t as u32) >= vocab_u32 {
                return Err(RejectError::invalid(
                    "stop.sequences",
                    "stop sequence token out of vocabulary range",
                ));
            }
        }
        if seq.tokens.len() == 1 {
            let sid = seq.tokens[0] as u32;
            if !engine_stop_ids.contains(&sid) {
                engine_stop_ids.push(sid);
            }
        }
        if seq.tokens.len() > max_stop_seq_len {
            max_stop_seq_len = seq.tokens.len();
        }
        stop_sequences.push(seq.tokens.clone());
    }

    // REQ-47..51, 56 OutputOptions
    let mut want_perf = caps.metrics.as_ref().is_some_and(|m| m.forced_perf);
    let mut want_decoding_stats = false;
    if let Some(o) = &req.output {
        if let Some(lp) = o.logprobs {
            match caps.logprobs.as_ref().and_then(|c| c.max_top_k) {
                None => {
                    return Err(RejectError::unsupported(
                        "output.logprobs",
                        "output.logprobs is unsupported",
                    ));
                }
                Some(max_k) if lp > max_k => {
                    return Err(RejectError::invalid(
                        "output.logprobs",
                        format!("output.logprobs exceeds max_top_k ({max_k})"),
                    ));
                }
                Some(_) => {}
            }
        }
        if o.logprob_rank == Some(true) && !caps.logprobs.as_ref().is_some_and(|c| c.rank) {
            return Err(RejectError::unsupported(
                "output.logprob_rank",
                "logprob_rank unsupported",
            ));
        }
        if o.prompt_logprobs.is_some() {
            return Err(RejectError::unsupported(
                "output.prompt_logprobs",
                "prompt_logprobs unsupported",
            ));
        }
        if o.prompt_logprob_rank == Some(true) && !caps.logprobs.as_ref().is_some_and(|c| c.rank) {
            return Err(RejectError::unsupported(
                "output.prompt_logprob_rank",
                "prompt_logprob_rank unsupported",
            ));
        }
        if let Some(t) = &o.tensors {
            if t.context_logits
                || t.generation_logits
                || t.encoder_output
                || t.routed_experts
                || !t.additional_context.is_empty()
                || !t.additional_generation.is_empty()
            {
                return Err(RejectError::unsupported(
                    "output.tensors",
                    "output tensors unsupported",
                ));
            }
        }
        if let Some(m) = &o.metrics {
            if m.perf {
                want_perf = true;
            }
            if m.time_breakdown {
                return Err(RejectError::unsupported(
                    "output.metrics.time_breakdown",
                    "time_breakdown unsupported",
                ));
            }
            if m.decoding_stats {
                want_decoding_stats = true;
            }
        }
        if o.return_expanded_prompt {
            return Err(RejectError::unsupported(
                "output.return_expanded_prompt",
                "return_expanded_prompt unsupported",
            ));
        }
    }

    // Pre-allocate prompt + output room and bulk-copy i32 -> u32 (identical bit pattern after
    // range check), then compute prefix-cache block hashes OFF the engine thread.
    let plen = prompt_len as usize;
    let mut prompt: Vec<u32> = Vec::with_capacity(
        plen.saturating_add(effective_max_tokens.min(65536) as usize),
    );
    unsafe {
        std::ptr::copy_nonoverlapping(
            req.prompt_tokens.as_ptr() as *const u32,
            prompt.as_mut_ptr(),
            plen,
        );
        prompt.set_len(plen);
    }
    let mut block_hashes = Vec::with_capacity(plen / info.tokens_per_block.max(1) as usize);
    q36_sched::hash::extend_hashes(&mut block_hashes, &prompt, info.tokens_per_block as usize);

    let engine_request = EngineRequest {
        id: 0,
        prompt,
        max_tokens: effective_max_tokens,
        sampling: sp,
        stop_token_ids: engine_stop_ids,
        // Protocol-1 explicitly provides stop.end_id and stop.sequences; keep scheduler ignore_eos=true
        // so only the exact set we passed in `stop_token_ids` triggers stops.
        ignore_eos: true,
        block_hashes,
    };

    Ok(ValidatedRequest {
        handle,
        prompt_len,
        streaming: req.streaming,
        effective_max_tokens,
        max_tokens_clamped,
        end_id,
        ignore_eos: st.ignore_eos,
        stop_sequences,
        max_stop_seq_len,
        want_perf,
        want_decoding_stats,
        engine_request,
    })
}
