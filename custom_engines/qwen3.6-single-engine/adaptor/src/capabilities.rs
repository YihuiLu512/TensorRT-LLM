// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CAP-01..21 capability declarations and CAP-02 canonical `TokenizerFingerprint`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use q36_sched::{CacheConfig, SchedPolicy};
use serde_json::Value;

use crate::pb;
use crate::sha256::{sha256_file_hex, Sha256};
use crate::{
    ENGINE_NAME, ITERATION_STATS_MAX, MAX_STOP_SEQUENCES, MAX_STOP_SEQUENCE_LEN,
    MODEL_EOS_ENDOFTEXT, MODEL_EOS_IM_END, MODEL_PAGE_TOKENS, MODEL_VOCAB_SIZE,
};

#[derive(Clone, Debug)]
pub struct EngineStaticInfo {
    pub model_dir: Option<PathBuf>,
    pub tokenizer_dir: Option<PathBuf>,
    pub model_id: String,
    pub served_model_name: String,
    pub architecture: String,
    pub engine_build: String,
    pub host_build: String,
    pub instance_id: String,
    pub vocab_size: u32,
    pub max_seq_len: u32,
    pub max_num_tokens: u32,
    pub max_batch_size: u32,
    pub tokens_per_block: u32,
    pub total_blocks: u32,
    pub host_blocks: u32,
    pub num_spec: u32,
    pub eos_token_ids: Vec<i32>,
    pub bos_token_id: Option<i32>,
    pub pad_token_id: Option<i32>,
    pub reasoning_parser: Option<String>,
    pub tool_call_parser: Option<String>,
    pub tokenizer_vocab_size: u32,
    pub tokenizer_eos_token_ids: Vec<i32>,
    pub tokenizer_bos_token_id: Option<i32>,
    pub tokenizer_files_sha256: Vec<u8>,
    pub model_load_ms: f64,
    pub cache_cfg: CacheConfig,
    pub policy: SchedPolicy,
}

impl EngineStaticInfo {
    pub fn from_runtime(
        model_dir: Option<PathBuf>,
        tokenizer_dir: Option<PathBuf>,
        served_model_name: String,
        max_seq_len: u32,
        cache_cfg: CacheConfig,
        policy: SchedPolicy,
        load_ms: f64,
    ) -> Self {
        let model_id = model_dir
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| served_model_name.clone());

        let mut info = Self {
            model_dir,
            tokenizer_dir,
            model_id,
            served_model_name,
            architecture: "Qwen3_5MoeForConditionalGeneration".to_string(),
            engine_build: format!("q36-v{}", env!("CARGO_PKG_VERSION")),
            host_build: format!("q36-serve-grpc-rust-{}", env!("CARGO_PKG_VERSION")),
            instance_id: format!("q36-pid-{}", std::process::id()),
            vocab_size: MODEL_VOCAB_SIZE,
            max_seq_len,
            max_num_tokens: cache_cfg.max_step_tokens,
            max_batch_size: cache_cfg.num_slots,
            tokens_per_block: if cache_cfg.page_size > 0 {
                cache_cfg.page_size
            } else {
                MODEL_PAGE_TOKENS
            },
            total_blocks: cache_cfg.num_kv_pages,
            host_blocks: cache_cfg.num_host_kv_pages,
            num_spec: cache_cfg.num_spec,
            eos_token_ids: vec![MODEL_EOS_ENDOFTEXT, MODEL_EOS_IM_END],
            bos_token_id: None,
            pad_token_id: None,
            reasoning_parser: Some("qwen3_5".to_string()),
            tool_call_parser: Some("qwen3_coder".to_string()),
            tokenizer_vocab_size: 0,
            tokenizer_eos_token_ids: Vec::new(),
            tokenizer_bos_token_id: None,
            tokenizer_files_sha256: Vec::new(),
            model_load_ms: load_ms,
            cache_cfg,
            policy,
        };
        populate_disk_metadata(&mut info);
        info
    }
}

fn collect_int_ids(val: &Value, out: &mut BTreeSet<i32>) {
    if let Some(i) = val.as_i64() {
        if let Ok(v) = i32::try_from(i) {
            out.insert(v);
        }
    } else if let Some(arr) = val.as_array() {
        for el in arr {
            if let Some(i) = el.as_i64() {
                if let Ok(v) = i32::try_from(i) {
                    out.insert(v);
                }
            }
        }
    }
}

fn resolve_token_field(val: &Value, token_to_id: &HashMap<String, i32>, out: &mut BTreeSet<i32>) {
    match val {
        Value::Null => {}
        Value::Number(n) => {
            if let Some(i) = n.as_i64().and_then(|x| i32::try_from(x).ok()) {
                out.insert(i);
            }
        }
        Value::String(s) => {
            if let Some(&id) = token_to_id.get(s) {
                out.insert(id);
            }
        }
        Value::Object(map) => {
            if let Some(content) = map.get("content").and_then(Value::as_str) {
                if let Some(&id) = token_to_id.get(content) {
                    out.insert(id);
                }
            }
        }
        Value::Array(arr) => {
            for el in arr {
                resolve_token_field(el, token_to_id, out);
            }
        }
        Value::Bool(_) => {}
    }
}

fn read_json_file(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Populates CAP-01 model metadata and CAP-02 canonical `TokenizerFingerprint` from disk,
/// matching `tensorrt_llm/llmapi/engine_client/grpc/capabilities.py:compute_local_tokenizer_fingerprint`.
pub fn populate_disk_metadata(info: &mut EngineStaticInfo) {
    if let Some(model_dir) = info.model_dir.as_deref() {
        if let Some(j) = read_json_file(&model_dir.join("config.json")) {
            let text_cfg = j.get("text_config").and_then(Value::as_object);
            if let Some(arch) = j
                .get("architectures")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_str)
            {
                info.architecture = arch.to_string();
            } else if let Some(mt) = j.get("model_type").and_then(Value::as_str) {
                info.architecture = mt.to_string();
            } else if let Some(mt) = text_cfg.and_then(|t| t.get("model_type")).and_then(Value::as_str) {
                info.architecture = mt.to_string();
            }

            let read_i32 = |key: &str| -> Option<i32> {
                j.get(key)
                    .and_then(Value::as_i64)
                    .or_else(|| text_cfg.and_then(|t| t.get(key)).and_then(Value::as_i64))
                    .and_then(|x| i32::try_from(x).ok())
            };
            if let Some(v) = read_i32("vocab_size") {
                if v > 0 {
                    info.vocab_size = v as u32;
                }
            }
            if let Some(bos) = read_i32("bos_token_id") {
                info.bos_token_id = Some(bos);
            }
            if let Some(pad) = read_i32("pad_token_id") {
                info.pad_token_id = Some(pad);
            }
        }
    }

    let Some(tok_dir) = info.tokenizer_dir.as_deref().or(info.model_dir.as_deref()) else {
        return;
    };

    let mut model_eos: BTreeSet<i32> = info.eos_token_ids.iter().copied().collect();
    let mut gen_eos: BTreeSet<i32> = BTreeSet::new();
    let gen_cfg_path = {
        let p = tok_dir.join("generation_config.json");
        if p.is_file() {
            Some(p)
        } else {
            info.model_dir
                .as_deref()
                .map(|m| m.join("generation_config.json"))
                .filter(|p| p.is_file())
        }
    };
    if let Some(p) = gen_cfg_path {
        if let Some(j) = read_json_file(&p) {
            if let Some(eos) = j.get("eos_token_id") {
                collect_int_ids(eos, &mut model_eos);
                collect_int_ids(eos, &mut gen_eos);
            }
        }
    }
    info.eos_token_ids = model_eos.into_iter().collect();

    // Parse tokenizer.json + tokenizer_config.json to match HF `len(tokenizer)`, `bos_token_id`, `eos_token_id`.
    let mut token_to_id: HashMap<String, i32> = HashMap::new();
    let mut all_ids: BTreeSet<i32> = BTreeSet::new();

    if let Some(j) = read_json_file(&tok_dir.join("tokenizer.json")) {
        if let Some(vocab) = j.get("model").and_then(|m| m.get("vocab")) {
            if let Some(obj) = vocab.as_object() {
                for (tok, id_val) in obj {
                    if let Some(id) = id_val.as_i64().and_then(|x| i32::try_from(x).ok()) {
                        all_ids.insert(id);
                        token_to_id.insert(tok.clone(), id);
                    }
                }
            } else if let Some(arr) = vocab.as_array() {
                for (idx, el) in arr.iter().enumerate() {
                    let id = idx as i32;
                    all_ids.insert(id);
                    if let Some(s) = el.as_str() {
                        token_to_id.insert(s.to_string(), id);
                    } else if let Some(s) = el.as_array().and_then(|a| a.first()).and_then(Value::as_str) {
                        token_to_id.insert(s.to_string(), id);
                    }
                }
            }
        }
        if let Some(added) = j.get("added_tokens").and_then(Value::as_array) {
            for at in added {
                if let Some(id) = at.get("id").and_then(Value::as_i64).and_then(|x| i32::try_from(x).ok()) {
                    all_ids.insert(id);
                    if let Some(content) = at.get("content").and_then(Value::as_str) {
                        token_to_id.insert(content.to_string(), id);
                    }
                }
            }
        }
    }

    let mut tok_eos: BTreeSet<i32> = gen_eos;
    let mut parsed_tok_cfg = false;
    info.tokenizer_bos_token_id = None;

    if let Some(j) = read_json_file(&tok_dir.join("tokenizer_config.json")) {
        if let Some(obj) = j.as_object() {
            parsed_tok_cfg = true;
            if let Some(decoder) = obj.get("added_tokens_decoder").and_then(Value::as_object) {
                for (id_str, entry) in decoder {
                    if let Ok(id) = id_str.parse::<i32>() {
                        all_ids.insert(id);
                        if let Some(content) = entry.get("content").and_then(Value::as_str) {
                            token_to_id.entry(content.to_string()).or_insert(id);
                        }
                    }
                }
            }

            let mut bos_ids = BTreeSet::new();
            if let Some(v) = obj.get("bos_token_id") {
                collect_int_ids(v, &mut bos_ids);
            } else if let Some(v) = obj.get("bos_token") {
                resolve_token_field(v, &token_to_id, &mut bos_ids);
            }
            if let Some(&first_bos) = bos_ids.iter().next() {
                info.tokenizer_bos_token_id = Some(first_bos);
            }

            if let Some(v) = obj.get("eos_token_id") {
                collect_int_ids(v, &mut tok_eos);
            }
            if let Some(v) = obj.get("eos_token") {
                resolve_token_field(v, &token_to_id, &mut tok_eos);
            }
        }
    }

    if info.tokenizer_vocab_size == 0 && !all_ids.is_empty() {
        info.tokenizer_vocab_size = all_ids.len() as u32;
    }

    if !tok_eos.is_empty() {
        info.tokenizer_eos_token_ids = tok_eos.into_iter().collect();
    } else if !parsed_tok_cfg {
        info.tokenizer_eos_token_ids = info.eos_token_ids.clone();
    } else {
        info.tokenizer_eos_token_ids.clear();
    }

    // Canonical SHA-256 over sorted (filename, sha256_hex) pairs matching capabilities.py:53-63.
    const FINGERPRINT_FILES: [&str; 4] = [
        "chat_template.jinja",
        "chat_template.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ];
    let mut hashes: BTreeMap<&str, String> = BTreeMap::new();
    for name in FINGERPRINT_FILES {
        let p = tok_dir.join(name);
        if p.is_file() {
            if let Ok(hex) = sha256_file_hex(&p) {
                hashes.insert(name, hex);
            }
        }
    }
    if !hashes.is_empty() {
        let mut agg = Sha256::new();
        for (name, hex) in &hashes {
            agg.update(name.as_bytes());
            agg.update(&[0u8]);
            agg.update(hex.as_bytes());
            agg.update(b"\n");
        }
        info.tokenizer_files_sha256 = agg.finalize().to_vec();
    }
}

fn float_unsupported() -> pb::FloatParamDomain {
    pb::FloatParamDomain {
        kind: pb::ParamDomainKind::Unsupported as i32,
        ..Default::default()
    }
}

fn float_no_effect(val: f32) -> pb::FloatParamDomain {
    pb::FloatParamDomain {
        kind: pb::ParamDomainKind::NoEffectOnly as i32,
        values: vec![val],
        default_value: Some(val),
        ..Default::default()
    }
}

fn u32_unsupported() -> pb::Uint32ParamDomain {
    pb::Uint32ParamDomain {
        kind: pb::ParamDomainKind::Unsupported as i32,
        ..Default::default()
    }
}

fn u32_no_effect(val: u32) -> pb::Uint32ParamDomain {
    pb::Uint32ParamDomain {
        kind: pb::ParamDomainKind::NoEffectOnly as i32,
        values: vec![val],
        default_value: Some(val),
        ..Default::default()
    }
}

fn i32_unsupported() -> pb::Int32ParamDomain {
    pb::Int32ParamDomain {
        kind: pb::ParamDomainKind::Unsupported as i32,
        ..Default::default()
    }
}

/// Builds the full CAP-01..21 `Capabilities` snapshot truthfully reflecting `qwen3.6-single-engine`.
pub fn build_capabilities(info: &EngineStaticInfo) -> pb::Capabilities {
    let mut served_names = vec![info.served_model_name.clone()];
    if !info.model_id.is_empty() && info.model_id != info.served_model_name {
        served_names.push(info.model_id.clone());
    }

    let model = pb::ModelCapabilities {
        name: info.model_id.clone(),
        served_names,
        architecture: info.architecture.clone(),
        engine_name: ENGINE_NAME.to_string(),
        engine_build: info.engine_build.clone(),
        vocab_size: info.vocab_size,
        is_encoder_decoder: false,
        max_seq_len: info.max_seq_len,
        max_num_tokens: info.max_num_tokens,
        max_batch_size: info.max_batch_size,
        chunked_prefill: true,
        eos_token_ids: info.eos_token_ids.clone(),
        bos_token_id: info.bos_token_id,
        pad_token_id: info.pad_token_id,
        stream_interval: 1,
        reasoning_parser: info.reasoning_parser.clone(),
        tool_call_parser: info.tool_call_parser.clone(),
    };

    let tok_vocab = if info.tokenizer_vocab_size > 0 {
        info.tokenizer_vocab_size
    } else {
        info.vocab_size
    };
    let tok_eos = if !info.tokenizer_eos_token_ids.is_empty() || !info.tokenizer_files_sha256.is_empty() {
        info.tokenizer_eos_token_ids.clone()
    } else {
        info.eos_token_ids.clone()
    };
    let tokenizer = pb::TokenizerFingerprint {
        vocab_size: tok_vocab,
        eos_token_ids: tok_eos,
        bos_token_id: info.tokenizer_bos_token_id,
        files_sha256: info.tokenizer_files_sha256.clone(),
    };

    // CAP-03 SamplingCapabilities:
    // q36 natively implements temperature, top_k, top_p, presence_penalty, repetition_penalty,
    // and bitwise batch-independent per-request seed (q36k/src/sample.rs:49-50).
    let sampling = pb::SamplingCapabilities {
        max_num_sequences: 1,
        temperature: Some(pb::FloatParamDomain {
            kind: pb::ParamDomainKind::Range as i32,
            min_value: Some(0.0),
            max_value: Some(f32::MAX),
            min_exclusive: false,
            max_exclusive: false,
            values: Vec::new(),
            default_value: Some(1.0),
        }),
        top_k: Some(pb::Uint32ParamDomain {
            kind: pb::ParamDomainKind::Range as i32,
            min_value: Some(0),
            max_value: Some(i32::MAX as u32),
            values: Vec::new(),
            default_value: Some(0),
        }),
        top_p: Some(pb::FloatParamDomain {
            kind: pb::ParamDomainKind::Range as i32,
            min_value: Some(0.0),
            max_value: Some(1.0),
            min_exclusive: true,
            max_exclusive: false,
            values: Vec::new(),
            default_value: Some(1.0),
        }),
        top_p_decay: Some(float_unsupported()),
        top_p_min: Some(float_unsupported()),
        top_p_reset_ids: Some(i32_unsupported()),
        min_p: Some(float_no_effect(0.0)),
        seed: Some(pb::Uint64ParamDomain {
            kind: pb::ParamDomainKind::Any as i32,
            ..Default::default()
        }),
        seed_scope: pb::SeedScope::PerRequest as i32,
        repetition_penalty: Some(pb::FloatParamDomain {
            kind: pb::ParamDomainKind::Range as i32,
            min_value: Some(0.0),
            max_value: Some(f32::MAX),
            min_exclusive: true,
            max_exclusive: false,
            values: Vec::new(),
            default_value: Some(1.0),
        }),
        presence_penalty: Some(pb::FloatParamDomain {
            kind: pb::ParamDomainKind::Range as i32,
            min_value: Some(-f32::MAX),
            max_value: Some(f32::MAX),
            min_exclusive: false,
            max_exclusive: false,
            values: Vec::new(),
            default_value: Some(0.0),
        }),
        frequency_penalty: Some(float_no_effect(0.0)),
        prompt_ignore_length: Some(u32_unsupported()),
        no_repeat_ngram_size: Some(u32_unsupported()),
        logit_bias: Some(pb::LogitBiasCapability {
            supported: false,
            max_entries: 0,
        }),
    };

    // CAP-04 BeamCapabilities (single-sequence sampling only)
    let beam = pb::BeamCapabilities {
        max_beam_width: 1,
        beam_width: Some(pb::Uint32ParamDomain {
            kind: pb::ParamDomainKind::Values as i32,
            values: vec![1],
            default_value: Some(1),
            ..Default::default()
        }),
        width_array: false,
        length_penalty: Some(float_unsupported()),
        early_stopping: Some(i32_unsupported()),
        diversity_rate: Some(float_unsupported()),
    };

    // CAP-05 StopCapabilities
    let stop = pb::StopCapabilities {
        min_tokens: Some(u32_no_effect(0)),
        max_sequences: MAX_STOP_SEQUENCES,
        max_sequence_len: MAX_STOP_SEQUENCE_LEN,
        bad_sequences: false,
        max_bad_sequences: 0,
        max_bad_sequence_len: 0,
    };

    // CAP-06 LogprobsCapabilities (leave max_top_k unset: None = generation logprobs unsupported)
    let logprobs = pb::LogprobsCapabilities {
        max_top_k: None,
        rank: false,
        prompt: Some(pb::PromptLogprobsCapability {
            supported: false,
            max_top_k: 0,
            cached_prefix: pb::PromptLogprobsCachedPrefixPolicy::PromptLogprobsCachedPrefixUnspecified as i32,
        }),
        modes: Vec::new(),
    };

    // CAP-08 MetricsCapabilities
    let metrics = pb::MetricsCapabilities {
        perf: true,
        time_breakdown: false,
        decoding_stats: true,
        forced_perf: false,
        iteration_stats: true,
        iteration_stats_max: ITERATION_STATS_MAX as u32,
        request_stats: false,
    };

    // CAP-14 KvCapabilities
    let kv = pb::KvCapabilities {
        tokens_per_block: info.tokens_per_block,
        total_blocks: info.total_blocks,
        host_blocks: info.host_blocks,
        block_reuse: true,
        hash_algo: "q36_fmix128".to_string(),
        events: Some(pb::KvEventsCapability {
            mode: pb::KvEventsMode::None as i32,
            buffer_max: 0,
            sources: Vec::new(),
        }),
        cache_salt: false,
        retention: false,
        hints: Some(pb::KvHintsCapability::default()),
    };

    // CAP-15 DisaggCapabilities (aggregated only)
    let disagg = pb::DisaggCapabilities {
        instance_id: info.instance_id.clone(),
        phases: vec![pb::Phase::Aggregated as i32],
        supports_release: false,
        max_beam_width: 1,
        max_num_sequences: 1,
        integrity: Some(pb::IntegrityCapability {
            scheme: pb::IntegrityScheme::None as i32,
            key_ids: Vec::new(),
        }),
        ..Default::default()
    };

    // CAP-16 ParallelCapabilities (strictly single-GPU per process)
    let parallel = pb::ParallelCapabilities {
        tp: 1,
        pp: 1,
        cp: 1,
        ep: 1,
        attention_dp_size: 1,
        attention_dp_enabled: false,
    };

    // CAP-21 SpeculativeCapabilities
    let spec = if info.num_spec > 0 {
        pb::SpeculativeCapabilities {
            mode: pb::SpeculativeMode::OneModel as i32,
            max_draft_len: info.num_spec,
        }
    } else {
        pb::SpeculativeCapabilities {
            mode: pb::SpeculativeMode::None as i32,
            max_draft_len: 0,
        }
    };

    pb::Capabilities {
        model: Some(model),
        tokenizer: Some(tokenizer),
        sampling: Some(sampling),
        beam: Some(beam),
        stop: Some(stop),
        logprobs: Some(logprobs),
        outputs: Some(pb::OutputTensorCapabilities::default()),
        metrics: Some(metrics),
        proc: Some(pb::ProcessorCapabilities::default()),
        guided: Some(pb::GuidedDecodingCapabilities::default()),
        lora: Some(pb::LoraCapabilities::default()),
        mm: Some(pb::MultimodalCapabilities::default()),
        sched: Some(pb::SchedulingCapabilities::default()),
        kv: Some(kv),
        disagg: Some(disagg),
        parallel: Some(parallel),
        tensor: Some(pb::TensorCapabilities::default()),
        trace: Some(pb::TraceCapabilities::default()),
        admin: Some(pb::AdminCapabilities::default()),
        ext: Some(pb::ExtensionCapabilities::default()),
        spec: Some(spec),
    }
}

pub fn default_session_limits() -> pb::SessionLimits {
    pb::SessionLimits {
        max_rows_per_frame: 1024,
        max_frame_bytes: 16 * 1024 * 1024,
        max_inflight_requests: 4096,
        max_submit_batch: 512,
        max_submit_bytes: 32 * 1024 * 1024,
        max_request_bytes: 8 * 1024 * 1024,
        max_inline_tensor_bytes: 0,
        progress_interval_frames: 16,
        merge_unconsumed_frames: 8,
        merge_unconsumed_bytes: 4 * 1024 * 1024,
        session_soft_unconsumed_bytes: 32 * 1024 * 1024,
        session_hard_unconsumed_bytes: 64 * 1024 * 1024,
        session_stall_timeout_ms: 30_000,
        session_blob_quota_bytes: 0,
        progress_interval_ms: 1000,
    }
}
