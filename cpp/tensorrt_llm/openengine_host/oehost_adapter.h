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

/*
 * oehost_adapter.h: C ABI v1 between the OpenEngine engine host core and an engine adapter.
 *
 * The core (trtllm-openengine-host and its library) serves OpenEngine over gRPC: streams, dispatch, formatting,
 * coalescing, watchdog, Control. An adapter connects one engine: it turns requests into engine requests, turns
 * engine results into the event batches below, and answers the engine-specific Control calls. An adapter is a
 * shared object that exports exactly one symbol, oeh_adapter_create, and is loaded with
 * dlopen(path, RTLD_NOW | RTLD_LOCAL). This header is the normative definition; oehost_adapter.hpp is a C++
 * convenience layer over it.
 *
 * Rules (both sides):
 *   - Memory: whoever allocates frees. Event batches and every oeh_bytes argument are borrowed for the duration of
 *     the call. Bytes an adapter returns through an out parameter stay valid until the adapter's release() is called
 *     with them (stats) or until the next call of the same function on the same thread (error texts).
 *   - No exception, panic or longjmp crosses the boundary in either direction.
 *   - Versioning: abi_major must match exactly. A minor version only appends fields at the end of a struct; every
 *     struct starts with struct_size, and a reader treats fields beyond struct_size as absent (NULL / 0).
 *   - Threads: the adapter starts its own threads and may call the sink from any of them. Except start, stop and
 *     destroy, adapter functions may be called concurrently.
 *   - Blocking: prepare, submit, discard and cancel run on gRPC callback threads or dispatch threads and must not
 *     block (submit only queues). control must not block either: it completes through its callback.
 */

#ifndef OEHOST_ADAPTER_H
#define OEHOST_ADAPTER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

#define OEH_ABI_MAJOR 1
#define OEH_ABI_MINOR 0

    /* A byte range. Borrowed: valid only for the duration of the call that passes it, unless stated otherwise. */
    typedef struct oeh_bytes
    {
        uint8_t const* data;
        size_t len;
    } oeh_bytes;

    /* ---------- Result direction: column-wise event batches ---------- */

    /* What an event finishes, as the client sees it in GenerationFinished / EngineError. */
    enum
    {
        OEH_FINISH_NONE = 0,
        OEH_FINISH_STOP = 1,      /* FINISH_REASON_STOP; stop_kind / stop_token give the StopMatch */
        OEH_FINISH_LENGTH = 2,    /* FINISH_REASON_LENGTH */
        OEH_FINISH_CANCELLED = 3, /* FINISH_REASON_CANCELLED */
        OEH_FINISH_TIMEOUT = 4,   /* FINISH_REASON_CANCELLED with message "generation timed out" */
        OEH_FINISH_ERROR = 5      /* EngineError from the event's error entry; always terminal */
        /* 6 is reserved for PREFILL_READY (disaggregated serving), not defined in v1 */
    };

    enum
    {
        OEH_STOP_NONE = 0, /* no StopMatch */
        OEH_STOP_EOS = 1,  /* StopMatch.eos_token_id = stop_token */
        OEH_STOP_TOKEN = 2 /* StopMatch.stop_token_id = stop_token */
    };

    /* err_flags bits. */
    enum
    {
        OEH_ERR_RETRYABLE = 1u,    /* EngineError.retryable */
        OEH_ERR_ENGINE_FATAL = 2u, /* the engine is unusable after this error (informational in v1) */
        OEH_ERR_HOST_DECODE = 4u   /* the adapter could not interpret the engine's result (counted as decode_errors) */
    };

    /* event_flags bits. */
    enum
    {
        OEH_EVENT_TERMINAL = 1u /* the engine request is over: the stream ends after this event */
    };

    /*
     * One call of on_events: every event decoded from one engine frame (or step). Events of several handles may be
     * mixed; the events of one handle are in order. Columns are arrays of n_events (per event), n_tokens (per token) or
     * n_errors (per error) entries.
     *
     * Per stream the core emits, for each event in order: a TokenOutput with the event's tokens (when token_cnt > 0),
     * then a GenerationFinished (the first time an event has finish other than NONE and ERROR), then ends the stream if
     * the event is terminal. An ERROR event emits an EngineError instead, ends the stream and cancels the engine
     * request.
     */
    typedef struct oeh_event_batch
    {
        uint32_t struct_size;
        uint32_t n_events;
        uint64_t const* handle;        /* [n_events] the core's handle of the request (oeh_adapter.prepare) */
        uint32_t const* token_off;     /* [n_events] index of the event's first token in tokens */
        uint32_t const* token_cnt;     /* [n_events] new tokens the client sees with this event (after stop trimming) */
        uint8_t const* finish;         /* [n_events] OEH_FINISH_* */
        uint8_t const* stop_kind;      /* [n_events] OEH_STOP_*; read when finish == OEH_FINISH_STOP */
        int64_t const* stop_token;     /* [n_events] the matched eos or stop token id */
        uint32_t const* cached_tokens; /* [n_events] cached prompt tokens as of this event (the last event's value is
                                          the request's usage.cached_prompt_tokens, which the core always sets, 0
                                          included); may be NULL (0) */
        uint32_t n_tokens;
        int32_t const* tokens;         /* [n_tokens] */
        float const* logprob;          /* [n_tokens] TokenInfo.logprob; may be NULL (no token has one). A NaN entry:
                                          this token has no logprob (TokenInfo.logprob is not set) */
        uint32_t const* cand_off;      /* [n_tokens] index of the token's first candidate; NULL when no candidates
                                          (also valid with a non-NULL logprob: top_n = 0) */
        uint8_t const* cand_cnt;       /* [n_tokens] TokenInfo.candidates count; NULL when no candidates */
        int32_t const* cand_token;     /* candidate token ids */
        float const* cand_logprob;     /* candidate logprobs */
        uint32_t n_errors;
        uint32_t const* err_event;     /* [n_errors] index of the OEH_FINISH_ERROR event the entry belongs to */
        uint32_t const* err_code;      /* [n_errors] openengine.v1.ErrorCode */
        uint8_t const* err_flags;      /* [n_errors] OEH_ERR_* */
        oeh_bytes const* err_message;  /* [n_errors] UTF-8 */
        uint8_t const* event_flags;    /* [n_events] OEH_EVENT_*; NULL: an event is terminal when finish != NONE */
        uint32_t const* completion_tokens; /* [n_events] the request's usage.completion_tokens as of this event; NULL:
                                              the core counts the tokens it emitted */
        uint32_t n_dropped;                /* engine results of this frame the adapter could not route to any handle */
    } oeh_event_batch;

    /* ---------- Callbacks the core gives the adapter in start() ---------- */

    typedef struct oeh_sink
    {
        uint32_t struct_size;
        void* ctx;
        /* One frame or step of results. May block while the core's dispatch queues are full (backpressure); the adapter
           must not hold a lock that cancel() needs while it calls this (the core may call cancel() from inside). */
        void (*on_events)(void* ctx, oeh_event_batch const* batch);
        /* The engine is gone. At most once; no on_events after it. Every stream ends with an INTERNAL error event. */
        void (*on_engine_dead)(void* ctx, oeh_bytes reason);
        /* The engine side can (1) or cannot (0) take requests now; part of the host's health. Serving until called. */
        void (*on_health)(void* ctx, int serving);
        /* What the engine side depends on is gone (e.g. its launcher): the host stops serving, drains and exits with
           exit_code. message is the Health text ("not ready" reason); reason is a short token for logs. At most once.
         */
        void (*on_gone)(void* ctx, oeh_bytes reason, oeh_bytes message, int exit_code);
    } oeh_sink;

    /* Completion of host->call_unary and of adapter->control: status_code is a gRPC status code (0 OK); reply is the
       serialized response message when OK. Both byte ranges are borrowed for the duration of the callback. */
    typedef void (*oeh_call_done)(void* done_ctx, int status_code, oeh_bytes reply, oeh_bytes error_message);

    /* Log levels of oeh_host.log. */
    enum
    {
        OEH_LOG_ERROR = 0,
        OEH_LOG_WARNING = 1,
        OEH_LOG_INFO = 2,
        OEH_LOG_DEBUG = 3
    };

    /* Diagnostic injection sites of oeh_host.inject_point. TLLM_D1_INJECT (and the host's --inject-file) name them
       hs / hd / hr / sd / rq / ev / gr, each with a busy (thread CPU) or sleep (wall clock) delay. */
    enum
    {
        OEH_INJECT_HS = 0, /* before a GenerateResponse write is started (core) */
        OEH_INJECT_HD = 1, /* after an engine result is decoded, before it is handed to on_events (adapter) */
        OEH_INJECT_HR = 2, /* before a request is prepared (core) */
        OEH_INJECT_SD = 3, /* per request on the adapter's send path (TRT-LLM adapter: d1-ipc-send) */
        OEH_INJECT_RQ = 4, /* before a prepared request is submitted to the adapter (core) */
        OEH_INJECT_EV = 5, /* per on_events call, before the core dispatches the batch (core) */
        OEH_INJECT_GR = 6  /* per engine response on the glm adapter's receive thread */
    };

    /* Services of the host, given to oeh_adapter_create; valid for the adapter's whole life. */
    typedef struct oeh_host
    {
        uint32_t struct_size;
        void* ctx;
        /* One log line. fields: repeated (u32 little-endian key length, key, u32 little-endian value length, value). */
        void (*log)(void* ctx, int level, oeh_bytes event, oeh_bytes fields);
        /* Call on a thread the adapter started, from that thread: names it (at most 15 bytes are kept) and lists it in
           the host's thread table (meta.json, per-thread CPU of the self-report). */
        void (*register_thread)(void* ctx, char const* name);
        /* Diagnostic injection point OEH_INJECT_*; a no-op unless the host was started with that site injected. */
        void (*inject_point)(void* ctx, int site);
        /* CLOCK_MONOTONIC in nanoseconds. */
        int64_t (*now_ns)(void* ctx);
        /* A unary gRPC call through the host's gRPC library, so that the adapter does not link gRPC: target is
           "HOST:PORT" (insecure channel, reused per target), method the full name ("/package.Service/Method"), request
           the serialized message. done is called exactly once, on any thread, possibly before this returns. Returns an
           id for cancel_call (never 0). deadline_unix_ns <= 0: no deadline. */
        uint64_t (*call_unary)(void* ctx, char const* target, char const* method, oeh_bytes request,
            int64_t deadline_unix_ns, oeh_call_done done, void* done_ctx);
        /* Cancels a call of call_unary (its done then reports CANCELLED); a no-op once it has completed. */
        void (*cancel_call)(void* ctx, uint64_t call_id);
    } oeh_host;

/* Control methods of oeh_adapter.control: the openengine.v1.Control method name; request and reply are the
   serialized request and response messages of that method. A GetServerInfo / GetModelInfo reply is the adapter's
   declaration; the core publishes it narrowed to what the core itself can deliver (the intersection: at most one
   output sequence, no prompt logprobs, at most 255 candidates per token and no ALL candidate mode, no LoRA and no
   capacity.max_loras, no kv_connector remote prefill or abort cleanup) and otherwise unchanged. Engine-specific
   limits are the adapter's to apply. */
#define OEH_CONTROL_GET_SERVER_INFO "GetServerInfo"
#define OEH_CONTROL_GET_MODEL_INFO "GetModelInfo"
#define OEH_CONTROL_GET_LOAD "GetLoad"
#define OEH_CONTROL_HEALTH "Health"
#define OEH_CONTROL_GET_KV_EVENT_SOURCES "GetKvEventSources"

    /* Kinds of oeh_adapter.stats. */
    enum
    {
        OEH_STATS_SAMPLE = 0, /* the adapter's part of a self-report line (diag.jsonl), merged into the host's object */
        OEH_STATS_META = 1    /* the adapter's part of meta.json, merged into the host's object at startup. Keys the
                                 core reads: "generate_enabled" (bool, default true: false serves Generate as
                                 UNIMPLEMENTED without calling prepare), "probe_token_id" (integer, default 1: the
                                 prompt token of the Health inference probe), "probe_model" (string: the probe's
                                 GenerateRequest.model when Health names none), "engine_dead_code" (integer gRPC
                                 code 1..16, default 13 INTERNAL: the status of a Generate refused because the engine
                                 is dead) */
    };

    /* ---------- Functions the adapter implements ---------- */

    typedef struct oeh_adapter
    {
        uint32_t struct_size;
        uint32_t abi_major;
        uint32_t abi_minor;
        char const* name; /* e.g. "trtllm-pickle-ipc", "glm", "null" */
        char const* version;
        void* self;
        /* Connects to the engine; returns once the engine takes requests. 0 on success, otherwise the exit status the
           host process should end with; *err then holds the reason. Called once, before the host listens. */
        int (*start)(void* self, oeh_sink const* sink, oeh_bytes* err);
        /* The host listens on port and reports SERVING. 0 on success; otherwise the host stops (exit status 4). */
        int (*on_serving)(void* self, uint32_t port, oeh_bytes* err);
        /* Validates and maps one GenerateRequest (serialized) for the engine. handle is the request's handle (unique in
           the process, never reused). metadata: the call's gRPC metadata in arrival order, encoded as repeated (u32
           little-endian key length, key, u32 little-endian value length, value). On success returns 0 and sets
           *prompt_tokens and *prepared; otherwise returns the gRPC status code for the client and sets *err.
           Read-only, thread-safe. */
        int (*prepare)(void* self, uint64_t handle, oeh_bytes generate_request, oeh_bytes metadata,
            uint32_t* prompt_tokens, void** prepared, oeh_bytes* err);
        /* Queues a prepared request; takes ownership of prepared. 0 on success; otherwise the request never ran and
           the return value is the gRPC status code the client gets (1..16; anything else: INTERNAL), with the message
           "failed to submit the request to the engine". */
        int (*submit)(void* self, uint64_t handle, void* prepared);
        /* Frees a prepared request the host decided not to submit. */
        void (*discard)(void* self, void* prepared);
        /* Asks the engine to stop handle. Asynchronous and idempotent: the engine still ends the request with a
           terminal event (usually CANCELLED). May be called from inside on_events. 0 when the cancellation was handed
           to the engine. */
        int (*cancel)(void* self, uint64_t handle);
        /* One Control call (OEH_CONTROL_*). Returns 0 when the adapter handles it (done is then called exactly once, on
           any thread, possibly before this returns), non-zero when it does not (the host answers by itself).
           deadline_unix_ns <= 0: the client set no deadline. */
        int (*control)(void* self, char const* method, oeh_bytes request, int64_t deadline_unix_ns, oeh_call_done done,
            void* done_ctx);
        /* JSON object of kind OEH_STATS_*, returned in *json until release(); non-zero: none. */
        int (*stats)(void* self, int kind, oeh_bytes* json);
        void (*release)(void* self, oeh_bytes bytes);
        /* Shutdown has begun and the streams are drained: stop engine-side supervision and finish pending control
           calls. The data plane keeps working until stop(). */
        void (*quiesce)(void* self);
        /* Stops the adapter's threads; no callback into the host after it returns. */
        void (*stop)(void* self);
        void (*destroy)(void* self);
    } oeh_adapter;

    /* The only symbol an adapter exports. config is the adapter's own configuration (JSON text, an object). Returns
       NULL on failure, with *err pointing to static storage of the adapter.
       config holds the keys the host fills in ("parent_pid", "log_level", "inject", "segtime", "git_sha",
       "startup_fields", and "template" and "launcher_endpoint" when given on the command line), then the host's
       --adapter-config object, which replaces them key by key. An adapter accepts these keys whether or not it
       uses them, does not require the two optional ones, and gives no other meaning to these names; it may reject
       any other key it does not know. */
    typedef oeh_adapter const* (*oeh_adapter_create_fn)(
        uint32_t abi_major, oeh_bytes config, oeh_host const* host, oeh_bytes* err);

#define OEH_ADAPTER_CREATE_SYMBOL "oeh_adapter_create"

#if defined(__GNUC__)
#define OEH_ADAPTER_EXPORT __attribute__((visibility("default")))
#else
#define OEH_ADAPTER_EXPORT
#endif

    OEH_ADAPTER_EXPORT oeh_adapter const* oeh_adapter_create(
        uint32_t abi_major, oeh_bytes config, oeh_host const* host, oeh_bytes* err);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OEHOST_ADAPTER_H */
