# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Python front end reading coalesced TokenOutput messages of the C++ OpenEngine host.

While a stream has a write in flight, trtllm-openengine-host folds adjacent token
events of one request and one output_index into one TokenOutput (at most
--coalesce-max-tokens tokens; finished, error and prompt events are never
folded). These CPU tests check that the front end gives the same request output
for a stream sent token by token and for every coalesced form of it:

- GenerateStream (stream contract checks) -> EngineEventStream (TokenDelta /
  OutputFinished) -> OpenEngineResponseAssembler + StepJoiner (the facade path);
- the reference OpenEngineRequestOutput of adapter.py on the same streams;
- the per-token timing of OpenEngineRequestMetrics (token count only).

coalesce() below is the host's merge rule.
"""

from __future__ import annotations

import asyncio
import random

import grpc
import pytest
from tokenizers import Regex, Tokenizer
from tokenizers.decoders import ByteFallback, Fuse, Sequence
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from transformers import PreTrainedTokenizerFast

from tensorrt_llm.grpc.openengine.bindings import generation_pb2 as g
from tensorrt_llm.grpc.openengine_client import OpenEngineProtocolError
from tensorrt_llm.grpc.openengine_client.stream import GenerateStream
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.openengine_poc import contracts, response
from tensorrt_llm.serve.openengine_poc.adapter import OpenEngineRequestOutput
from tensorrt_llm.serve.openengine_poc.engine_client import TokenDelta
from tensorrt_llm.serve.openengine_poc.engine_client_impl import EngineEventStream
from tensorrt_llm.serve.openengine_poc.metrics import OpenEngineRequestMetrics
from tensorrt_llm.tokenizer import TransformersTokenizer

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

_VOCAB = {
    "<0xC2>": 0, "<0xBB>": 1, "He": 2, "llo": 3, "</": 4, "ans": 5, ">": 6, " world": 7,
    "a": 8, "b": 9, "c": 10, "<unk>": 11, "</s>": 12, "\n": 13, "c.": 14,
}  # fmt: skip
C2, BB, HE, LLO, CLOSE, ANS, GT, WORLD, A, B, C, UNK, EOS, NL, C_DOT = range(15)


def _word_level(*, split: bool) -> TransformersTokenizer:
    backend = Tokenizer(WordLevel(_VOCAB, unk_token="<unk>"))
    backend.decoder = Sequence([ByteFallback(), Fuse()])
    backend.add_special_tokens(["</s>"])
    if split:
        backend.pre_tokenizer = Split(
            Regex(r"</|ans|>|He|llo| world|c\.|a|b|c|\n"), behavior="isolated"
        )
    return TransformersTokenizer(
        PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="</s>")
    )


@pytest.fixture(scope="module")
def tok() -> TransformersTokenizer:
    """Pieces decode by concatenation; a multi-piece stop string matches in the text only."""
    return _word_level(split=False)


@pytest.fixture(scope="module")
def split_tok() -> TransformersTokenizer:
    """Same vocabulary, encoding piece by piece: ``</ans>`` is ``</`` ``ans`` ``>`` (token-id match)."""
    return _word_level(split=True)


# -- scripted engine messages ---------------------------------------------------------------------


def token_msg(ids, index=0, *, logprobs=False, text=""):
    r = g.GenerateResponse(request_id="r1")
    r.token.output_index = index
    r.token.text = text
    for i, t in enumerate(ids):
        info = r.token.tokens.add(token_id=t)
        if logprobs:
            info.logprob = -0.1 * (t + 1)
            info.rank = 1
            for c in range(3):
                info.candidates.add(token_id=(t + c) % 15, logprob=-0.1 * (t + 1) - c, rank=c + 1)
    return r


def finished_msg(index=0, reason=g.FINISH_REASON_LENGTH, *, usage=None, stop_token=None, eos=None):
    r = g.GenerateResponse(request_id="r1")
    r.finished.output_index = index
    r.finished.reason = reason
    if stop_token is not None:
        r.finished.stop_match.stop_token_id = stop_token
    elif eos is not None:
        r.finished.stop_match.eos_token_id = eos
    if usage is not None:
        prompt, completion, cached = usage
        r.usage.prompt_tokens = prompt
        r.usage.completion_tokens = completion
        r.usage.total_tokens = prompt + completion
        r.usage.cached_prompt_tokens = cached
    return r


def per_token(ids, index=0, **kw):
    return [token_msg([t], index, **kw) for t in ids]


def coalesce(msgs, cap, rng=None, p=1.0):
    """Reference merge rule; with rng, each eligible merge happens with probability p (variable backlog)."""
    out: list[g.GenerateResponse] = []
    for m in msgs:
        last = out[-1] if out else None
        if (
            last is not None
            and m.WhichOneof("event") == "token"
            and last.WhichOneof("event") == "token"
            and last.token.output_index == m.token.output_index
            and not last.HasField("usage")
            and not m.HasField("usage")
            and len(last.token.tokens) + len(m.token.tokens) <= cap
            and (rng is None or rng.random() < p)
        ):
            last.token.tokens.extend(m.token.tokens)
            last.token.text += m.token.text
            continue
        c = g.GenerateResponse()
        c.CopyFrom(m)
        out.append(c)
    return out


def expand(msgs):
    """Inverse of coalesce for token events: one message per TokenInfo (text goes on the first)."""
    out = []
    for m in msgs:
        if m.WhichOneof("event") != "token":
            out.append(m)
            continue
        for i, info in enumerate(m.token.tokens):
            r = g.GenerateResponse(request_id=m.request_id)
            r.token.output_index = m.token.output_index
            r.token.text = m.token.text if i == 0 else ""
            r.token.tokens.add().CopyFrom(info)
            out.append(r)
    return out


# -- fake gRPC call under the real GenerateStream ------------------------------------------------


class FakeCall:
    """A UnaryStreamCall stand-in: read() returns the scripted messages, then EOF; cancel() ends reads."""

    def __init__(self, msgs):
        self._msgs = list(msgs)
        self._i = 0
        self.cancelled = False
        self.reads = 0

    async def read(self):
        await asyncio.sleep(0)
        if self.cancelled:
            raise asyncio.CancelledError  # what a cancelled grpc.aio read does
        if self._i < len(self._msgs):
            self._i += 1
            self.reads += 1
            return self._msgs[self._i - 1]
        return grpc.aio.EOF

    def cancel(self):
        self.cancelled = True
        return True


class FakeStub:
    def __init__(self, msgs):
        self.call = FakeCall(msgs)

    def Generate(self, request, timeout=None, metadata=None):  # noqa: N802 (gRPC stub name)
        return self.call


def make_request(n=1, max_tokens=None):
    req = g.GenerateRequest(request_id="r1")
    req.token_ids.ids.extend([1, 2, 3, 4])
    if n > 1:
        req.sampling.num_sequences = n
    if max_tokens is not None:
        req.stopping.max_tokens = max_tokens
    return req


def run_events(msgs, *, n=1, logprobs=False, cancel_after_messages=None):
    """GenerateStream -> EngineEventStream; returns (events, stream). Optionally cancels after k messages."""

    async def run():
        stub = FakeStub(msgs)
        stream = GenerateStream(stub, make_request(n), timeout=None, target="fake")
        events_stream = EngineEventStream(stream, endpoint="fake", logprobs=logprobs)
        events = []
        async for ev in events_stream:
            events.append(ev)
            if cancel_after_messages is not None and stub.call.reads >= cancel_after_messages:
                events_stream.cancel()
        return events, stream

    return asyncio.run(run())


def _lp(entry):
    if isinstance(entry, dict):
        return tuple(sorted((k, v.logprob, v.rank) for k, v in entry.items()))
    return entry


def snapshot(outputs, cached_tokens):
    return (
        tuple(
            (
                o.text,
                tuple(o.token_ids),
                tuple(_lp(e) for e in o.logprobs),
                o.finish_reason,
                o.stop_reason,
            )
            for o in outputs
        ),
        cached_tokens,
    )


def assemble(events, sp, tokenizer, *, n=1, engine_stop_texts=False, max_tokens=None, cancel=False):
    """The facade path: assembler + StepJoiner. Returns (snapshot, streamed text per output, steps)."""
    asm = response.create_response_assembler(
        sampling_params=sp, tokenizer=tokenizer, num_outputs=n, engine_stop_texts=engine_stop_texts
    )
    joiner = contracts.StepJoiner(asm, [max_tokens] * n)
    streamed = [""] * n
    steps = 0

    def take():
        nonlocal steps
        steps += 1
        for i, o in enumerate(asm.outputs):
            streamed[i] += o.text_diff

    for ev in events:
        if joiner.apply(ev):
            take()
        if asm.finished:
            break
    if not asm.finished and cancel:
        asm.finish_cancelled()
        joiner.release()
        take()
    elif joiner.release():
        take()
    return snapshot(asm.outputs, asm.cached_tokens), streamed, steps


def adapter_output(msgs, tokenizer, sp, *, n=1):
    """adapter.OpenEngineRequestOutput (the reference reader) over the same messages."""
    from tensorrt_llm.serve.detokenize import IncrementalDetokenizer

    async def run():
        stream = GenerateStream(FakeStub(msgs), make_request(n), timeout=None, target="fake")
        detoks = [
            IncrementalDetokenizer(
                tokenizer,
                stop=sp.stop,
                include_stop_str_in_output=bool(sp.include_stop_str_in_output),
            )
            for _ in range(n)
        ]
        out = OpenEngineRequestOutput(stream, [1, 2, 3, 4], detoks)
        await out.aresult()
        return out

    out = asyncio.run(run())
    return snapshot(out.outputs, out.cached_tokens)


def metrics_token_counts(events, n=1):
    m = OpenEngineRequestMetrics("r1", 0.0, steady_offset=0.0)
    for i, ev in enumerate(events):
        m.on_event(ev, float(i))
    return tuple(len(m._output(i).token_times) for i in range(n))


def variants(msgs, seeds=6):
    """Coalesced forms: maximal merge at caps 2/3/8/64, plus random partial merges (variable backlog)."""
    out = [("cap%d" % cap, coalesce(msgs, cap)) for cap in (2, 3, 8, 64)]
    for s in range(seeds):
        rng = random.Random(s)
        out.append(("rand%d" % s, coalesce(msgs, rng.choice((2, 4, 16, 64)), rng=rng, p=0.6)))
    return out


# -- checks ---------------------------------------------------------------------------------------


def _token_ids_by_output(events, n=1):
    ids = [[] for _ in range(n)]
    for ev in events:
        if isinstance(ev, TokenDelta):
            ids[ev.output_index].extend(ev.token_ids)
    return ids


def check_equivalent(
    msgs,
    tokenizer,
    sp,
    *,
    n=1,
    logprobs=False,
    engine_stop_texts=False,
    max_tokens=None,
    adapter=True,
):
    """Every coalesced form of msgs gives the token-by-token result; returns (forms checked, snapshot)."""
    base_events, _ = run_events(msgs, n=n, logprobs=logprobs)
    base, base_streamed, base_steps = assemble(
        base_events, sp, tokenizer, n=n, engine_stop_texts=engine_stop_texts, max_tokens=max_tokens
    )
    # The streamed text is never taken back: the diffs add up to the final text.
    assert base_streamed == [o[0] for o in base[0]]
    base_adapter = adapter_output(msgs, tokenizer, sp, n=n) if adapter else None
    checked = 0
    for name, merged in variants(msgs):
        assert expand(merged) == expand(msgs), name  # the merge only regroups TokenInfo entries
        for m in merged:
            assert m.WhichOneof("event") != "token" or not m.HasField("usage"), name
        events, _ = run_events(merged, n=n, logprobs=logprobs)
        assert _token_ids_by_output(events, n) == _token_ids_by_output(base_events, n), name
        got, streamed, steps = assemble(
            events, sp, tokenizer, n=n, engine_stop_texts=engine_stop_texts, max_tokens=max_tokens
        )
        assert got == base, name
        assert streamed == [o[0] for o in got[0]], name
        assert steps <= base_steps, name
        assert metrics_token_counts(events, n) == metrics_token_counts(base_events, n), name
        if adapter:
            assert adapter_output(merged, tokenizer, sp, n=n) == base_adapter, name
        checked += 1
    return checked, base


def _plain_stream(ids, *, logprobs=False, reason=g.FINISH_REASON_LENGTH, **fin):
    return per_token(ids, logprobs=logprobs) + [
        finished_msg(reason=reason, usage=(4, len(ids), 3), **fin)
    ]


IDS = [HE, LLO, WORLD, A, B, C, NL, HE, LLO, A, A, B, C, C, WORLD, NL, B, A]


def _assert_stopped_inside_one_message(base, stop, ids):
    """Non-vacuity: the serving side ended the output at `stop` before its last token.

    In the cap-64 form (one TokenOutput for the whole output) the stop then sits
    inside a merged message followed by tokens that must be dropped.
    """
    text, token_ids, _, finish_reason, stop_reason = base[0][0]
    assert finish_reason == "stop" and stop_reason == stop, base
    assert len(token_ids) < len(ids), base
    assert len(ids) <= 64


def test_plain_stream(tok):
    sp = SamplingParams(max_tokens=len(IDS))
    assert check_equivalent(_plain_stream(IDS), tok, sp)[0] == 10


def test_comparator_catches_a_bad_merge(tok):
    """Positive control: a merge that loses, reorders or misplaces a token is detected."""
    sp = SamplingParams(max_tokens=len(IDS))
    msgs = _plain_stream(IDS)
    base = assemble(run_events(msgs)[0], sp, tok)[0]
    dropped = coalesce(msgs, 4)
    del dropped[1].token.tokens[0]
    assert assemble(run_events(dropped)[0], sp, tok)[0] != base
    swapped = coalesce(msgs, 4)
    t0, t1 = swapped[0].token.tokens[0].token_id, swapped[0].token.tokens[1].token_id
    swapped[0].token.tokens[0].token_id, swapped[0].token.tokens[1].token_id = t1, t0
    assert assemble(run_events(swapped)[0], sp, tok)[0] != base
    # Folding the finished event (with its usage) into a token message breaks the stream contract.
    folded = coalesce(msgs, 64)
    folded[0].usage.CopyFrom(folded[-1].usage)
    with pytest.raises(OpenEngineProtocolError):
        run_events(folded)


def test_logprobs_stay_aligned(tok):
    sp = SamplingParams(max_tokens=len(IDS), logprobs=3)
    msgs = _plain_stream(IDS, logprobs=True)
    assert check_equivalent(msgs, tok, sp, logprobs=True, adapter=False)[0] == 10
    events, _ = run_events(coalesce(msgs, 64), logprobs=True)
    for ev in events:
        if isinstance(ev, TokenDelta):
            assert len(ev.logprobs) == len(ev.token_ids)
            assert [lp.token_id for lp in ev.logprobs] == list(ev.token_ids)


@pytest.mark.parametrize("include_stop", [False, True])
def test_stop_string_in_text_across_tokens(tok, include_stop):
    """'llo wor' spans LLO and WORLD and only matches in the text; tokens after it are dropped."""
    sp = SamplingParams(
        max_tokens=len(IDS), stop=["llo wor"], include_stop_str_in_output=include_stop
    )
    checked, base = check_equivalent(_plain_stream(IDS), tok, sp)
    assert checked == 10
    _assert_stopped_inside_one_message(base, "llo wor", IDS)


@pytest.mark.parametrize("include_stop", [False, True])
def test_stop_string_on_token_ids(split_tok, include_stop):
    """'</ans>' encodes to three ids; the assembler holds '</' 'ans' back until the match is decided."""
    ids = [A, B, CLOSE, ANS, C, CLOSE, ANS, GT, B, C, A]
    sp = SamplingParams(
        max_tokens=len(ids), stop=["</ans>"], include_stop_str_in_output=include_stop
    )
    checked, base = check_equivalent(_plain_stream(ids), split_tok, sp)
    assert checked == 10
    _assert_stopped_inside_one_message(base, "</ans>", ids)
    assert base[0][0][1] == (
        (A, B, CLOSE, ANS, C, CLOSE, ANS, GT) if include_stop else (A, B, CLOSE, ANS, C)
    )


def test_single_token_stop_before_min_tokens(split_tok):
    ids = [A, C_DOT, B, C, C_DOT, A, B]
    sp = SamplingParams(max_tokens=len(ids), stop=["c."], min_tokens=3)
    checked, base = check_equivalent(_plain_stream(ids), split_tok, sp)
    assert checked == 10
    _assert_stopped_inside_one_message(base, "c.", ids)


def test_engine_matched_stop_text(tok):
    """engine_stop_texts: the engine ends the output with stop_text; the text is cut at finish."""
    sp = SamplingParams(max_tokens=len(IDS), stop=["llo wor"])
    msgs = per_token(IDS[:6]) + [finished_msg(reason=g.FINISH_REASON_STOP, usage=(4, 6, 3))]
    msgs[-1].finished.stop_match.stop_text = "llo wor"
    checked, base = check_equivalent(msgs, tok, sp, engine_stop_texts=True, adapter=False)
    assert checked == 10
    assert base[0][0][3] == "stop" and base[0][0][4] == "llo wor" and "llo wor" not in base[0][0][0]


def test_eos_and_stop_token_finish(tok):
    sp = SamplingParams(max_tokens=32)
    assert (
        check_equivalent(_plain_stream(IDS[:9], reason=g.FINISH_REASON_STOP, eos=EOS), tok, sp)[0]
        == 10
    )
    assert (
        check_equivalent(
            _plain_stream(IDS[:9], reason=g.FINISH_REASON_STOP, stop_token=B), tok, sp
        )[0]
        == 10
    )


def test_max_tokens_step_is_held_until_finished(tok):
    """StepJoiner holds the step that reaches max_tokens until the finished event, merged or not."""
    sp = SamplingParams(max_tokens=8)
    msgs = _plain_stream(IDS[:8])
    assert check_equivalent(msgs, tok, sp, max_tokens=8)[0] == 10


@pytest.mark.parametrize("prefix", [1, 3, 4, 7])
def test_cancel_after_a_token_prefix(split_tok, prefix):
    """Cancelled after the same delivered prefix, the output is the same (held '</' 'ans' text included)."""
    ids = [A, B, CLOSE, ANS, C, A, B, C]
    sp = SamplingParams(max_tokens=32, stop=["</ans>"])
    msgs = per_token(ids)
    base = assemble(
        run_events(msgs[:prefix] + [finished_msg(usage=(4, 8, 3))])[0][:prefix],
        sp,
        split_tok,
        cancel=True,
    )[0]
    seen = 0
    for name, merged in variants(msgs):
        bounds, total = [], 0
        for i, m in enumerate(merged):
            total += len(m.token.tokens)
            if total == prefix:
                bounds.append(i + 1)
        if not bounds:
            continue  # the merged form has no message boundary at this prefix
        events = run_events(merged[: bounds[0]] + [finished_msg(usage=(4, 8, 3))])[0][: bounds[0]]
        assert assemble(events, sp, split_tok, cancel=True)[0] == base, name
        seen += 1
    assert seen >= 1


def test_cancel_through_the_stream():
    """The client cancels a merged stream mid-way: iteration ends quietly and the call is cancelled."""
    msgs = coalesce(_plain_stream(IDS), 4)
    events, stream = run_events(msgs, cancel_after_messages=2)
    assert len(events) == 2 and stream.cancelled and stream.done


def test_usage_only_on_the_final_response(tok):
    msgs = _plain_stream(IDS)
    for _, merged in variants(msgs):
        with_usage = [m for m in merged if m.HasField("usage")]
        assert len(with_usage) == 1 and with_usage[0] is merged[-1]
        assert merged[-1].WhichOneof("event") == "finished"
    snap = assemble(run_events(coalesce(msgs, 64))[0], SamplingParams(max_tokens=32), tok)[0]
    assert snap[1] == 3  # cached_tokens from the final usage


def test_two_outputs_interleaved(tok):
    """N = 2: only adjacent events of the same output_index merge; both outputs stay intact."""
    order = [0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1]
    seq = {0: iter([HE, LLO, WORLD, A, B, C, NL]), 1: iter([A, B, C, HE, LLO, WORLD, B])}
    msgs = [token_msg([next(seq[i])], i) for i in order]
    msgs += [finished_msg(0), token_msg([NL], 1), finished_msg(1, usage=(4, 15, 3))]
    # expand(merged) == expand(msgs) inside check_equivalent: no event moved to the other output.
    assert any(len(m.token.tokens) > 1 for m in coalesce(msgs, 64))
    assert check_equivalent(msgs, tok, SamplingParams(max_tokens=32), n=2)[0] == 10
