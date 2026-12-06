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

// Host-only C++ unit test for GLM-5.3-Flash pure C++ gRPC Callback server using MockG1Engine.

#include <grpcpp/client_context.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/generic/generic_stub.h>
#include <grpcpp/support/byte_buffer.h>

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define TEST_CHECK(cond)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            std::cerr << "TEST_CHECK failed at " << __FILE__ << ":" << __LINE__ << ": " << #cond << std::endl;         \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (0)

#include "engine/v1/control.pb.h"
#include "engine/v1/session.pb.h"
#include "grpc/health/v1/health.pb.h"
#include "mock/mock_g1_engine.h"
#include "server.h"

namespace
{

namespace sepb = trtllm::engine::v1;
namespace hpb = grpc::health::v1;

grpc::ByteBuffer to_buf(std::string const& s)
{
    grpc::Slice sl = s.empty() ? grpc::Slice() : grpc::Slice(s.data(), s.size());
    return grpc::ByteBuffer(&sl, 1);
}

std::string from_buf(grpc::ByteBuffer const& b)
{
    std::vector<grpc::Slice> slices;
    TEST_CHECK(b.Dump(&slices).ok());
    std::string out;
    for (auto const& s : slices)
        out.append(reinterpret_cast<char const*>(s.begin()), s.size());
    return out;
}

template <typename Req, typename Resp>
grpc::Status unary_call(std::shared_ptr<grpc::Channel> const& ch, std::string const& method, Req const& req, Resp* resp)
{
    grpc::GenericStub stub(ch);
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
    grpc::ByteBuffer req_buf = to_buf(req.SerializeAsString());
    grpc::ByteBuffer resp_buf;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    grpc::Status status;
    stub.UnaryCall(&ctx, method, grpc::StubOptions(), &req_buf, &resp_buf,
        [&](grpc::Status st)
        {
            std::lock_guard lk(mu);
            status = st;
            done = true;
            cv.notify_one();
        });
    std::unique_lock lk(mu);
    TEST_CHECK(cv.wait_for(lk, std::chrono::seconds(15), [&] { return done; }));
    if (status.ok())
    {
        TEST_CHECK(resp->ParseFromString(from_buf(resp_buf)));
    }
    return status;
}

void cq_next_ok(grpc::CompletionQueue& cq, bool expect_ok = true)
{
    void* tag = nullptr;
    bool ok = false;
    auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(10);
    auto ns = cq.AsyncNext(&tag, &ok, deadline);
    TEST_CHECK(ns == grpc::CompletionQueue::GOT_EVENT);
    if (expect_ok)
    {
        TEST_CHECK(ok);
    }
}

} // namespace

int main()
{
    using namespace glm::serve_engine;

    nlohmann::json mcfg = {
        {"mock_step_ms", 1.0},
        {"mock_tokens_per_step", 2},
        {"mock_pattern", {10, 20, 30}},
        {"eos_token_ids", {154820}},
        {"max_seq_len", 256},
        {"max_batch_size", 64},
        {"max_num_tokens", 1024},
        {"tp_size", 1},
    };
    EngineStaticInfo info;
    info.model_id = "glm-5.3-flash-mock";
    info.served_model_name = "glm-5.3-flash-mock";
    info.instance_id = "glm-cpp-test-1";
    info.engine_build = glm::mock::kMockVersion;
    info.host_build = "glm5-serve-grpc-cpp";
    info.tokens_per_block = 32;
    info.supports_logprobs = false;

    auto mock_eng = std::make_unique<glm::MockG1Engine>(mcfg);
    auto port_impl = std::make_shared<DirectEnginePort<glm::MockG1Engine>>(std::move(mock_eng), info);

    GrpcServerOptions opts;
    opts.bind_address = "127.0.0.1:0";
    GlmServeEngineGrpcServer server(port_impl, opts);
    int port = server.start();
    TEST_CHECK(port > 0);

    auto ch = grpc::CreateChannel("127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials());

    // 1. Standard grpc.health.v1.Health/Check (P-1)
    {
        hpb::HealthCheckRequest hreq;
        hreq.set_service("readiness");
        hpb::HealthCheckResponse hresp;
        auto st = unary_call(ch, "/grpc.health.v1.Health/Check", hreq, &hresp);
        TEST_CHECK(st.ok());
        TEST_CHECK(hresp.status() == hpb::HealthCheckResponse::SERVING);
    }
    {
        hpb::HealthCheckRequest hreq;
        hreq.set_service("unknown_svc");
        hpb::HealthCheckResponse hresp;
        auto st = unary_call(ch, "/grpc.health.v1.Health/Check", hreq, &hresp);
        TEST_CHECK(st.error_code() == grpc::StatusCode::NOT_FOUND);
    }

    // 2. ControlService.GetInfo
    {
        sepb::GetInfoRequest req;
        sepb::GetInfoResponse resp;
        auto st = unary_call(ch, "/trtllm.engine.v1.ControlService/GetInfo", req, &resp);
        TEST_CHECK(st.ok());
        TEST_CHECK(resp.capabilities().model().engine_name() == "glm-5.3-flash");
        TEST_CHECK(resp.capabilities().model().max_seq_len() == 256);
        TEST_CHECK(!resp.capabilities().logprobs().has_max_top_k());
        TEST_CHECK(!resp.capabilities().admin().memory_report());
        TEST_CHECK(resp.server().host_build() == "glm5-serve-grpc-cpp");
    }

    // 2b. ControlService.Admin (including get_memory_report) returns UNIMPLEMENTED
    {
        sepb::AdminRequest req;
        req.mutable_get_memory_report();
        sepb::AdminResponse resp;
        auto st = unary_call(ch, "/trtllm.engine.v1.ControlService/Admin", req, &resp);
        TEST_CHECK(st.error_code() == grpc::StatusCode::UNIMPLEMENTED);
    }

    // 3. ControlService.Health (probe=true exercises real MockG1Engine 1-token path)
    {
        sepb::HealthRequest req;
        req.set_probe(true);
        sepb::HealthResponse resp;
        auto st = unary_call(ch, "/trtllm.engine.v1.ControlService/Health", req, &resp);
        TEST_CHECK(st.ok());
        TEST_CHECK(resp.state() == sepb::HEALTH_STATE_SERVING);
        bool found_probe = false;
        for (auto const& c : resp.checks())
        {
            if (c.name() == "inference_probe")
            {
                TEST_CHECK(c.ok());
                found_probe = true;
            }
        }
        TEST_CHECK(found_probe);
    }

    // 4. ControlService.GetLoad (P-2 sampled_at_unix_nanos > 0) & GetKvCapacity
    {
        sepb::GetLoadRequest req;
        sepb::LoadInfo resp;
        auto st = unary_call(ch, "/trtllm.engine.v1.ControlService/GetLoad", req, &resp);
        TEST_CHECK(st.ok());
        TEST_CHECK(resp.sampled_at_unix_nanos() > 0);
    }
    {
        sepb::GetKvCapacityRequest req;
        sepb::KvCapacityResponse resp;
        auto st = unary_call(ch, "/trtllm.engine.v1.ControlService/GetKvCapacity", req, &resp);
        TEST_CHECK(st.ok());
        TEST_CHECK(resp.tokens_per_block() == 32);
        TEST_CHECK(resp.max_blocks() > 0);
    }

    // 5. BlobService returns UNIMPLEMENTED
    {
        sepb::ReleaseBlobsRequest req;
        sepb::ReleaseBlobsResponse resp;
        auto st = unary_call(ch, "/trtllm.engine.v1.BlobService/ReleaseBlobs", req, &resp);
        TEST_CHECK(st.error_code() == grpc::StatusCode::UNIMPLEMENTED);
    }

    // 6. SessionService.Stream: SessionOpen -> SubmitBatch (valid + invalid + duplicate + unsupported logprobs) ->
    //    Frame -> CancelBatch
    {
        grpc::GenericStub stub(ch);
        grpc::CompletionQueue cq;
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
        auto stream = stub.PrepareCall(&ctx, "/trtllm.engine.v1.SessionService/Stream", &cq);
        stream->StartCall(reinterpret_cast<void*>(1));
        cq_next_ok(cq);

        sepb::ClientMessage open_msg;
        open_msg.mutable_open()->mutable_version()->set_major(1);
        open_msg.mutable_open()->mutable_version()->set_minor(1);
        open_msg.mutable_open()->set_frontend_label("cpp-ut");
        grpc::ByteBuffer obuf = to_buf(open_msg.SerializeAsString());
        stream->Write(obuf, reinterpret_cast<void*>(2));
        cq_next_ok(cq);

        grpc::ByteBuffer rbuf;
        stream->Read(&rbuf, reinterpret_cast<void*>(3));
        cq_next_ok(cq);
        sepb::ServerMessage smsg;
        TEST_CHECK(smsg.ParseFromString(from_buf(rbuf)));
        TEST_CHECK(smsg.payload_case() == sepb::ServerMessage::kAccepted);
        TEST_CHECK(smsg.accepted().session_id() >= 1);
        TEST_CHECK(!smsg.accepted().capabilities().logprobs().has_max_top_k());

        // Batch 1:
        //   index 0: valid request (handle=10, max_tokens=5)
        //   index 1: invalid disagg request (handle=11) -> ERROR_CODE_DISAGG_UNAVAILABLE
        //   index 2: duplicate handle (handle=10) -> ERROR_CODE_DUPLICATE_HANDLE
        //   index 3: logprobs on MockG1 (handle=12) -> ERROR_CODE_UNSUPPORTED
        //   index 4: missing handle -> ERROR_CODE_INVALID_ARGUMENT (field="handle")
        //   index 5: use_beam_search=true (handle=13) -> ERROR_CODE_UNSUPPORTED (field="sampling.use_beam_search")
        //   index 6: prompt_logprob_rank=true (handle=14) -> ERROR_CODE_UNSUPPORTED
        //   (field="output.prompt_logprob_rank")
        sepb::ClientMessage sub_msg;
        auto* batch = sub_msg.mutable_submit_batch();
        auto* r0 = batch->add_requests();
        r0->set_handle(10);
        r0->add_prompt_tokens(1);
        r0->add_prompt_tokens(2);
        r0->set_streaming(true);
        r0->mutable_stop()->set_end_id(154820);
        r0->mutable_stop()->set_max_tokens(5);

        auto* r1 = batch->add_requests();
        r1->set_handle(11);
        r1->set_phase(sepb::PHASE_CONTEXT_ONLY);
        r1->add_prompt_tokens(1);
        r1->mutable_stop()->set_end_id(154820);
        r1->mutable_stop()->set_max_tokens(2);

        auto* r2 = batch->add_requests();
        r2->set_handle(10);
        r2->add_prompt_tokens(1);
        r2->mutable_stop()->set_end_id(154820);
        r2->mutable_stop()->set_max_tokens(2);

        auto* r3 = batch->add_requests();
        r3->set_handle(12);
        r3->add_prompt_tokens(1);
        r3->mutable_stop()->set_end_id(154820);
        r3->mutable_stop()->set_max_tokens(2);
        r3->mutable_output()->set_logprobs(2);

        auto* r4 = batch->add_requests();
        // Deliberately omit r4->set_handle(...) to verify optional uint64 handle explicit presence.
        r4->add_prompt_tokens(1);
        r4->mutable_stop()->set_end_id(154820);
        r4->mutable_stop()->set_max_tokens(2);

        auto* r5 = batch->add_requests();
        r5->set_handle(13);
        r5->add_prompt_tokens(1);
        r5->mutable_sampling()->set_use_beam_search(true);
        r5->mutable_stop()->set_end_id(154820);
        r5->mutable_stop()->set_max_tokens(2);

        auto* r6 = batch->add_requests();
        r6->set_handle(14);
        r6->add_prompt_tokens(1);
        r6->mutable_stop()->set_end_id(154820);
        r6->mutable_stop()->set_max_tokens(2);
        r6->mutable_output()->set_prompt_logprob_rank(true);

        grpc::ByteBuffer sbuf = to_buf(sub_msg.SerializeAsString());
        stream->Write(sbuf, reinterpret_cast<void*>(4));
        cq_next_ok(cq);

        auto verify_batch1_ack = [](sepb::SubmitAck const& ack)
        {
            TEST_CHECK(ack.batch_seq() == 1);
            TEST_CHECK(ack.rejected_size() == 6);
            TEST_CHECK(ack.rejected(0).index() == 1);
            TEST_CHECK(ack.rejected(0).handle() == 11);
            TEST_CHECK(ack.rejected(0).error().code() == sepb::ERROR_CODE_DISAGG_UNAVAILABLE);
            TEST_CHECK(ack.rejected(1).index() == 2);
            TEST_CHECK(ack.rejected(1).handle() == 10);
            TEST_CHECK(ack.rejected(1).error().code() == sepb::ERROR_CODE_DUPLICATE_HANDLE);
            TEST_CHECK(ack.rejected(2).index() == 3);
            TEST_CHECK(ack.rejected(2).handle() == 12);
            TEST_CHECK(ack.rejected(2).error().code() == sepb::ERROR_CODE_UNSUPPORTED);
            TEST_CHECK(ack.rejected(3).index() == 4);
            TEST_CHECK(ack.rejected(3).error().code() == sepb::ERROR_CODE_INVALID_ARGUMENT);
            TEST_CHECK(ack.rejected(3).error().field() == "handle");
            TEST_CHECK(ack.rejected(4).index() == 5);
            TEST_CHECK(ack.rejected(4).handle() == 13);
            TEST_CHECK(ack.rejected(4).error().code() == sepb::ERROR_CODE_UNSUPPORTED);
            TEST_CHECK(ack.rejected(4).error().field() == "sampling.use_beam_search");
            TEST_CHECK(ack.rejected(5).index() == 6);
            TEST_CHECK(ack.rejected(5).handle() == 14);
            TEST_CHECK(ack.rejected(5).error().code() == sepb::ERROR_CODE_UNSUPPORTED);
            TEST_CHECK(ack.rejected(5).error().field() == "output.prompt_logprob_rank");
        };

        bool saw_ack = false;
        std::vector<int32_t> collected_tokens;
        bool finished_10 = false;
        uint64_t last_fseq = 0;

        while (!finished_10)
        {
            grpc::ByteBuffer fbuf;
            stream->Read(&fbuf, reinterpret_cast<void*>(5));
            cq_next_ok(cq);
            sepb::ServerMessage m;
            TEST_CHECK(m.ParseFromString(from_buf(fbuf)));
            if (m.payload_case() == sepb::ServerMessage::kSubmitAck)
            {
                verify_batch1_ack(m.submit_ack());
                saw_ack = true;
            }
            else if (m.payload_case() == sepb::ServerMessage::kFrame)
            {
                auto const& fr = m.frame();
                TEST_CHECK(fr.frame_seq() == last_fseq + 1);
                last_fseq = fr.frame_seq();
                for (auto const& ack : fr.acks())
                {
                    verify_batch1_ack(ack);
                    saw_ack = true;
                }
                TEST_CHECK(saw_ack); // O1: SubmitAck must precede or accompany first output rows
                uint32_t nrows = fr.n_rows();
                for (uint32_t i = 0; i < nrows; ++i)
                {
                    uint64_t h = 0;
                    std::memcpy(&h, fr.handle().data() + i * 8, 8);
                    uint32_t off0 = 0, off1 = 0;
                    std::memcpy(&off0, fr.token_offsets().data() + i * 4, 4);
                    std::memcpy(&off1, fr.token_offsets().data() + (i + 1) * 4, 4);
                    uint16_t flags = 0;
                    std::memcpy(&flags, fr.row_flags().data() + i * 2, 2);
                    if (h == 10)
                    {
                        for (uint32_t t = off0; t < off1; ++t)
                        {
                            int32_t tid = 0;
                            std::memcpy(&tid, fr.tokens().data() + t * 4, 4);
                            collected_tokens.push_back(tid);
                        }
                        if (flags & kRowFlagRequestDone)
                        {
                            TEST_CHECK(static_cast<uint8_t>(fr.finish()[i])
                                == static_cast<uint8_t>(sepb::FINISH_REASON_LENGTH));
                            finished_10 = true;
                        }
                    }
                }
                // Send Progress
                sepb::ClientMessage pmsg;
                pmsg.mutable_progress()->set_consumed_frame_seq(last_fseq);
                grpc::ByteBuffer pbuf = to_buf(pmsg.SerializeAsString());
                stream->Write(pbuf, reinterpret_cast<void*>(6));
                cq_next_ok(cq);
            }
        }

        TEST_CHECK(saw_ack);
        // Pattern {10, 20, 30} repeated for 5 tokens -> [10, 20, 30, 10, 20]
        std::vector<int32_t> expected = {10, 20, 30, 10, 20};
        TEST_CHECK(collected_tokens == expected);

        // Batch 2: Submit handle=0 (valid explicit 0), reuse completed handle=10 and previously-rejected
        // handle=11 (both must be rejected with ERROR_CODE_DUPLICATE_HANDLE), plus a longer request
        // (handle=20, max_tokens=200) that is cancelled via CancelBatch.
        {
            sepb::ClientMessage sub2;
            auto* b2 = sub2.mutable_submit_batch();
            b2->set_consumed_frame_seq(last_fseq);
            auto* r_zero = b2->add_requests();
            r_zero->set_handle(0);
            r_zero->add_prompt_tokens(1);
            r_zero->set_streaming(false);
            r_zero->mutable_stop()->set_end_id(154820);
            r_zero->mutable_stop()->set_max_tokens(1);

            auto* r_reuse_done = b2->add_requests();
            r_reuse_done->set_handle(10);
            r_reuse_done->add_prompt_tokens(1);
            r_reuse_done->mutable_stop()->set_end_id(154820);
            r_reuse_done->mutable_stop()->set_max_tokens(1);

            auto* r_reuse_rej = b2->add_requests();
            r_reuse_rej->set_handle(11);
            r_reuse_rej->add_prompt_tokens(1);
            r_reuse_rej->mutable_stop()->set_end_id(154820);
            r_reuse_rej->mutable_stop()->set_max_tokens(1);

            auto* rc = b2->add_requests();
            rc->set_handle(20);
            rc->add_prompt_tokens(1);
            rc->add_prompt_tokens(2);
            rc->set_streaming(true);
            rc->mutable_stop()->set_end_id(154820);
            rc->mutable_stop()->set_max_tokens(200);
            grpc::ByteBuffer s2buf = to_buf(sub2.SerializeAsString());
            stream->Write(s2buf, reinterpret_cast<void*>(10));
            cq_next_ok(cq);

            sepb::ClientMessage cancel_msg;
            auto* cb = cancel_msg.mutable_cancel_batch();
            auto* ci = cb->add_cancels();
            ci->set_handle(20);
            ci->set_reason(sepb::CANCEL_REASON_STOP_STRING);
            grpc::ByteBuffer cbuf = to_buf(cancel_msg.SerializeAsString());
            stream->Write(cbuf, reinterpret_cast<void*>(11));
            cq_next_ok(cq);

            auto verify_batch2_ack = [](sepb::SubmitAck const& ack)
            {
                TEST_CHECK(ack.batch_seq() == 2);
                TEST_CHECK(ack.rejected_size() == 2);
                TEST_CHECK(ack.rejected(0).index() == 1);
                TEST_CHECK(ack.rejected(0).handle() == 10);
                TEST_CHECK(ack.rejected(0).error().code() == sepb::ERROR_CODE_DUPLICATE_HANDLE);
                TEST_CHECK(ack.rejected(1).index() == 2);
                TEST_CHECK(ack.rejected(1).handle() == 11);
                TEST_CHECK(ack.rejected(1).error().code() == sepb::ERROR_CODE_DUPLICATE_HANDLE);
            };

            bool saw_ack2 = false;
            bool finished_0 = false;
            bool finished_20 = false;
            while (!finished_0 || !finished_20)
            {
                grpc::ByteBuffer fbuf;
                stream->Read(&fbuf, reinterpret_cast<void*>(12));
                cq_next_ok(cq);
                sepb::ServerMessage m;
                TEST_CHECK(m.ParseFromString(from_buf(fbuf)));
                if (m.payload_case() == sepb::ServerMessage::kSubmitAck)
                {
                    verify_batch2_ack(m.submit_ack());
                    saw_ack2 = true;
                }
                else if (m.payload_case() == sepb::ServerMessage::kFrame)
                {
                    auto const& fr = m.frame();
                    TEST_CHECK(fr.frame_seq() == last_fseq + 1);
                    last_fseq = fr.frame_seq();
                    for (auto const& ack : fr.acks())
                    {
                        verify_batch2_ack(ack);
                        saw_ack2 = true;
                    }
                    uint32_t nrows = fr.n_rows();
                    for (uint32_t i = 0; i < nrows; ++i)
                    {
                        uint64_t h = 0;
                        std::memcpy(&h, fr.handle().data() + i * 8, 8);
                        uint16_t flags = 0;
                        std::memcpy(&flags, fr.row_flags().data() + i * 2, 2);
                        if (h == 0 && (flags & kRowFlagRequestDone))
                        {
                            TEST_CHECK(static_cast<uint8_t>(fr.finish()[i])
                                == static_cast<uint8_t>(sepb::FINISH_REASON_LENGTH));
                            finished_0 = true;
                        }
                        if (h == 20 && (flags & kRowFlagRequestDone))
                        {
                            TEST_CHECK(static_cast<uint8_t>(fr.finish()[i])
                                == static_cast<uint8_t>(sepb::FINISH_REASON_CANCELLED));
                            finished_20 = true;
                        }
                    }
                }
            }
            TEST_CHECK(saw_ack2);
        }

        stream->WritesDone(reinterpret_cast<void*>(7));
        cq_next_ok(cq);
        grpc::Status fin_st;
        stream->Finish(&fin_st, reinterpret_cast<void*>(8));
        cq_next_ok(cq);
        TEST_CHECK(fin_st.ok());
    }

    // 7. Standard grpc.health.v1.Health/Watch: receives SERVING, cancels & closes cleanly without double-Finish
    {
        grpc::GenericStub stub(ch);
        grpc::CompletionQueue cq;
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
        auto wstream = stub.PrepareCall(&ctx, "/grpc.health.v1.Health/Watch", &cq);
        wstream->StartCall(reinterpret_cast<void*>(1));
        cq_next_ok(cq);

        hpb::HealthCheckRequest wreq;
        wreq.set_service("readiness");
        grpc::ByteBuffer wbuf = to_buf(wreq.SerializeAsString());
        wstream->Write(wbuf, reinterpret_cast<void*>(2));
        cq_next_ok(cq);
        wstream->WritesDone(reinterpret_cast<void*>(3));
        cq_next_ok(cq);

        grpc::ByteBuffer rbuf;
        wstream->Read(&rbuf, reinterpret_cast<void*>(4));
        cq_next_ok(cq);
        hpb::HealthCheckResponse wresp;
        TEST_CHECK(wresp.ParseFromString(from_buf(rbuf)));
        TEST_CHECK(wresp.status() == hpb::HealthCheckResponse::SERVING);

        ctx.TryCancel();
        grpc::Status wst;
        wstream->Finish(&wst, reinterpret_cast<void*>(5));
        cq_next_ok(cq);
        TEST_CHECK(wst.error_code() == grpc::StatusCode::CANCELLED || wst.ok());
    }

    // 8. Oversized SubmitBatch triggers stream abort cleanly (no UAF in OnReadDone)
    {
        grpc::GenericStub stub(ch);
        grpc::CompletionQueue cq;
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
        auto stream = stub.PrepareCall(&ctx, "/trtllm.engine.v1.SessionService/Stream", &cq);
        stream->StartCall(reinterpret_cast<void*>(1));
        cq_next_ok(cq);

        sepb::ClientMessage open_msg;
        open_msg.mutable_open()->mutable_version()->set_major(1);
        open_msg.mutable_open()->mutable_version()->set_minor(1);
        open_msg.mutable_open()->set_frontend_label("cpp-ut-oversize");
        grpc::ByteBuffer obuf = to_buf(open_msg.SerializeAsString());
        stream->Write(obuf, reinterpret_cast<void*>(2));
        cq_next_ok(cq);

        grpc::ByteBuffer rbuf;
        stream->Read(&rbuf, reinterpret_cast<void*>(3));
        cq_next_ok(cq);
        sepb::ServerMessage smsg;
        TEST_CHECK(smsg.ParseFromString(from_buf(rbuf)));
        TEST_CHECK(smsg.payload_case() == sepb::ServerMessage::kAccepted);

        sepb::ClientMessage big_sub;
        auto* batch = big_sub.mutable_submit_batch();
        uint32_t const limit = default_session_limits().max_submit_batch();
        for (uint32_t i = 0; i <= limit; ++i)
        {
            auto* req = batch->add_requests();
            req->set_handle(1000 + i);
            req->add_prompt_tokens(1);
            req->mutable_stop()->set_end_id(154820);
            req->mutable_stop()->set_max_tokens(1);
        }
        grpc::ByteBuffer bbuf = to_buf(big_sub.SerializeAsString());
        stream->Write(bbuf, reinterpret_cast<void*>(4));
        cq_next_ok(cq, /*expect_ok=*/false);

        grpc::Status fin_st;
        stream->Finish(&fin_st, reinterpret_cast<void*>(5));
        cq_next_ok(cq);
        TEST_CHECK(fin_st.error_code() == grpc::StatusCode::INVALID_ARGUMENT);
    }

    // 9. Iteration stats subscriber failover when primary subscriber disconnects
    {
        grpc::GenericStub stub1(ch), stub2(ch);
        grpc::CompletionQueue cq1, cq2;
        grpc::ClientContext ctx1, ctx2;
        ctx1.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
        ctx2.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
        auto s1 = stub1.PrepareCall(&ctx1, "/trtllm.engine.v1.SessionService/Stream", &cq1);
        auto s2 = stub2.PrepareCall(&ctx2, "/trtllm.engine.v1.SessionService/Stream", &cq2);
        s1->StartCall(reinterpret_cast<void*>(1));
        cq_next_ok(cq1);
        s2->StartCall(reinterpret_cast<void*>(1));
        cq_next_ok(cq2);

        auto send_open = [](auto& stream, grpc::CompletionQueue& cq, std::string const& label)
        {
            sepb::ClientMessage om;
            om.mutable_open()->mutable_version()->set_major(1);
            om.mutable_open()->mutable_version()->set_minor(1);
            om.mutable_open()->set_frontend_label(label);
            om.mutable_open()->mutable_want()->set_want_iteration_stats(true);
            grpc::ByteBuffer buf = to_buf(om.SerializeAsString());
            stream->Write(buf, reinterpret_cast<void*>(2));
            cq_next_ok(cq);
            grpc::ByteBuffer rbuf;
            stream->Read(&rbuf, reinterpret_cast<void*>(3));
            cq_next_ok(cq);
            sepb::ServerMessage sm;
            TEST_CHECK(sm.ParseFromString(from_buf(rbuf)));
            TEST_CHECK(sm.payload_case() == sepb::ServerMessage::kAccepted);
        };
        send_open(s1, cq1, "stats-sub-1");
        send_open(s2, cq2, "stats-sub-2");

        // Close subscriber 1 so subscriber 2 is promoted.
        s1->WritesDone(reinterpret_cast<void*>(4));
        cq_next_ok(cq1);
        grpc::Status st1;
        s1->Finish(&st1, reinterpret_cast<void*>(5));
        cq_next_ok(cq1);

        // Submit a request on s2 and verify s2 receives iteration stats (standalone or piggybacked).
        sepb::ClientMessage sub;
        auto* r = sub.mutable_submit_batch()->add_requests();
        r->set_handle(500);
        r->add_prompt_tokens(1);
        r->set_streaming(true);
        r->mutable_stop()->set_end_id(154820);
        r->mutable_stop()->set_max_tokens(4);
        grpc::ByteBuffer sbuf = to_buf(sub.SerializeAsString());
        s2->Write(sbuf, reinterpret_cast<void*>(6));
        cq_next_ok(cq2);

        bool saw_stats = false;
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!saw_stats && std::chrono::steady_clock::now() < deadline)
        {
            grpc::ByteBuffer rbuf;
            s2->Read(&rbuf, reinterpret_cast<void*>(7));
            void* tag = nullptr;
            bool ok = false;
            auto ns = cq2.AsyncNext(&tag, &ok, std::chrono::system_clock::now() + std::chrono::seconds(2));
            TEST_CHECK(ns == grpc::CompletionQueue::GOT_EVENT);
            TEST_CHECK(ok);
            sepb::ServerMessage m;
            TEST_CHECK(m.ParseFromString(from_buf(rbuf)));
            if (m.payload_case() == sepb::ServerMessage::kIterationStats)
            {
                saw_stats = true;
            }
            else if (m.payload_case() == sepb::ServerMessage::kFrame && m.frame().iteration_stats_size() > 0)
            {
                saw_stats = true;
            }
        }
        TEST_CHECK(saw_stats);

        s2->WritesDone(reinterpret_cast<void*>(8));
        cq_next_ok(cq2);
        grpc::Status st2;
        s2->Finish(&st2, reinterpret_cast<void*>(9));
        cq_next_ok(cq2);
    }

    // 10. Concurrent Health(probe=true) calls run asynchronously without starving ControlService
    {
        std::vector<std::thread> threads;
        for (int i = 0; i < 4; ++i)
        {
            threads.emplace_back(
                [&ch]
                {
                    sepb::HealthRequest req;
                    req.set_probe(true);
                    sepb::HealthResponse resp;
                    auto st = unary_call(ch, "/trtllm.engine.v1.ControlService/Health", req, &resp);
                    TEST_CHECK(st.ok());
                    TEST_CHECK(resp.state() == sepb::HEALTH_STATE_SERVING);
                });
        }
        for (auto& t : threads)
            t.join();
    }

    // 10b. Multi-token stop_sequences with rolling tail window (streaming + non-streaming),
    //      min_tokens gating, large SubmitBatch (>8 handles with duplicates & sorted reject indices),
    //      and on-demand GetIterationStats conversion.
    {
        grpc::GenericStub stub(ch);
        grpc::CompletionQueue cq;
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
        auto stream = stub.PrepareCall(&ctx, "/trtllm.engine.v1.SessionService/Stream", &cq);
        stream->StartCall(reinterpret_cast<void*>(1));
        cq_next_ok(cq);

        sepb::ClientMessage om;
        om.mutable_open()->mutable_version()->set_major(1);
        om.mutable_open()->mutable_version()->set_minor(1);
        om.mutable_open()->set_frontend_label("cpp-ut-opt");
        grpc::ByteBuffer obuf = to_buf(om.SerializeAsString());
        stream->Write(obuf, reinterpret_cast<void*>(2));
        cq_next_ok(cq);
        grpc::ByteBuffer abuf;
        stream->Read(&abuf, reinterpret_cast<void*>(3));
        cq_next_ok(cq);
        sepb::ServerMessage amsg;
        TEST_CHECK(amsg.ParseFromString(from_buf(abuf)));
        TEST_CHECK(amsg.payload_case() == sepb::ServerMessage::kAccepted);

        // MockG1 pattern is {10, 20, 30} repeated, 2 tokens/step:
        //   step 1: [10, 20], step 2: [30, 10], step 3: [20, 30], step 4: [10, 20], ...
        // Request 800 (streaming): stop sequence [20, 30, 10] with min_tokens=4.
        //   First occurrence ends at token index 4 (10,20,30,10) -> total=4 <= min_tokens(4) -> ignored.
        //   Second occurrence ends at token index 7 (10,20,30,10,20,30,10) -> total=7 > 4 -> stops with 7 tokens!
        //   Also exercises rolling tail window wrap-around (window size 3, > 6 tokens emitted).
        // Request 801 (non-streaming): stop sequence [30, 10, 20] -> stops at token 5: [10, 20, 30, 10, 20].
        // Requests 802..811: 10 more valid requests + duplicate handle 805 + invalid handle 812 (empty prompt)
        //   to exercise the large-batch unordered_set dedup path (>8 candidates) and reject index sorting.
        sepb::ClientMessage sub;
        auto* b = sub.mutable_submit_batch();

        auto* r0 = b->add_requests();
        r0->set_handle(800);
        r0->add_prompt_tokens(1);
        r0->add_prompt_tokens(2);
        r0->add_prompt_tokens(3);
        r0->set_streaming(true);
        r0->mutable_stop()->set_end_id(154820);
        r0->mutable_stop()->set_max_tokens(30);
        r0->mutable_stop()->set_min_tokens(4);
        auto* ss0 = r0->mutable_stop()->add_sequences();
        ss0->add_tokens(20);
        ss0->add_tokens(30);
        ss0->add_tokens(10);

        auto* r1 = b->add_requests();
        r1->set_handle(801);
        r1->add_prompt_tokens(1);
        r1->add_prompt_tokens(2);
        r1->set_streaming(false);
        r1->mutable_stop()->set_end_id(154820);
        r1->mutable_stop()->set_max_tokens(30);
        auto* ss1 = r1->mutable_stop()->add_sequences();
        ss1->add_tokens(30);
        ss1->add_tokens(10);
        ss1->add_tokens(20);

        for (uint64_t h = 802; h <= 811; ++h)
        {
            auto* rx = b->add_requests();
            rx->set_handle(h);
            rx->add_prompt_tokens(1);
            rx->set_streaming(true);
            rx->mutable_stop()->set_end_id(154820);
            rx->mutable_stop()->set_max_tokens(3);
        }
        // index 12: duplicate handle 805
        auto* rdup = b->add_requests();
        rdup->set_handle(805);
        rdup->add_prompt_tokens(1);
        rdup->mutable_stop()->set_end_id(154820);
        rdup->mutable_stop()->set_max_tokens(2);
        // index 13: invalid empty prompt
        auto* rinv = b->add_requests();
        rinv->set_handle(812);
        rinv->mutable_stop()->set_end_id(154820);
        rinv->mutable_stop()->set_max_tokens(2);

        grpc::ByteBuffer sbuf = to_buf(sub.SerializeAsString());
        stream->Write(sbuf, reinterpret_cast<void*>(4));
        cq_next_ok(cq);

        bool saw_ack = false;
        std::vector<int32_t> toks_800;
        std::vector<int32_t> toks_801;
        uint32_t done_count = 0;
        uint32_t const expected_done = 12; // 800..811
        uint32_t comp_800 = 0;
        uint32_t prompt_800 = 0;
        uint32_t comp_801 = 0;
        int32_t stop_idx_800 = -1;
        int32_t stop_idx_801 = -1;
        uint8_t fin_800 = 0;
        uint8_t fin_801 = 0;

        auto check_ack = [&](sepb::SubmitAck const& ack)
        {
            TEST_CHECK(ack.batch_seq() == 1);
            TEST_CHECK(ack.rejected_size() == 2);
            TEST_CHECK(ack.rejected(0).index() == 12);
            TEST_CHECK(ack.rejected(0).handle() == 805);
            TEST_CHECK(ack.rejected(0).error().code() == sepb::ERROR_CODE_DUPLICATE_HANDLE);
            TEST_CHECK(ack.rejected(1).index() == 13);
            TEST_CHECK(ack.rejected(1).handle() == 812);
            TEST_CHECK(ack.rejected(1).error().code() == sepb::ERROR_CODE_INVALID_ARGUMENT);
            saw_ack = true;
        };

        while (done_count < expected_done)
        {
            grpc::ByteBuffer mbuf;
            stream->Read(&mbuf, reinterpret_cast<void*>(5));
            cq_next_ok(cq);
            sepb::ServerMessage m;
            TEST_CHECK(m.ParseFromString(from_buf(mbuf)));
            if (m.payload_case() == sepb::ServerMessage::kSubmitAck)
            {
                check_ack(m.submit_ack());
            }
            else if (m.payload_case() == sepb::ServerMessage::kFrame)
            {
                auto const& fr = m.frame();
                for (auto const& ack : fr.acks())
                    check_ack(ack);
                for (uint32_t i = 0; i < fr.n_rows(); ++i)
                {
                    uint64_t h = 0;
                    uint32_t off0 = 0, off1 = 0;
                    uint16_t flags = 0;
                    std::memcpy(&h, fr.handle().data() + i * 8, 8);
                    std::memcpy(&off0, fr.token_offsets().data() + i * 4, 4);
                    std::memcpy(&off1, fr.token_offsets().data() + (i + 1) * 4, 4);
                    std::memcpy(&flags, fr.row_flags().data() + i * 2, 2);
                    std::vector<int32_t>* dst = (h == 800) ? &toks_800 : ((h == 801) ? &toks_801 : nullptr);
                    if (dst != nullptr)
                    {
                        for (uint32_t t = off0; t < off1; ++t)
                        {
                            int32_t tid = 0;
                            std::memcpy(&tid, fr.tokens().data() + t * 4, 4);
                            dst->push_back(tid);
                        }
                    }
                    if (flags & kRowFlagRequestDone)
                    {
                        ++done_count;
                        uint32_t ex_idx = 0xFFFFFFFFu;
                        if (!fr.extra_index().empty())
                            std::memcpy(&ex_idx, fr.extra_index().data() + i * 4, 4);
                        if (h == 800)
                        {
                            fin_800 = static_cast<uint8_t>(fr.finish()[i]);
                            if (!fr.stop_index().empty())
                                std::memcpy(&stop_idx_800, fr.stop_index().data() + i * 4, 4);
                            TEST_CHECK(ex_idx < static_cast<uint32_t>(fr.extras_size()));
                            comp_800 = fr.extras(static_cast<int>(ex_idx)).final_info().usage().completion_tokens();
                            prompt_800 = fr.extras(static_cast<int>(ex_idx)).final_info().usage().prompt_tokens();
                        }
                        else if (h == 801)
                        {
                            fin_801 = static_cast<uint8_t>(fr.finish()[i]);
                            if (!fr.stop_index().empty())
                                std::memcpy(&stop_idx_801, fr.stop_index().data() + i * 4, 4);
                            TEST_CHECK(ex_idx < static_cast<uint32_t>(fr.extras_size()));
                            comp_801 = fr.extras(static_cast<int>(ex_idx)).final_info().usage().completion_tokens();
                        }
                    }
                }
            }
        }
        TEST_CHECK(saw_ack);
        std::vector<int32_t> const exp_800 = {10, 20, 30, 10, 20, 30, 10};
        std::vector<int32_t> const exp_801 = {10, 20, 30, 10, 20};
        TEST_CHECK(toks_800 == exp_800);
        TEST_CHECK(toks_801 == exp_801);
        TEST_CHECK(fin_800 == static_cast<uint8_t>(sepb::FINISH_REASON_STOP_SEQUENCE));
        TEST_CHECK(fin_801 == static_cast<uint8_t>(sepb::FINISH_REASON_STOP_SEQUENCE));
        TEST_CHECK(stop_idx_800 == 0);
        TEST_CHECK(stop_idx_801 == 0);
        TEST_CHECK(prompt_800 == 3);
        TEST_CHECK(comp_800 == 7);
        TEST_CHECK(comp_801 == 5);

        stream->WritesDone(reinterpret_cast<void*>(6));
        cq_next_ok(cq);
        grpc::Status fin_st;
        stream->Finish(&fin_st, reinterpret_cast<void*>(7));
        cq_next_ok(cq);
        TEST_CHECK(fin_st.ok());

        // Verify ControlService.GetIterationStats converts raw EngineStats ring on demand.
        sepb::GetIterationStatsRequest ireq;
        ireq.set_max_count(5);
        sepb::GetIterationStatsResponse iresp;
        auto iter_st = unary_call(ch, "/trtllm.engine.v1.ControlService/GetIterationStats", ireq, &iresp);
        TEST_CHECK(iter_st.ok());
        TEST_CHECK(iresp.stats_size() > 0);
        TEST_CHECK(iresp.stats(0).wall_time_unix_ms() > 0);

        // Verify in-place backlog row merge (`merge_row_into`) preserves tokens (inline + heap promotion),
        // logprobs, flags, and extras, and encodes identically through encode_frame().
        FrameRow a;
        a.handle = 99;
        a.set_tokens_vec({10, 20});
        a.row_flags = kRowFlagFirstRow | kRowFlagHasExtra;
        a.decoding_iter = 1;
        a.mutable_logprobs().has_token_logprobs = true;
        a.mutable_logprobs().cum_logprob = -1.5;
        a.mutable_logprobs().sampled = {-0.5f, -1.0f};
        a.mutable_logprobs().topk = {{{10, -0.5f}}, {{20, -1.0f}}};
        a.mutable_extra().mutable_prompt_info()->set_prompt_len(5);

        FrameRow b_row;
        b_row.handle = 99;
        b_row.set_tokens_vec({30, 40, 50});
        b_row.finish = static_cast<uint8_t>(sepb::FINISH_REASON_LENGTH);
        b_row.row_flags = kRowFlagSeqFinal | kRowFlagRequestDone | kRowFlagHasExtra;
        b_row.decoding_iter = 2;
        b_row.mutable_logprobs().has_token_logprobs = true;
        b_row.mutable_logprobs().cum_logprob = -3.0;
        b_row.mutable_logprobs().sampled = {-0.25f, -0.5f, -0.75f};
        b_row.mutable_logprobs().topk = {{{30, -0.25f}}, {{40, -0.5f}}, {{50, -0.75f}}};
        b_row.mutable_extra().mutable_final_info()->mutable_usage()->set_completion_tokens(5);

        merge_row_into(a, std::move(b_row));
        std::vector<int32_t> const exp_merged = {10, 20, 30, 40, 50};
        TEST_CHECK(a.token_count() == exp_merged.size());
        TEST_CHECK(std::equal(exp_merged.begin(), exp_merged.end(), a.token_data()));
        TEST_CHECK(a.decoding_iter == 2);
        TEST_CHECK((a.row_flags & kRowFlagFirstRow) != 0);
        TEST_CHECK((a.row_flags & kRowFlagRequestDone) != 0);
        TEST_CHECK(a.has_token_logprobs());
        TEST_CHECK(a.logprobs->sampled.size() == 5);
        TEST_CHECK(a.logprobs->topk.size() == 5);
        TEST_CHECK(a.has_cum_logprob() && std::abs(*a.logprobs->cum_logprob - (-3.0)) < 1e-6);
        TEST_CHECK(a.has_extra());
        TEST_CHECK(a.extra->prompt_info().prompt_len() == 5);
        TEST_CHECK(a.extra->final_info().usage().completion_tokens() == 5);

        // Verify encode_frame sets ROW_FLAG_HAS_LOGPROBS + ROW_FLAG_HAS_CUM_LOGPROB on logprob rows
        // and clears them on rows without logprobs in the same Frame.
        std::vector<FrameRow> lp_rows;
        lp_rows.push_back(a);
        FrameRow plain_row;
        plain_row.handle = 100;
        plain_row.set_tokens_vec({60});
        plain_row.row_flags = kRowFlagHasLogprobs | kRowFlagHasCumLogprob | kRowFlagOmitFirstLogprob;
        lp_rows.push_back(std::move(plain_row));
        std::vector<sepb::SubmitAck> no_acks;
        std::vector<sepb::IterationStats> no_stats;
        sepb::Frame enc_lp = encode_frame(1, 1, 1, 100, lp_rows, no_acks, no_stats);
        TEST_CHECK(enc_lp.n_rows() == 2);
        uint16_t lp_flags0 = 0, lp_flags1 = 0;
        std::memcpy(&lp_flags0, enc_lp.row_flags().data() + 0, 2);
        std::memcpy(&lp_flags1, enc_lp.row_flags().data() + 2, 2);
        TEST_CHECK((lp_flags0 & kRowFlagHasLogprobs) != 0);
        TEST_CHECK((lp_flags0 & kRowFlagHasCumLogprob) != 0);
        TEST_CHECK((lp_flags0 & kRowFlagHasExtra) != 0);
        TEST_CHECK((lp_flags1 & (kRowFlagHasLogprobs | kRowFlagOmitFirstLogprob | kRowFlagHasCumLogprob)) == 0);

        // Verify steady-state encode fast path (inline single-token rows, no optional columns).
        std::vector<FrameRow> fast_rows(2);
        fast_rows[0].handle = 1;
        fast_rows[0].set_tokens_vec({42});
        fast_rows[1].handle = 2;
        fast_rows[1].set_tokens_vec({77, 88});
        sepb::Frame enc_fast = encode_frame(1, 1, 1, 100, fast_rows, no_acks, no_stats);
        TEST_CHECK(enc_fast.n_rows() == 2);
        TEST_CHECK(enc_fast.tokens().size() == 3 * 4);
        int32_t t0 = 0, t1 = 0, t2 = 0;
        std::memcpy(&t0, enc_fast.tokens().data() + 0, 4);
        std::memcpy(&t1, enc_fast.tokens().data() + 4, 4);
        std::memcpy(&t2, enc_fast.tokens().data() + 8, 4);
        TEST_CHECK(t0 == 42 && t1 == 77 && t2 == 88);
        TEST_CHECK(enc_fast.extras_size() == 0);
        uint16_t fast_flags0 = 0, fast_flags1 = 0;
        std::memcpy(&fast_flags0, enc_fast.row_flags().data() + 0, 2);
        std::memcpy(&fast_flags1, enc_fast.row_flags().data() + 2, 2);
        TEST_CHECK((fast_flags0 & (kRowFlagHasExtra | kRowFlagHasLogprobs | kRowFlagHasCumLogprob)) == 0);
        TEST_CHECK((fast_flags1 & (kRowFlagHasExtra | kRowFlagHasLogprobs | kRowFlagHasCumLogprob)) == 0);
    }

    // 11. Health/Watch + active streaming request across server.stop() shuts down cleanly without data race
    {
        grpc::GenericStub stub(ch);
        grpc::CompletionQueue cq;
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
        auto wstream = stub.PrepareCall(&ctx, "/grpc.health.v1.Health/Watch", &cq);
        wstream->StartCall(reinterpret_cast<void*>(1));
        cq_next_ok(cq);

        hpb::HealthCheckRequest wreq;
        wreq.set_service("readiness");
        grpc::ByteBuffer wbuf = to_buf(wreq.SerializeAsString());
        wstream->Write(wbuf, reinterpret_cast<void*>(2));
        cq_next_ok(cq);

        grpc::ByteBuffer rbuf;
        wstream->Read(&rbuf, reinterpret_cast<void*>(3));
        cq_next_ok(cq);
        hpb::HealthCheckResponse wresp;
        TEST_CHECK(wresp.ParseFromString(from_buf(rbuf)));
        TEST_CHECK(wresp.status() == hpb::HealthCheckResponse::SERVING);

        // Keep an active long-running stream open so stop() exercises Phase 1 DRAINING + Phase 2
        // CANCEL_REASON_SHUTDOWN.
        grpc::GenericStub sstub(ch);
        grpc::CompletionQueue scq;
        grpc::ClientContext sctx;
        sctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
        auto sstream = sstub.PrepareCall(&sctx, "/trtllm.engine.v1.SessionService/Stream", &scq);
        sstream->StartCall(reinterpret_cast<void*>(10));
        cq_next_ok(scq);
        sepb::ClientMessage om;
        om.mutable_open()->mutable_version()->set_major(1);
        om.mutable_open()->mutable_version()->set_minor(1);
        om.mutable_open()->set_frontend_label("stop-active");
        grpc::ByteBuffer obuf = to_buf(om.SerializeAsString());
        sstream->Write(obuf, reinterpret_cast<void*>(11));
        cq_next_ok(scq);
        grpc::ByteBuffer abuf;
        sstream->Read(&abuf, reinterpret_cast<void*>(12));
        cq_next_ok(scq);

        sepb::ClientMessage sub;
        auto* sr = sub.mutable_submit_batch()->add_requests();
        sr->set_handle(777);
        sr->add_prompt_tokens(1);
        sr->set_streaming(true);
        sr->mutable_stop()->set_end_id(154820);
        sr->mutable_stop()->set_max_tokens(500);
        grpc::ByteBuffer sbuf = to_buf(sub.SerializeAsString());
        sstream->Write(sbuf, reinterpret_cast<void*>(13));
        cq_next_ok(scq);

        // Drain a couple of messages then trigger server.stop() while streaming is active.
        std::thread reader(
            [&]
            {
                bool saw_done = false;
                while (true)
                {
                    grpc::ByteBuffer mbuf;
                    sstream->Read(&mbuf, reinterpret_cast<void*>(14));
                    void* tag = nullptr;
                    bool ok = false;
                    auto ns = scq.AsyncNext(&tag, &ok, std::chrono::system_clock::now() + std::chrono::seconds(10));
                    TEST_CHECK(ns == grpc::CompletionQueue::GOT_EVENT);
                    if (!ok)
                        break;
                    sepb::ServerMessage m;
                    TEST_CHECK(m.ParseFromString(from_buf(mbuf)));
                    if (m.payload_case() == sepb::ServerMessage::kFrame)
                    {
                        auto const& fr = m.frame();
                        for (uint32_t i = 0; i < fr.n_rows(); ++i)
                        {
                            uint64_t h = 0;
                            uint16_t flags = 0;
                            std::memcpy(&h, fr.handle().data() + i * 8, 8);
                            std::memcpy(&flags, fr.row_flags().data() + i * 2, 2);
                            if (h == 777)
                            {
                                // Must never observe a row after REQUEST_DONE.
                                TEST_CHECK(!saw_done);
                                if (flags & kRowFlagRequestDone)
                                    saw_done = true;
                            }
                        }
                    }
                }
                grpc::Status sst;
                sstream->Finish(&sst, reinterpret_cast<void*>(15));
                cq_next_ok(scq);
            });

        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        server.stop(0.35);
        reader.join();

        // Drain any trailing NOT_SERVING status update until stream EOF, then Finish.
        while (true)
        {
            grpc::ByteBuffer next_buf;
            wstream->Read(&next_buf, reinterpret_cast<void*>(4));
            void* tag = nullptr;
            bool ok = false;
            auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(10);
            auto ns = cq.AsyncNext(&tag, &ok, deadline);
            TEST_CHECK(ns == grpc::CompletionQueue::GOT_EVENT);
            if (!ok)
                break;
        }
        grpc::Status wst;
        wstream->Finish(&wst, reinterpret_cast<void*>(5));
        cq_next_ok(cq);
    }

    std::cout << "test_glm_serve_engine_cpp: ALL PASSED" << std::endl;
    return 0;
}
