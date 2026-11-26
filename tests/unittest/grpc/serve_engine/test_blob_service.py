# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end gRPC tests for BlobService (CTL-11..CTL-13), SHM, quotas, and session cleanup."""

from __future__ import annotations

import hashlib

import grpc
import pytest
from conftest import FakeLLM, run_async

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec
from tensorrt_llm.grpc.serve_engine.server import ServeEngineServer


def test_blob_upload_fetch_range_and_release() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        server = ServeEngineServer(
            "127.0.0.1",
            0,
            llm,
            "fake-model",
            session_blob_quota_bytes=1024,
            host_blob_quota_bytes=2048,
            blob_chunk_bytes=64,
            health_check_interval_s=0,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.control_pb2_grpc.BlobServiceStub(ch)

                payload = bytes(range(256))  # 256 bytes
                expected_digest = hashlib.sha256(payload).digest()

                async def _upload_gen():
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(
                            session_id=42,
                            total_size=len(payload),
                            digest=expected_digest,
                        )
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=payload[:100])
                    yield pb.control_pb2.UploadBlobRequest(chunk=payload[100:])

                up_resp = await stub.UploadBlob(_upload_gen())
                assert up_resp.blob.blob_id > 0
                assert up_resp.blob.size == len(payload)
                assert up_resp.blob.digest == expected_digest
                assert server.blob_store.session_used_bytes(42) == len(payload)

                # Fetch full blob in 64B chunks.
                chunks = []
                offsets = []
                last_digest = b""
                async for ch_msg in stub.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(
                        session_id=42,
                        blob_id=up_resp.blob.blob_id,
                        offset=0,
                        length=0,
                    )
                ):
                    chunks.append(ch_msg.data)
                    offsets.append(ch_msg.offset)
                    if ch_msg.eof:
                        last_digest = ch_msg.digest
                assert b"".join(chunks) == payload
                assert offsets == [0, 64, 128, 192]
                assert last_digest == expected_digest

                # Fetch sub-range [50, 150).
                sub_chunks = []
                sub_digest = b""
                async for ch_msg in stub.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(
                        session_id=42,
                        blob_id=up_resp.blob.blob_id,
                        offset=50,
                        length=100,
                    )
                ):
                    sub_chunks.append(ch_msg.data)
                    if ch_msg.eof:
                        sub_digest = ch_msg.digest
                assert b"".join(sub_chunks) == payload[50:150]
                assert sub_digest == hashlib.sha256(payload[50:150]).digest()

                # Wrong session cannot read session 42's blob -> NOT_FOUND.
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    async for _ in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(
                            session_id=99,
                            blob_id=up_resp.blob.blob_id,
                        )
                    ):
                        pass
                assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND

                # Upload exceeding session_blob_quota_bytes (1024) -> RESOURCE_EXHAUSTED.
                async def _too_big():
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(
                            session_id=42,
                            total_size=900,
                        )
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"x" * 900)

                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await stub.UploadBlob(_too_big())
                assert exc_info.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

                # Digest mismatch -> INVALID_ARGUMENT.
                async def _bad_digest():
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(
                            session_id=42,
                            total_size=4,
                            digest=b"\x00" * 32,
                        )
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"abcd")

                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await stub.UploadBlob(_bad_digest())
                assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

                # ReleaseBlobs by blob_id (idempotent).
                rel1 = await stub.ReleaseBlobs(
                    pb.control_pb2.ReleaseBlobsRequest(
                        session_id=42,
                        blob_ids=[up_resp.blob.blob_id],
                    )
                )
                assert rel1.released_count == 1
                assert server.blob_store.session_used_bytes(42) == 0

                rel2 = await stub.ReleaseBlobs(
                    pb.control_pb2.ReleaseBlobsRequest(
                        session_id=42,
                        blob_ids=[up_resp.blob.blob_id],
                    )
                )
                assert rel2.released_count == 0
        finally:
            await server.stop()

    run_async(_run())


def test_blob_release_by_handle_and_shm_cleanup() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        server = ServeEngineServer("127.0.0.1", 0, llm, "fake-model", health_check_interval_s=0)
        await server.start()
        try:
            # Put a handle-scoped blob + a handle-scoped SHM segment.
            loc = server.blob_store.put_blob(10, b"hello-world", handle=7)
            shm_loc = wire_codec.write_shm_bytes(b"shm-payload-bytes")
            shm_path = wire_codec._shm_path_for_name(shm_loc.name)
            assert shm_path.exists()
            server.blob_store.register_shm(10, shm_loc, handle=7)

            # Verify SHM bytes readable via BlobStore.
            ref_shm = pb.common_pb2.TensorRef(
                dtype=pb.common_pb2.DTYPE_U8,
                shape=[len(b"shm-payload-bytes")],
                shm=shm_loc,
            )
            dt, shape, raw = server.blob_store.resolve_tensor_ref_bytes(ref_shm, session_id=10)
            assert dt == pb.common_pb2.DTYPE_U8
            assert shape == [len(b"shm-payload-bytes")]
            assert raw == b"shm-payload-bytes"

            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.control_pb2_grpc.BlobServiceStub(ch)
                rel = await stub.ReleaseBlobs(
                    pb.control_pb2.ReleaseBlobsRequest(session_id=10, handles=[7])
                )
                assert rel.released_count == 2
                assert not shm_path.exists()
                assert server.blob_store.session_used_bytes(10) == 0

                # Released blob now returns NOT_FOUND.
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    async for _ in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(session_id=10, blob_id=loc.blob_id)
                    ):
                        pass
                assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND
        finally:
            await server.stop()

    run_async(_run())
