# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end gRPC tests for BlobService (CTL-11..CTL-13), SHM, quotas, and session cleanup."""

from __future__ import annotations

import hashlib
import types

import grpc
import pytest
from conftest import FakeLLM, run_async

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec
from tensorrt_llm.grpc.serve_engine.server import ServeEngineServer

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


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


def test_security_shm_traversal_cuda_ipc_gating_blob_isolation_and_bounds(tmp_path) -> None:
    """Regressions for K11, K12, K26, K34, K4, and handoff fail-closed."""
    # K11: SHM path traversal / symlink / invalid characters rejected
    for bad_name in ("", "../etc/passwd", "/../etc/passwd", "a/b", "a\\b", ".", "..", "foo\x00bar"):
        with pytest.raises(ValueError):
            wire_codec._shm_path_for_name(bad_name)
    # Valid flat segment name succeeds
    ok_loc = wire_codec.write_shm_bytes(b"hello-shm")
    try:
        assert wire_codec.read_shm_bytes(ok_loc, unlink=False) == b"hello-shm"
        # Negative offset / size or out-of-bounds rejected
        bad_off = types.SimpleNamespace(name=ok_loc.name, offset=-1, size=4)
        with pytest.raises(ValueError):
            wire_codec.read_shm_bytes(bad_off)
        bad_oob = pb.common_pb2.ShmLocation(name=ok_loc.name, offset=4, size=100)
        with pytest.raises(ValueError):
            wire_codec.read_shm_bytes(bad_oob)
    finally:
        wire_codec.unlink_shm(ok_loc)

    # K34: CUDA IPC handle length / negative bounds validation (even without GPU)
    bad_ipc = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[2, 2],
        device=0,
        cuda_ipc=pb.common_pb2.CudaIpcLocation(mem_handle=b"short", offset=0, size=16),
    )
    with pytest.raises((ValueError, RuntimeError, ImportError)):
        wire_codec.open_cuda_ipc_ref(bad_ipc)

    # Handoff fail-closed when keys supplied or key_id set with empty mac
    kv = pb.disagg_pb2.KvHandoff(disagg_request_id=77)
    unsigned_with_key_id = pb.disagg_pb2.SignedHandoff(
        handoff_bytes=kv.SerializeToString(), key_id="k1", mac=b""
    )
    with pytest.raises(ValueError):
        wire_codec.verify_and_unpack_handoff(unsigned_with_key_id)
    unsigned = pb.disagg_pb2.SignedHandoff(handoff_bytes=kv.SerializeToString())
    with pytest.raises(ValueError):
        wire_codec.verify_and_unpack_handoff(unsigned, keys={"k1": b"secret"})

    async def _run() -> None:
        llm = FakeLLM()
        # Server with enable_shm=False, enable_cuda_ipc=False
        server = ServeEngineServer(
            "127.0.0.1",
            0,
            llm,
            "m-sec",
            enable_shm=False,
            enable_cuda_ipc=False,
            health_check_interval_s=0,
        )
        await server.start()
        try:
            from tensorrt_llm.grpc.serve_engine.blob_store import BlobNotFoundError

            # K12: blob_id is randomized (not sequential 1, 2, 3) and session_id=0 cannot bypass
            loc1 = server.blob_store.put_blob(10, b"secret-10")
            loc2 = server.blob_store.put_blob(20, b"secret-20")
            assert loc1.blob_id != 1 or loc2.blob_id != 2
            with pytest.raises(BlobNotFoundError):
                server.blob_store.get_bytes(loc1.blob_id, session_id=0)
            with pytest.raises(BlobNotFoundError):
                server.blob_store.get_bytes(loc1.blob_id, session_id=20)
            assert server.blob_store.release_blob_ids(0, [loc1.blob_id]) == 0
            assert server.blob_store.get_bytes(loc1.blob_id, session_id=10) == b"secret-10"

            # K26: Negative offset / length rejected
            with pytest.raises(ValueError):
                server.blob_store.read_range(loc1.blob_id, session_id=10, offset=-1, length=2)
            with pytest.raises(ValueError):
                server.blob_store.read_range(loc1.blob_id, session_id=10, offset=0, length=-5)
            with pytest.raises(ValueError):
                server.blob_store.write_at_blob(10, loc1.blob_id, -1, b"x")

            # K11 & K34: resolve_tensor_ref_bytes enforces enable_shm / enable_cuda_ipc
            shm_loc = wire_codec.write_shm_bytes(b"abcd")
            try:
                ref_shm = pb.common_pb2.TensorRef(
                    dtype=pb.common_pb2.DTYPE_U8, shape=[4], shm=shm_loc
                )
                with pytest.raises(PermissionError):
                    server.blob_store.resolve_tensor_ref_bytes(ref_shm, session_id=10)
            finally:
                wire_codec.unlink_shm(shm_loc)
            with pytest.raises(PermissionError):
                server.blob_store.resolve_tensor_ref_bytes(bad_ipc, session_id=10)

            # K12: gRPC BlobService rejects session_id == 0 with INVALID_ARGUMENT
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.control_pb2_grpc.BlobServiceStub(ch)
                with pytest.raises(grpc.aio.AioRpcError) as exc_rel:
                    await stub.ReleaseBlobs(
                        pb.control_pb2.ReleaseBlobsRequest(session_id=0, blob_ids=[loc1.blob_id])
                    )
                assert exc_rel.value.code() == grpc.StatusCode.INVALID_ARGUMENT

                with pytest.raises(grpc.aio.AioRpcError) as exc_fetch:
                    async for _ in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(session_id=0, blob_id=loc1.blob_id)
                    ):
                        pass
                assert exc_fetch.value.code() == grpc.StatusCode.INVALID_ARGUMENT

                async def _bad_up():
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(session_id=0, total_size=3)
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"abc")

                with pytest.raises(grpc.aio.AioRpcError) as exc_up:
                    await stub.UploadBlob(_bad_up())
                assert exc_up.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        finally:
            await server.stop()

    run_async(_run())
