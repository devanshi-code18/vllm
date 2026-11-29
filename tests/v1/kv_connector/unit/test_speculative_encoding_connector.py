# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The speculative encoding document store and its reader helpers, without a
GPU."""

import json
import os

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.speculative_encoding import (
    read_document,
    write_document,
)
from vllm.distributed.kv_transfer.kv_connector.v1.speculative_encoding.reader import (  # noqa: E501
    StagedReader,
    check_layer,
    layer_ranges,
    local_kv_heads,
    split_ranges,
)

pytestmark = pytest.mark.cpu_test

DOCUMENT = list(range(100, 150))  # 50 prompt tokens
LAYERS, HEADS, HEAD_SIZE = 12, 12, 64


def _publish(store, key="doc0", tokens=DOCUMENT, heads=HEADS):
    kv = torch.zeros(LAYERS, 2, len(tokens), heads, HEAD_SIZE, dtype=torch.bfloat16)
    return write_document(store, key, tokens, kv)


def test_write_document_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError, match="invalid document key"):
        _publish(tmp_path, key="../escape")
    with pytest.raises(ValueError, match="KV holds 51 tokens"):
        write_document(
            tmp_path,
            "doc0",
            DOCUMENT,
            torch.zeros(2, 2, 51, 1, 4, dtype=torch.bfloat16),
        )
    _publish(tmp_path)
    with pytest.raises(FileExistsError):
        _publish(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["doc0"]


def test_staged_reader_reads_back_one_ranks_heads(tmp_path):
    """A rank's heads of a token range, read through small reused buffers, are
    exactly that slice of the published K/V."""
    kv = torch.randn(3, 2, len(DOCUMENT), 8, 16).to(torch.bfloat16)
    write_document(tmp_path, "doc0", DOCUMENT, kv)
    document = read_document(tmp_path, "doc0")
    assert document.prompt_token_ids == tuple(DOCUMENT)
    assert (document.num_layers, document.num_kv_heads) == (3, 8)
    fd = os.open(tmp_path / "doc0" / "kv.safetensors", os.O_RDONLY)
    size = int.from_bytes(os.pread(fd, 8, 0), "little")
    header = json.loads(os.pread(fd, size, 8))
    heads = local_kv_heads(8, 4, rank=1, world=2)
    reader = StagedReader(chunk_bytes=1000, depth=2)
    for i in range(3):
        entry = header[f"layers.{i}"]
        check_layer(entry, [2, 8, len(DOCUMENT), 16], torch.bfloat16)
        ranges = layer_ranges(entry, 8 + size, heads, 7, 41)
        pieces = split_ranges(ranges, reader.chunk_bytes)
        assert len(pieces) > 2  # so buffers are reused
        read = bytearray()
        for buffer, data in reader.read(fd, pieces):
            read += data.numpy().tobytes()
            reader.release(buffer)
        expected = kv[i, :, 7:41, 4:8].permute(0, 2, 1, 3).contiguous()
        assert bytes(read) == expected.view(torch.uint8).numpy().tobytes()
    os.close(fd)


def test_split_ranges():
    # Adjacent ranges merge; pieces never exceed the buffer size.
    assert split_ranges([(0, 10), (10, 5), (30, 20)], 8) == [
        [(0, 8)],
        [(8, 7), (30, 1)],
        [(31, 8)],
        [(39, 8)],
        [(47, 3)],
    ]
    assert split_ranges([(0, 8), (8, 8)], 16) == [[(0, 16)]]


@pytest.mark.parametrize(
    "num_kv_heads, world, expected",
    [
        (8, 2, [range(0, 4), range(4, 8)]),  # split
        (2, 4, [range(0, 1), range(0, 1), range(1, 2), range(1, 2)]),  # replicated
        (1, 2, [range(0, 1), range(0, 1)]),
    ],
)
def test_local_kv_heads(num_kv_heads, world, expected):
    local = max(1, num_kv_heads // world)
    assert [local_kv_heads(num_kv_heads, local, r, world) for r in range(world)] == (
        expected
    )
