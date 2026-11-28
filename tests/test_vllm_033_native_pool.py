# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Real vLLM 0.33 metadata with elastic allocation replaced by a CPU ledger.

Run separately from suites that install process-wide vLLM stubs. This tests
the mixin, not activation gates, native VMM, or Mamba scheduler wrappers.
"""

from __future__ import annotations

import importlib
from importlib.metadata import version
import sys
import types

import pytest


@pytest.fixture
def pool_factory(monkeypatch):
    if not version("vllm").startswith("0.33."):
        pytest.skip("requires installed vLLM 0.33 classes")
    native = importlib.import_module("vllm.v1.core.block_pool")
    assert native.__file__ and "site-packages/vllm/" in native.__file__
    from kvcached.integration.vllm.native_block_pool import NativeBlockPoolMixin
    from kvcached.integration.vllm import patches

    interface = types.ModuleType("kvcached.integration.vllm.interfaces")
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    monkeypatch.setattr(importlib.import_module("kvcached.integration.vllm"),
                        "interfaces", interface, raising=False)

    def make(*, caching=True, events=False, cap=-1, lookahead=0, size=8):
        physical = PhysicalPool(size)
        interface.get_kv_cache_manager = lambda *a, **kw: physical
        target = types.ModuleType("_033_cpu_elastic_pool")
        target.BlockPool = native.BlockPool
        target.KVCacheBlock = native.KVCacheBlock
        patch = patches.ElasticBlockPoolPatch()
        # Generate the existing elastic class through its known composition
        # branch, without changing version gates or replacing native classes.
        # Activation/version selection is deliberately outside this unit test.
        patch.detected_version = (
            "0.33.0" if getattr(patches, "EXPERIMENTAL_VLLM_033", False)
            else "0.30.0"
        )
        assert patch.inject_elastic_block_pool(target)
        assert issubclass(target.ElasticBlockPool, NativeBlockPoolMixin)
        assert issubclass(target.ElasticBlockPool, native.BlockPool)
        pool = target.ElasticBlockPool(
            num_gpu_blocks=size, block_size=16, cell_size=32, num_layers=1,
            enable_caching=caching, enable_kv_cache_events=events,
            max_cached_blocks=cap, hash_block_size=4,
            num_hash_lookahead_tokens=lookahead,
        )
        return pool, physical

    yield make
    import torch
    assert not torch.cuda.is_initialized(), "metadata tests must not initialize CUDA"


class PhysicalPool:
    """Only a block ledger; never creates a tensor or native allocator."""

    def __init__(self, size):
        self.free_ids = list(range(1, size))
        self.allocated = set()
        self.block_mem_size = 512
        self.page_size = 2048
        self.page_allocator = object()

    def alloc(self, count):
        if count > len(self.free_ids):
            return None
        ids, self.free_ids = self.free_ids[:count], self.free_ids[count:]
        self.allocated.update(ids)
        return ids

    def free(self, ids):
        for bid in ids:
            assert bid in self.allocated, "wrong pool or duplicate physical free"
            self.allocated.remove(bid)
            self.free_ids.append(bid)

    def available_size(self):
        return len(self.free_ids)

    def get_page_occupancy(self, pages):
        return {p: sum(bid // 4 == p for bid in self.allocated | {0}) for p in pages}


def request():
    return types.SimpleNamespace(
        block_hashes=[b"a", b"b", b"c", b"d", b"e", b"f"],
        all_token_ids=list(range(24)), session_id="033-cpu", lora_request=None,
        mm_features=[], cache_salt=None, prompt_embeds=None,
    )


@pytest.mark.parametrize("caching", [False, True])
def test_block_ownership_including_null(pool_factory, caching):
    pool, _ = pool_factory(caching=caching)
    assert pool.num_hash_lookahead_tokens == 0
    assert all(block.pool is pool for block in pool.blocks)
    assert pool.null_block is pool.blocks[0] and pool.null_block.is_null
    block, = pool.get_new_blocks(1)
    assert block.pool is pool


@pytest.mark.parametrize("lookahead", [0, 3])
def test_full_partial_and_reused_events_match_native(pool_factory, lookahead):
    from vllm.v1.core.block_pool import BlockPool
    pool, _ = pool_factory(events=True, lookahead=lookahead)
    reference = BlockPool(8, True, hash_block_size=4,
                          enable_kv_cache_events=True,
                          num_hash_lookahead_tokens=lookahead)
    for candidate in (pool, reference):
        block, = candidate.get_new_blocks(1)
        candidate.cache_partial_block(request(), block, 8, 0, 16)
        candidate.cache_full_blocks(request(), [block], 0, 1, 16, 0)
        candidate.emit_cached_block_events(request(), 1, 16, 0)
    actual, expected = pool.take_events(), reference.take_events()
    assert actual == expected
    assert actual and pool.take_events() == []
    if lookahead:
        assert actual[-1].lookahead_token_ids == [[16, 17, 18]]
    else:
        assert actual[-1].lookahead_token_ids is None


def test_partial_replacement_and_promotion_remove_aliases(pool_factory):
    pool, _ = pool_factory(events=True)
    block, = pool.get_new_blocks(1)
    pool.cache_full_blocks(request(), [block], 0, 1, 16, 0)
    pool.cache_partial_block(request(), block, 8, 0, 16)
    pool.cache_partial_block(request(), block, 4, 0, 16)
    assert pool.get_cached_block(b"b", [0]) == [block]
    pool.cache_partial_block(request(), block, 12, 0, 16,
                             replace_existing_hashes=True)
    assert pool.get_cached_block(b"a", [0]) is None
    assert pool.get_cached_block(b"b", [0]) is None
    assert pool.get_cached_block(b"d", [0]) is None
    assert pool.get_cached_block(b"c", [0]) == [block]
    assert block.block_hash_num_tokens == 12
    pool.cache_full_blocks(request(), [block], 0, 1, 16, 0)
    assert pool.get_cached_block(b"c", [0]) is None
    assert pool.get_cached_block(b"d", [0]) == [block]
    assert block.block_hash_num_tokens == 16


def test_alias_eviction_preserves_duplicate_owner(pool_factory):
    from vllm.distributed.kv_events import BlockRemoved
    pool, physical = pool_factory(events=True, cap=0)
    first, second = pool.get_new_blocks(2)
    for block in (first, second):
        pool.cache_full_blocks(request(), [block], 0, 1, 16, 0)
        pool.cache_partial_block(request(), block, 8, 0, 16)
    pool.take_events()
    pool.free_blocks([first])
    assert pool.get_cached_block(b"b", [0]) == [second]
    assert pool.get_cached_block(b"d", [0]) == [second]
    assert pool.take_events() == []
    assert first.block_hash is None and first.block_id not in physical.allocated
    pool.free_blocks([second])
    events = pool.take_events()
    assert len(events) == 2 and all(isinstance(e, BlockRemoved) for e in events)
    assert not physical.allocated
    assert not pool.cached_block_hashes_by_block


def test_cow_move_retains_endpoints_until_last_reference(pool_factory):
    pool, physical = pool_factory()
    src, dst = pool.get_new_blocks(2)
    pool.cache_full_blocks(request(), [src], 0, 1, 16, 0)
    pool.cache_partial_block(request(), src, 8, 0, 16)
    pool.touch([src])  # pending copy retains the source
    pool.move_block_hashes(src, dst)
    assert src.block_hash is None
    assert pool.get_cached_block(b"b", [0]) == [dst]
    assert pool.get_cached_block(b"d", [0]) == [dst]
    pool.free_blocks([src])
    assert physical.allocated == {src.block_id, dst.block_id}
    assert pool.reset_prefix_cache() is False
    pool.free_blocks([src, dst])
    assert physical.allocated == {dst.block_id}
    assert pool.reset_prefix_cache() is True
    assert not physical.allocated


@pytest.mark.parametrize("caching", [False, True])
def test_mixed_elastic_pools_route_generator_and_repeated_references(pool_factory, caching):
    first, ledger_a = pool_factory(caching=caching)
    second, ledger_b = pool_factory(caching=caching)
    a, = first.get_new_blocks(1)
    b, = second.get_new_blocks(1)
    assert a.block_id == b.block_id  # ID collisions must not free the wrong pool
    second.touch([b])
    first.free_blocks(iter([first.null_block, b, a, b]), prepend=True)
    assert not ledger_a.allocated and not ledger_b.allocated
    assert a.ref_cnt == b.ref_cnt == 0


@pytest.mark.parametrize("caching", [False, True])
def test_native_pool_routes_deferred_free_to_elastic_owner(pool_factory, caching):
    from vllm.v1.core.block_pool import BlockPool
    pool, ledger = pool_factory(caching=caching)
    block, = pool.get_new_blocks(1)
    native = BlockPool(8, False, hash_block_size=4)
    native.free_blocks([block])
    assert block.ref_cnt == 0 and not ledger.allocated
    assert native.get_num_free_blocks() == 7


@pytest.mark.parametrize("caching", [False, True])
def test_elastic_pool_routes_foreign_native_owner(pool_factory, caching):
    from vllm.v1.core.block_pool import BlockPool
    pool, ledger = pool_factory(caching=caching)
    local, = pool.get_new_blocks(1)
    native = BlockPool(8, False, hash_block_size=4)
    foreign, = native.get_new_blocks(1)
    pool.free_blocks(iter([local, foreign]), prepend=True)
    assert local.ref_cnt == foreign.ref_cnt == 0
    assert not ledger.allocated and native.get_num_free_blocks() == 7


def test_partial_null_and_disabled_unpin_are_preserved(pool_factory):
    pool, ledger = pool_factory()
    assert pool.cache_partial_block(request(), pool.null_block, 8, 0, 16) is None
    pool.free_blocks([pool.null_block])
    assert not ledger.allocated
    with pytest.raises(NotImplementedError, match="unpinned"):
        pool.unpin_blocks([], lambda block: None)
