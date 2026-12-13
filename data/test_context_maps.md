# Test context maps

Position = how far into the context the line sits (0% = start, 100% = end, right before the question).
Local questions: answers near 100%. Long-range: answers near 0%.


## lmcache_eviction (test, 9628 tokens)


### eviction.py (240 lines, tokens 0-1786)

- `class EvictionPolicy:` — line 21, 2%
- `def support_isolation(self) -> bool:` — line 32, 2%
- `def persistence_type(self) -> PersistenceType:` — line 46, 4%
- `def name(self) -> str:` — line 51, 4%
- `def capture(self) -> Mapping[str, object]:` — line 60, 5%
- `def restore(self, state: Mapping[str, object]) -> None:` — line 73, 6%
- `def register_eviction_destination(self, destination: EvictionDestination):` — line 83, 6%
- `def on_keys_created(self, keys: list[ObjectKey]):` — line 94, 7%
- `def on_keys_reserved(self, keys: list[ObjectKey]) -> None:` — line 103, 8%
- `def on_keys_touched(self, keys: list[ObjectKey]):` — line 115, 9%
- `def on_keys_removed(self, keys: list[ObjectKey]):` — line 125, 10%
- `def get_eviction_actions(` — line 135, 10%
- `class L1EvictionPolicy(L1ManagerListener):` — line 175, 14%
- `def __init__(self, policy: EvictionPolicy):` — line 183, 14%
- `def policy(self) -> EvictionPolicy:` — line 187, 14%
- `def on_l1_keys_reserved_read(self, keys: list[ObjectKey]):` — line 191, 15%
- `def on_l1_keys_read_finished(self, keys: list[ObjectKey]):` — line 195, 15%
- `def on_l1_keys_reserved_write(self, keys: list[ObjectKey]) -> None:` — line 200, 15%
- `def on_l1_keys_write_finished(self, keys: list[ObjectKey]) -> None:` — line 205, 16%
- `def on_l1_keys_deleted_by_manager(self, keys: list[ObjectKey]):` — line 208, 16%
- `def on_l1_keys_finish_write_and_reserve_read(self, keys: list[ObjectKey]):` — line 211, 16%
- `def on_l1_keys_accessed(self, keys: list[ObjectKey]):` — line 214, 17%
- `class L2EvictionPolicy(L2AdapterListener):` — line 218, 17%
- `def __init__(self, policy: EvictionPolicy):` — line 226, 17%
- `def policy(self) -> EvictionPolicy:` — line 230, 18%
- `def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]):` — line 233, 18%
- `def on_l2_keys_accessed(self, keys: list[ObjectKey]):` — line 236, 18%
- `def on_l2_keys_deleted(self, keys: list[ObjectKey]):` — line 239, 18%

### eviction_policy/__init__.py (33 lines, tokens 1786-2009)


### eviction_policy/arc.py (340 lines, tokens 2009-4827)

- `class ARCEvictionPolicy(EvictionPolicy):` — line 18, 22%
- `def __init__(` — line 43, 25%
- `def register_eviction_destination(self, destination: EvictionDestination) -> None:` — line 65, 26%
- `def on_keys_created(self, keys: list[ObjectKey]) -> None:` — line 75, 27%
- `def on_keys_reserved(self, keys: list[ObjectKey]) -> None:` — line 105, 30%
- `def on_keys_touched(self, keys: list[ObjectKey]) -> None:` — line 132, 32%
- `def on_keys_removed(self, keys: list[ObjectKey]) -> None:` — line 148, 34%
- `def get_eviction_actions(` — line 170, 36%
- `def get_num_tracked_keys(self) -> int:` — line 251, 42%
- `def get_debug_state(self) -> dict[str, object]:` — line 256, 43%
- `def _next_eligible(` — line 268, 44%
- `def _admit_ghost_hit(self, key: ObjectKey) -> bool:` — line 282, 45%
- `def _retire(self, key: ObjectKey) -> None:` — line 302, 47%
- `def _remove_key(self, key: ObjectKey) -> None:` — line 310, 48%
- `def _adaptation_delta(` — line 317, 48%
- `def _trim_ghost_lists(self) -> None:` — line 323, 49%
- `def _resident_size(self) -> int:` — line 336, 50%
- `def _tracked_size(self) -> int:` — line 339, 50%

### eviction_policy/factory.py (38 lines, tokens 4827-5169)

- `def CreateEvictionPolicy(eviction_config: EvictionConfig) -> EvictionPolicy:` — line 15, 52%

### eviction_policy/fifo.py (26 lines, tokens 5169-5388)

- `class FIFOEvictionPolicy(LRUEvictionPolicy):` — line 11, 55%
- `def on_keys_touched(self, keys: list[ObjectKey]):` — line 21, 56%

### eviction_policy/isolated_lru.py (259 lines, tokens 5388-7496)

- `class IsolatedLRUEvictionPolicy(EvictionPolicy):` — line 36, 59%
- `def support_isolation(self) -> bool:` — line 49, 60%
- `def __init__(` — line 52, 60%
- `def register_eviction_destination(self, destination: EvictionDestination) -> None:` — line 73, 62%
- `def on_keys_created(self, keys: list[ObjectKey]) -> None:` — line 78, 63%
- `def on_keys_touched(self, keys: list[ObjectKey]) -> None:` — line 95, 64%
- `def on_keys_removed(self, keys: list[ObjectKey]) -> None:` — line 104, 65%
- `def get_eviction_actions(` — line 118, 66%
- `def get_num_tracked_keys(self, cache_salt: str | None = None) -> int:` — line 197, 73%
- `def get_tracked_salts(self) -> list[str]:` — line 205, 73%
- `def persistence_type(self) -> PersistenceType:` — line 211, 74%
- `def name(self) -> str:` — line 217, 74%
- `def capture(self) -> Mapping[str, object]:` — line 221, 75%
- `def restore(self, state: Mapping[str, object]) -> None:` — line 239, 76%

### eviction_policy/lru.py (244 lines, tokens 7496-9284)

- `class LRUEvictionPolicy(EvictionPolicy):` — line 20, 79%
- `def __init__(` — line 38, 81%
- `def register_eviction_destination(self, destination: EvictionDestination):` — line 61, 82%
- `def on_keys_created(self, keys: list[ObjectKey]):` — line 72, 83%
- `def on_keys_touched(self, keys: list[ObjectKey]):` — line 94, 85%
- `def on_keys_removed(self, keys: list[ObjectKey]):` — line 112, 86%
- `def get_eviction_actions(` — line 128, 88%
- `def get_num_tracked_keys(self) -> int:` — line 206, 94%
- `def get_eviction_candidates(self, count: int) -> list[ObjectKey]:` — line 220, 95%

### eviction_policy/noop.py (50 lines, tokens 9284-9628)

- `class NoOpEvictionPolicy(EvictionPolicy):` — line 22, 98%
- `def register_eviction_destination(self, destination: EvictionDestination):` — line 32, 99%
- `def on_keys_created(self, keys: list[ObjectKey]):` — line 35, 99%
- `def on_keys_touched(self, keys: list[ObjectKey]):` — line 38, 99%
- `def on_keys_removed(self, keys: list[ObjectKey]):` — line 41, 99%
- `def get_eviction_actions(` — line 44, 100%

## lmcache_l1_manager (test, 20633 tokens)


### l1_manager/base.py (1435 lines, tokens 0-11519)

- `MAX_READ_LOCK_COUNT = 128` — line 41, 2%
- `def next_l1_manager_id() -> int:` — line 44, 2%
- `def validate_read_locks(read_locks: int) -> int:` — line 53, 2%
- `class L1ObjectState:` — line 80, 3%
- `def l1_mgr_synchronized(func):` — line 106, 4%
- `def wrapper(self: "BaseL1Manager", *args, **kwargs):` — line 111, 4%
- `def _l1_usage_ratio_or_zero(target: "BaseL1Manager | None") -> float:` — line 118, 5%
- `def _l1_staging_bytes_or_zero(target: "BaseL1Manager | None") -> int:` — line 132, 5%
- `def _l1_quarantined_bytes_or_zero(target: "BaseL1Manager | None") -> int:` — line 139, 5%
- `class BaseL1Manager(L1ManagerInterface):` — line 149, 6%
- `def __init__(` — line 208, 8%
- `def l1_manager_id(self) -> int:` — line 286, 11%
- `def backend_type(self) -> L1BackendType:` — line 292, 11%
- `def get_memory_tags(self) -> MemoryTags:` — line 302, 12%
- `def register_listener(self, listener: L1ManagerListener) -> None:` — line 309, 12%
- `def unregister_listener(self, listener: L1ManagerListener) -> None:` — line 318, 12%
- `def reserve_read(` — line 325, 13%
- `def unsafe_read(` — line 372, 14%
- `def finish_read(` — line 410, 16%
- `def reserve_write(` — line 506, 20%
- `def finish_write(` — line 630, 25%
- `def finish_write_and_reserve_read(` — line 704, 27%
- `def delete(` — line 790, 31%
- `def finish_write_and_delete(` — line 854, 33%
- `def touch_keys(self, keys: list[ObjectKey]):` — line 895, 35%
- `def clear(self, force: bool = False) -> None:` — line 912, 35%
- `def is_key_evictable(self, key: ObjectKey) -> bool:` — line 999, 39%
- `def get_memory_usage(self) -> tuple[int, int]:` — line 1024, 40%
- `def get_staging_memory_usage(self) -> int:` — line 1037, 40%
- `def get_quarantined_memory_usage(self) -> int:` — line 1051, 41%
- `def track_prefetch_locked(self, keys: list[ObjectKey]) -> None:` — line 1066, 41%
- `def get_prefetch_locked_bytes(self) -> int:` — line 1086, 42%
- `def get_capacity_bytes(self) -> int:` — line 1104, 43%
- `def get_l1_memory_desc(self) -> L1MemoryDesc | None:` — line 1115, 43%
- `def config(self) -> L1ManagerConfig:` — line 1125, 44%
- `def close(self) -> None:` — line 1129, 44%
- `def report_status(self) -> dict:` — line 1156, 45%
- `def get_object_state(self, key: ObjectKey) -> L1ObjectState | None:` — line 1204, 47%
- `def memcheck(self) -> bool:` — line 1218, 47%
- `def _get_staging(self, key: ObjectKey, tag: str) -> L1ObjectState | None:` — line 1242, 48%
- `def _put_staging(self, key: ObjectKey, tag: str, entry: L1ObjectState) -> None:` — line 1249, 49%
- `def _pop_staging(self, key: ObjectKey, tag: str) -> L1ObjectState:` — line 1255, 49%
- `def _take_staging(` — line 1268, 49%
- `def _discard_or_quarantine_staging(` — line 1304, 51%
- `def _reclaim_staging(self, key: ObjectKey, force: bool) -> int:` — line 1341, 52%
- `def _report_read_reserved(self, keys: list[ObjectKey]) -> None:` — line 1380, 54%
- `def _report_staging_gone(self, keys: list[ObjectKey]) -> None:` — line 1391, 54%
- `def _free_and_report_deleted(` — line 1402, 55%
- `def _object_meta(self, memory_obj: MemoryObj) -> L1ObjectMeta:` — line 1421, 55%
- `def _observations(` — line 1426, 55%

### api.py (1057 lines, tokens 11519-20633)

- `_OBJECT_KEY_HASH_ATTR = "_hash_value"` — line 30, 57%
- `CHUNK_SIZE_TAG = "chunk_size"` — line 33, 57%
- `FULL_ATTENTION_WINDOW_CHUNKS = -1` — line 51, 58%
- `_VALID_FETCHING_POLICIES = frozenset(get_args(FetchingPolicy))` — line 55, 58%
- `UNFULL_CHUNK_ATTRIBUTE = "_lmcache_internal.unfull_chunk"` — line 57, 58%
- `def _lookup_kv_ranks(` — line 63, 58%
- `def _get_object_identity_tags(` — line 96, 60%
- `class Tier(str, enum.Enum):` — line 107, 60%
- `class L1BackendType(str, enum.Enum):` — line 120, 61%
- `class MemorySegment(str, enum.Enum):` — line 133, 61%
- `class MemoryResidency(str, enum.Enum):` — line 157, 62%
- `class MemoryTags:` — line 178, 63%
- `class ShardReplicationDesc:` — line 195, 64%
- `def __post_init__(self) -> None:` — line 224, 65%
- `def num_object_groups(self) -> int:` — line 235, 66%
- `def tp_replicas(self, object_group_idx: int) -> int:` — line 239, 66%
- `def dcp_shards(self, object_group_idx: int) -> int:` — line 246, 66%
- `def num_kv_readers(self, object_group_idx: int) -> int:` — line 253, 66%
- `DEFAULT_SHARD_REPLICATION_DESC = ShardReplicationDesc()` — line 262, 67%
- `class PrefetchLockMode(enum.Enum):` — line 267, 67%
- `class PrefetchPriority(enum.Enum):` — line 281, 68%
- `class ModuleMemoryCapacity:` — line 296, 68%
- `class CapacitySnapshot:` — line 318, 69%
- `class ObjectKey:` — line 333, 70%
- `def __init__(` — line 350, 70%
- `def __hash__(self) -> int:` — line 428, 74%
- `def __getstate__(self) -> dict[str, object]:` — line 447, 75%
- `def chunk_hash(self) -> bytes:` — line 462, 75%
- `def model_name(self) -> str:` — line 467, 75%
- `def cache_salt(self) -> str:` — line 472, 76%
- `def kv_rank(self) -> int:` — line 477, 76%
- `def object_group_id(self) -> int:` — line 482, 76%
- `def to_encoded_object_key(self) -> "EncodedObjectKey":` — line 486, 76%
- `def IntHash2Bytes(chunk_hash: int) -> bytes:` — line 498, 77%
- `def Bytes2IntHash(chunk_hash: bytes) -> int:` — line 503, 77%
- `def ComputeKVRank(` — line 508, 77%
- `def WorldSizeFromKVRank(kv_rank: int) -> int:` — line 561, 79%
- `class EncodedObjectKey:` — line 574, 80%
- `def __post_init__(self) -> None:` — line 592, 81%
- `def to_object_key(self) -> ObjectKey:` — line 596, 81%
- `class KeyEntry:` — line 614, 81%
- `class KeyListPage:` — line 623, 82%
- `class GroupedObjectKeys:` — line 635, 82%
- `def __post_init__(self) -> None:` — line 662, 83%
- `class PrefetchTaskSpec:` — line 676, 84%
- `def __post_init__(self) -> None:` — line 713, 86%
- `def group_size(self) -> int:` — line 729, 86%
- `def group_layout_descs(self) -> dict[int, MemoryLayoutDesc]:` — line 734, 87%
- `class PrefetchHandle:` — line 740, 87%
- `class PrefetchResult:` — line 766, 88%
- `def __post_init__(self) -> None:` — line 798, 89%
- `def l1_hit_count(self) -> int:` — line 808, 90%
- `def l2_hit_count(self) -> int:` — line 813, 90%
- `def get_kv_worker_ids(world_size: int, tp_replicas: int, dcp_shards: int) -> list[int]:` — line 818, 90%
- `def get_request_tags(` — line 837, 91%
- `def is_unfull_chunk(key: "ObjectKey") -> bool:` — line 869, 92%
- `def is_l1_only(key: "ObjectKey") -> bool:` — line 884, 93%
- `def ipc_key_to_object_keys(` — line 898, 93%
- `def ipc_key_to_grouped_object_keys(` — line 967, 96%

## lmcache_memory (test, 11300 tokens)


### memory_management.py (1489 lines, tokens 0-11300)

- `def _get_cached_ubyte_array_type(num_bytes: int) -> type[ctypes.Array[ctypes.c_ubyte]]:` — line 47, 3%
- `def synchronized(lock_attr_name):` — line 61, 4%
- `def decorator(method):` — line 67, 4%
- `def wrapper(self, *args, **kwargs):` — line 69, 5%
- `class FreeBlock:` — line 80, 5%
- `def can_be_coalesced(self, succ: "FreeBlock") -> bool:` — line 86, 6%
- `class PinnedAllocFree:` — line 91, 6%
- `def alloc(self) -> int:` — line 99, 7%
- `def free(self, ptr: int) -> None:` — line 103, 7%
- `def _resolve_pinned_alloc_free(` — line 108, 7%
- `def _read_hugepage_info() -> Optional[Tuple[int, int, int]]:` — line 171, 11%
- `def _allocate_cpu_memory(` — line 193, 13%
- `def _free_cpu_memory(` — line 244, 16%
- `def pinned_pool_segment_bytes(size: int) -> Optional[int]:` — line 263, 18%
- `def _allocate_gpu_memory(` — line 280, 19%
- `class TensorMemoryObj(MemoryObj):` — line 297, 20%
- `def __init__(` — line 302, 20%
- `def __del__(self):` — line 332, 22%
- `def invalidate(self):` — line 350, 24%
- `def is_valid(self):` — line 353, 24%
- `def get_size(self) -> int:` — line 356, 24%
- `def set_used_size(self, n: int) -> None:` — line 361, 24%
- `def get_shape(self) -> torch.Size:` — line 392, 26%
- `def get_dtype(self) -> torch.dtype:` — line 395, 27%
- `def get_shapes(self) -> list[torch.Size]:` — line 399, 27%
- `def get_dtypes(self) -> list[torch.dtype]:` — line 403, 27%
- `def get_memory_format(self) -> MemoryFormat:` — line 407, 27%
- `def get_physical_size(self) -> int:` — line 411, 28%
- `def ref_count_up(self):` — line 414, 28%
- `def ref_count_down(self):` — line 418, 28%
- `def get_ref_count(self) -> int:` — line 438, 29%
- `def get_num_tokens(self) -> int:` — line 442, 30%
- `def pin(self) -> bool:` — line 447, 30%
- `def unpin(self) -> bool:` — line 452, 30%
- `def metadata(self) -> MemoryObjMetadata:` — line 478, 32%
- `def tensor(self) -> Optional[torch.Tensor]:` — line 483, 32%
- `def byte_array(self) -> memoryview:` — line 504, 34%
- `def data_ptr(self) -> int:` — line 535, 36%
- `def is_pinned(self) -> bool:` — line 539, 36%
- `def can_evict(self) -> bool:` — line 543, 36%
- `def raw_tensor(self) -> Optional[torch.Tensor]:` — line 551, 37%
- `def get_tensor(self, index: int) -> Optional[torch.Tensor]:` — line 557, 37%
- `def parent(self) -> Optional["MemoryAllocatorInterface"]:` — line 571, 38%
- `class BytesBufferMemoryObj(MemoryObj):` — line 575, 39%
- `def __init__(self, raw_bytes: bytes, metadata: Optional[MemoryObjMetadata] = None):` — line 580, 39%
- `def invalidate(self):` — line 596, 40%
- `def is_valid(self):` — line 599, 40%
- `def get_size(self) -> int:` — line 602, 40%
- `def get_shape(self) -> torch.Size:` — line 605, 41%
- `def get_dtype(self) -> Optional[torch.dtype]:` — line 608, 41%
- `def get_shapes(self) -> list[torch.Size]:` — line 611, 41%
- `def get_dtypes(self) -> list[torch.dtype]:` — line 614, 41%
- `def get_memory_format(self) -> MemoryFormat:` — line 617, 41%
- `def get_physical_size(self) -> int:` — line 620, 42%
- `def pin(self) -> bool:` — line 623, 42%
- `def unpin(self) -> bool:` — line 627, 42%
- `def ref_count_up(self):` — line 641, 43%
- `def ref_count_down(self):` — line 644, 43%
- `def get_ref_count(self) -> int:` — line 647, 43%
- `def get_num_tokens(self) -> int:` — line 650, 44%
- `def metadata(self) -> MemoryObjMetadata:` — line 655, 44%
- `def tensor(self) -> Optional[torch.Tensor]:` — line 659, 44%
- `def byte_array(self) -> bytes:` — line 666, 45%
- `def data_ptr(self) -> int:` — line 670, 45%
- `def is_pinned(self) -> bool:` — line 676, 45%
- `def can_evict(self) -> bool:` — line 680, 46%
- `def raw_tensor(self) -> Optional[torch.Tensor]:` — line 688, 46%
- `def get_tensor(self, index: int) -> Optional[torch.Tensor]:` — line 694, 47%
- `def parent(self) -> Optional["MemoryAllocatorInterface"]:` — line 697, 47%
- `class GDSMemoryObject(MemoryObj):` — line 703, 47%
- `def __init__(self, metadata: MemoryObjMetadata) -> None:` — line 712, 48%
- `def slab_offset(self) -> int:` — line 717, 48%
- `def invalidate(self) -> None:` — line 721, 48%
- `def is_valid(self) -> bool:` — line 724, 49%
- `def get_size(self) -> int:` — line 727, 49%
- `def get_shape(self) -> torch.Size:` — line 730, 49%
- `def get_dtype(self) -> Optional[torch.dtype]:` — line 733, 49%
- `def get_shapes(self) -> list[torch.Size]:` — line 736, 49%
- `def get_dtypes(self) -> list[torch.dtype]:` — line 743, 50%
- `def get_memory_format(self) -> MemoryFormat:` — line 750, 50%
- `def get_physical_size(self) -> int:` — line 753, 51%
- `def ref_count_up(self) -> None:` — line 756, 51%
- `def ref_count_down(self) -> None:` — line 761, 51%
- `def get_ref_count(self) -> int:` — line 766, 51%
- `def get_num_tokens(self) -> int:` — line 771, 52%
- `def pin(self) -> bool:` — line 776, 52%
- `def unpin(self) -> bool:` — line 779, 52%
- `def metadata(self) -> MemoryObjMetadata:` — line 783, 53%
- `def tensor(self) -> Optional[torch.Tensor]:` — line 787, 53%
- `def byte_array(self) -> bytes:` — line 791, 53%
- `def data_ptr(self) -> int:` — line 799, 54%
- `def is_pinned(self) -> bool:` — line 807, 54%
- `def can_evict(self) -> bool:` — line 811, 54%
- `def raw_tensor(self) -> Optional[torch.Tensor]:` — line 815, 55%
- `def get_tensor(self, index: int) -> Optional[torch.Tensor]:` — line 818, 55%
- `def parent(self) -> Optional["MemoryAllocatorInterface"]:` — line 821, 55%
- `class PendingRead(Protocol):` — line 834, 56%
- `def is_finished(self) -> bool:` — line 837, 56%
- `def succeeded(self) -> bool:` — line 841, 56%
- `class BorrowedMemoryObj(MemoryObj):` — line 850, 57%
- `def __init__(self, metadata: MemoryObjMetadata) -> None:` — line 862, 58%
- `def is_bound(self) -> bool:` — line 871, 58%
- `def is_remote(self) -> bool:` — line 876, 59%
- `def bind(` — line 881, 59%
- `def lease(self) -> Lease:` — line 915, 61%
- `def source(self) -> str:` — line 922, 62%
- `def read_many(` — line 927, 62%
- `def replace_lease(self, lease: Lease) -> None:` — line 950, 64%
- `def release(self) -> None:` — line 955, 64%
- `def same_bytes(self, other: "BorrowedMemoryObj") -> bool:` — line 963, 65%
- `def invalidate(self) -> None:` — line 973, 65%
- `def is_valid(self) -> bool:` — line 977, 66%
- `def get_size(self) -> int:` — line 981, 66%
- `def get_physical_size(self) -> int:` — line 985, 66%
- `def get_shape(self) -> torch.Size:` — line 989, 66%
- `def get_shapes(self) -> list[torch.Size]:` — line 993, 67%
- `def get_dtypes(self) -> list[torch.dtype]:` — line 1004, 67%
- `def get_memory_format(self) -> MemoryFormat:` — line 1015, 68%
- `def get_num_tokens(self) -> int:` — line 1019, 68%
- `def pin(self) -> bool:` — line 1023, 69%
- `def unpin(self) -> bool:` — line 1029, 69%
- `def ref_count_up(self) -> None:` — line 1035, 70%
- `def ref_count_down(self) -> None:` — line 1040, 70%
- `def get_ref_count(self) -> int:` — line 1045, 70%
- `def metadata(self) -> MemoryObjMetadata:` — line 1051, 71%
- `def is_pinned(self) -> bool:` — line 1056, 71%
- `def can_evict(self) -> bool:` — line 1061, 71%
- `def parent(self) -> None:` — line 1065, 72%
- `def tensor(self) -> None:` — line 1072, 72%
- `def raw_tensor(self) -> None:` — line 1077, 72%
- `def get_tensor(self, index: int) -> None:` — line 1081, 73%
- `def byte_array(self) -> bytes:` — line 1086, 73%
- `def data_ptr(self) -> int:` — line 1095, 74%
- `class AddressManager:` — line 1104, 74%
- `def __init__(` — line 1130, 76%
- `def compute_aligned_size(self, raw_size: int) -> int:` — line 1167, 78%
- `def _can_merge_with_prev(` — line 1179, 79%
- `def _can_merge_with_succ(` — line 1187, 80%
- `def _starts_segment(self, address: int) -> bool:` — line 1195, 80%
- `def _split_at_segments(self, start: int, size: int) -> list[FreeBlock]:` — line 1199, 81%
- `def _coalesce(` — line 1212, 81%
- `def allocate(self, size: int) -> tuple[int, int]:` — line 1248, 84%
- `def batched_allocate(self, size: int, batch_size: int) -> list[tuple[int, int]]:` — line 1304, 88%
- `def free(self, address: int, size: int):` — line 1392, 93%
- `def sbrk(self, size: int):` — line 1415, 95%
- `def get_heap_size(self) -> int:` — line 1433, 96%
- `def get_free_size(self) -> int:` — line 1442, 97%
- `def check_consistency(self) -> bool:` — line 1451, 97%
- `_CORE_EXPORTS = [` — line 1473, 99%

## lmcache_l2_storage (test, 12180 tokens)


### base.py (650 lines, tokens 0-5217)

- `class AdapterUsage:` — line 42, 3%
- `def usage_fraction(self) -> float:` — line 73, 5%
- `class L2AdapterInterface(ABC):` — line 85, 6%
- `def __init__(self, max_capacity_bytes: int = 0) -> None:` — line 126, 8%
- `def get_store_event_fd(self) -> int:` — line 162, 11%
- `def get_lookup_and_lock_event_fd(self) -> int:` — line 177, 12%
- `def get_load_event_fd(self) -> int:` — line 192, 13%
- `def submit_store_task(` — line 211, 14%
- `def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:` — line 236, 16%
- `def submit_lookup_and_lock_task(` — line 253, 17%
- `def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:` — line 275, 18%
- `def submit_unlock(` — line 295, 19%
- `def submit_load_task(` — line 319, 21%
- `def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:` — line 345, 23%
- `def get_memory_tags(self) -> MemoryTags:` — line 369, 24%
- `def register_listener(self, listener: L2AdapterListener) -> None:` — line 384, 25%
- `def set_backend_identity(self, name: str, shared: bool = False) -> None:` — line 388, 26%
- `def submit_touch(self, keys: list[ObjectKey]) -> None:` — line 408, 27%
- `def _notify_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:` — line 416, 27%
- `def _record_stored_bytes(self, keys: list[ObjectKey], sizes: list[int]) -> None:` — line 426, 28%
- `def _publish_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:` — line 445, 29%
- `def _notify_keys_accessed(self, keys: list[ObjectKey]) -> None:` — line 461, 30%
- `def _notify_keys_deleted(self, keys: list[ObjectKey], sizes: list[int]) -> None:` — line 477, 31%
- `def supports_global_eviction(self) -> bool:` — line 538, 35%
- `def delete(self, keys: list[ObjectKey]) -> None:` — line 557, 37%
- `def list_l2_keys(` — line 573, 38%
- `def get_usage(self) -> AdapterUsage:` — line 597, 39%
- `def close(self) -> None:` — line 629, 41%
- `def report_status(self) -> dict:` — line 640, 42%

### fs_l2_adapter.py (915 lines, tokens 5217-12180)

- `_DIRECT_IO_REFUSED_ERRNOS = frozenset({errno.EINVAL, errno.EOPNOTSUPP})` — line 63, 47%
- `def _device_logical_block_size(path: Path) -> int:` — line 66, 47%
- `def _buffer_is_aligned(` — line 90, 48%
- `def _write_full(fd: int, buf: Union[bytearray, memoryview, bytes]) -> None:` — line 109, 50%
- `def _readinto_full(` — line 124, 51%
- `async def _async_readinto_full(` — line 148, 52%
- `class FSL2AdapterConfig(L2AdapterConfigBase):` — line 163, 53%
- `def __init__(` — line 173, 54%
- `def from_dict(cls, d: dict) -> "FSL2AdapterConfig":` — line 200, 55%
- `def help(cls) -> str:` — line 223, 57%
- `class FSL2Adapter(L2AdapterInterface):` — line 239, 58%
- `def __init__(self, config: FSL2AdapterConfig):` — line 260, 59%
- `def get_store_event_fd(self) -> int:` — line 326, 63%
- `def get_lookup_and_lock_event_fd(self) -> int:` — line 329, 63%
- `def get_load_event_fd(self) -> int:` — line 332, 64%
- `def submit_store_task(` — line 339, 64%
- `def pop_completed_store_tasks(` — line 353, 65%
- `def submit_lookup_and_lock_task(` — line 372, 66%
- `def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:` — line 384, 67%
- `def submit_unlock(self, keys: list[ObjectKey]) -> None:` — line 388, 67%
- `def submit_load_task(` — line 397, 68%
- `def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:` — line 411, 69%
- `def report_status(self) -> dict:` — line 419, 69%
- `def delete(self, keys: list[ObjectKey]) -> None:` — line 433, 70%
- `def get_memory_tags(self) -> MemoryTags:` — line 469, 72%
- `def close(self) -> None:` — line 476, 73%
- `async def _stop_tasks():` — line 477, 73%
- `def _run_event_loop(self) -> None:` — line 508, 75%
- `def _get_next_task_id(self) -> L2TaskId:` — line 512, 75%
- `def _key_to_path(self, key: ObjectKey) -> Path:` — line 517, 75%
- `async def _key_exists_on_disk(` — line 520, 75%
- `def _key_to_file_and_tmp_path(self, key: ObjectKey) -> tuple[Path, Path]:` — line 533, 76%
- `def _odirect_usable(` — line 551, 77%
- `def _warn_refused(self, op: str, file_path: Path, e: OSError) -> None:` — line 570, 78%
- `def _read_with_odirect(` — line 582, 79%
- `def _write_with_odirect(` — line 617, 81%
- `def _store_keys_sync(` — line 649, 83%
- `def _store_batches(` — line 701, 87%
- `async def _execute_store(` — line 723, 88%
- `async def _execute_lookup(` — line 761, 90%
- `async def _execute_load(` — line 778, 91%
- `async def _execute_delete(` — line 869, 97%
- `async def _delete_one(key: ObjectKey) -> tuple[ObjectKey, int] | None:` — line 875, 98%
- `def _create_fs_adapter(` — line 907, 100%

## faiss_clustering (test_ood, 8604 tokens)


### Clustering.h (268 lines, tokens 0-2108)

- `struct ClusteringParameters {` — line 22, 2%
- `struct ClusteringIterationStats {` — line 88, 8%
- `struct Clustering : ClusteringParameters {` — line 108, 10%
- `struct Clustering1D : Clustering {` — line 191, 17%
- `struct ProgressiveDimClusteringParameters : ClusteringParameters {` — line 201, 18%
- `struct ProgressiveDimIndexFactory {` — line 209, 19%
- `struct ProgressiveDimClustering : ProgressiveDimClusteringParameters {` — line 229, 21%

### Clustering.cpp (647 lines, tokens 2108-6843)

- `void Clustering::post_process_centroids() {` — line 36, 28%
- `void Clustering1D::train_exact(idx_t n, const float* x) {` — line 500, 67%
- `Index* ProgressiveDimIndexFactory::operator()(int dim) {` — line 559, 72%
- `void copy_columns(idx_t n, idx_t d1, const float* src, idx_t d2, float* dest) {` — line 574, 73%

### IndexFlat.h (259 lines, tokens 6843-8604)

- `struct IndexFlat : IndexFlatCodes {` — line 21, 81%
- `struct IndexFlatIP : IndexFlat {` — line 87, 86%
- `struct IndexFlatL2 : IndexFlat {` — line 92, 87%
- `struct IndexFlatPanorama : IndexFlat {` — line 114, 89%
- `struct IndexFlatL2Panorama : IndexFlatPanorama {` — line 191, 95%
- `struct IndexFlatIPPanorama : IndexFlatPanorama {` — line 204, 96%
- `struct IndexFlat1D : IndexFlatL2 {` — line 222, 97%

## faiss_ivf (test_ood, 20725 tokens)


### IndexIVF.h (691 lines, tokens 0-5814)

- `struct Level1Quantizer {` — line 30, 1%
- `struct SearchParametersIVF : SearchParameters {` — line 96, 4%
- `struct InvertedListScanner;` — line 142, 6%
- `struct IndexIVFStats;` — line 143, 6%
- `struct CodePacker;` — line 144, 6%
- `struct IndexIVFInterface : Level1Quantizer {` — line 146, 6%
- `struct IndexIVF : Index, IndexIVFInterface {` — line 236, 10%
- `struct RangeQueryResult;` — line 551, 22%
- `struct InvertedListScanner {` — line 557, 23%
- `struct IndexIVFStats {` — line 652, 26%

### IndexIVF.cpp (1858 lines, tokens 5814-20725)

- `size_t Level1Quantizer::coarse_code_size() const {` — line 251, 38%
- `void Level1Quantizer::encode_listno(idx_t list_no, uint8_t* code) const {` — line 261, 38%
- `idx_t Level1Quantizer::decode_listno(const uint8_t* code) const {` — line 271, 39%
- `void IndexIVF::add(idx_t n, const float* x) {` — line 314, 40%
- `void IndexIVF::add_with_ids(idx_t n, const float* x, const idx_t* xids) {` — line 318, 40%
- `void IndexIVF::add_sa_codes(idx_t n, const uint8_t* codes, const idx_t* xids) {` — line 326, 41%
- `void IndexIVF::make_direct_map(bool b) {` — line 417, 44%
- `void IndexIVF::set_direct_map_type(DirectMap::Type type) {` — line 425, 45%
- `void IndexIVF::reconstruct(idx_t key, float* recons) const {` — line 1172, 73%
- `void IndexIVF::reconstruct_n(idx_t i0, idx_t ni, float* recons) const {` — line 1189, 74%
- `bool IndexIVF::check_ids_sorted() const {` — line 1208, 75%
- `size_t IndexIVF::sa_code_size() const {` — line 1232, 76%
- `void IndexIVF::sa_encode(idx_t n, const float* x, uint8_t* bytes) const {` — line 1237, 76%
- `void IndexIVF::reset() {` — line 1388, 82%
- `size_t IndexIVF::remove_ids(const IDSelector& sel) {` — line 1394, 82%
- `void IndexIVF::update_vectors(int n, const idx_t* new_ids, const float* x) {` — line 1400, 82%
- `void IndexIVF::train_ex(idx_t n, const void* x, NumericType numeric_type) {` — line 1491, 86%
- `void IndexIVF::train_encoded(idx_t n, const uint8_t* x, const Index* codec) {` — line 1521, 87%
- `void IndexIVF::train(idx_t n, const float* x) {` — line 1546, 88%
- `idx_t IndexIVF::train_encoder_num_vectors() const {` — line 1581, 89%
- `void IndexIVF::check_compatible_for_merge(const Index& otherIndex) const {` — line 1597, 90%
- `void IndexIVF::merge_from(Index& otherIndex, idx_t add_id) {` — line 1623, 91%
- `CodePacker* IndexIVF::get_CodePacker() const {` — line 1632, 91%
- `void IndexIVF::replace_invlists(InvertedLists* il, bool own) {` — line 1636, 91%
- `void IndexIVFStats::reset() {` — line 1671, 93%
- `void IndexIVFStats::add(const IndexIVFStats& other) {` — line 1675, 93%
- `void InvertedListScanner::set_list(idx_t list_no_in, float /* coarse_dis */) {` — line 1737, 95%
