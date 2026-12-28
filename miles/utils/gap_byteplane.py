# SPDX-License-Identifier: Apache-2.0
"""Keep existing TPU delta imports bound to the shared TBD1 codec."""

from tpu_weight_sync.delta import codec as _compat

_MAX_META_BYTES = _compat._MAX_META_BYTES
_MAX_U32 = _compat._MAX_U32
DEFAULT_MAX_PAYLOAD_BYTES = _compat.DEFAULT_MAX_PAYLOAD_BYTES
DEFAULT_ZSTD_LEVEL = _compat.DEFAULT_ZSTD_LEVEL
ENCODING_FULL_RAW = _compat.ENCODING_FULL_RAW
ENCODING_GAP_BP_ZSTD1 = _compat.ENCODING_GAP_BP_ZSTD1
ENCODING_UNCHANGED = _compat.ENCODING_UNCHANGED
FULL_BASE_VERSION = _compat.FULL_BASE_VERSION
GAP_HEADER_STRUCT = _compat.GAP_HEADER_STRUCT
HEADER_STRUCT = _compat.HEADER_STRUCT
MAGIC = _compat.MAGIC
META_LEN_STRUCT = _compat.META_LEN_STRUCT
MSG_RELAY_DONE = _compat.MSG_RELAY_DONE
MSG_RELAY_SHARD = _compat.MSG_RELAY_SHARD
MSG_SHARD = _compat.MSG_SHARD
MSG_SYNC_DONE = _compat.MSG_SYNC_DONE
RELAY_HOPS_STRUCT = _compat.RELAY_HOPS_STRUCT
SYNC_DONE_STRUCT = _compat.SYNC_DONE_STRUCT
adler32_u32 = _compat.adler32_u32
apply_gap_bp_raw = _compat.apply_gap_bp_raw
apply_gap_byteplane_zstd = _compat.apply_gap_byteplane_zstd
decode_shard_payload = _compat.decode_shard_payload
decompress_gap_byteplane_zstd = _compat.decompress_gap_byteplane_zstd
encode_gap_byteplane_zstd = _compat.encode_gap_byteplane_zstd
encode_gap_byteplane_zstd_fused_ptr = _compat.encode_gap_byteplane_zstd_fused_ptr
encode_shard_header = _compat.encode_shard_header
encode_shard_payload = _compat.encode_shard_payload
is_equal_u8 = _compat.is_equal_u8
pack_frame_prefix = _compat.pack_frame_prefix
prewarm_c_codec = _compat.prewarm_c_codec
read_exact_into = _compat.read_exact_into
read_frame = _compat.read_frame
stream_id_from_bytes = _compat.stream_id_from_bytes
stream_id_to_bytes = _compat.stream_id_to_bytes
write_frame = _compat.write_frame
write_frame_prepacked = _compat.write_frame_prepacked
