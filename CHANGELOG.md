# Release notes

## 2.0.0

The wire format is unchanged: PSE1 v1.0.0 blocks and frames encode and decode
as before. This release removes unused public surface after the code cleanup,
so callers must rebuild against the new headers.

### Breaking API changes

- Removed the unused CPU capability bits `ZPSE_CPU_AVX512`, `ZPSE_CPU_NEON`
  and `ZPSE_CPU_SCALAR`, and the unused helpers
  `zpse_inv_transpose8_64B` and `zpse_predict_lane_delta_64B`, from
  `include/zpse/vector.h`.
- Removed `ZpseSegmentDirEntry` from `include/zpse/types.h`.
- Removed unused fields and scratch regions from `ZpseDecoder` and
  `ZpseEncoder`. Context sizes changed; recompile all callers.
- Removed the unused `value`, `nzero` and always-zero `flags` fields from
  `ZpsePageInfo` in `include/zpse/pagefast.h`.
- Removed the always-zero `tile_directory_size` and `reserved` fields from
  `ZpseSegmentHeader` in `include/zpse/types.h`. The wire header is unchanged.
- Removed the non-hint `zpse_block_at` and `zpse_frame_seek` wrappers. Use
  `zpse_block_at_ex` and `zpse_frame_seek_ex` with `dec_flags` set to 0 for
  the same result.
- Removed unused tuning and branch-hint macros from public headers.

### Fixes and tests

- Public headers now compile alone in C11 and in C++17.
- Added a header compile check to the test runners.
- Added multi-threaded CLI smoke coverage.
- Added a fixed text fixture for the FLAT7 ratio gate.
- Added sanitizer coverage to the Linux test workflow.
