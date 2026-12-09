#pragma once
// Strata-MoE CUDA runtime: routed residual experts for the g1m backbone.
//
// Owns the pack file handle, the gate tables (float16, uploaded once), and an
// LRU cache of expert slices in float16. Per backbone layer the engine calls
// `add_expert_residual` after the dense channel-mix output has been produced:
// the runtime routes every row to one expert per donor layer of the band and
// accumulates `value' @ relu^2(key' @ ln2_out)` into the residual stream.
//
// Cache policy: a slot holds one expert slice (key'+value', float16). Before
// a band runs, every (donor layer, group) slice of that band is made resident
// (LRU eviction otherwise), so kernels always see a valid slot table. The
// slot count comes from `--strata-expert-gpu-mib` (see
// `strata::cache_slot_count`).

#include <cstdio>
#include <memory>
#include <string>

#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"
#include "rwkv/strata/strata_manifest.hpp"

namespace strata {

struct SlotEntry {
  const half* key;
  const half* value;
};

class StrataRuntime {
 public:
  /// Opens the pack, parses + validates the manifest and every expert/gate
  /// tensor, uploads the gates. Must be constructed on the backend device.
  /// `expected_backbone_d` must match the manifest (guards against serving
  /// the wrong pack with the wrong model).
  StrataRuntime(const std::string& pack_path, int cache_mib, int expected_backbone_d);
  ~StrataRuntime();

  StrataRuntime(const StrataRuntime&) = delete;
  StrataRuntime& operator=(const StrataRuntime&) = delete;

  const StrataManifest& manifest() const { return manifest_; }

  /// Routed residual for `backbone_layer`: one expert per donor layer of the
  /// band, per row. Accumulates into `cmix_out` (rows x channels, float16).
  void add_expert_residual(cudaStream_t stream, int rows, int backbone_layer,
                           const half* ln2_out, half* cmix_out);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  const StrataManifest manifest_;
};

}  // namespace strata
