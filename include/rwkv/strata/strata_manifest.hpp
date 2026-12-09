#pragma once
// Strata-MoE pack manifest: minimal JSON subset parser + structural checks.
//
// A pack is a safetensors file whose header JSON carries a `__metadata__`
// object (the Strata manifest, schema v1 — see tools/strata_spec.py) next to
// the expert/gate tensor records. This header exposes:
//   * a small JSON parser (objects, arrays, strings, numbers, bools) sized
//     for safetensors headers;
//   * manifest parsing + validation that mirrors tools/strata_spec.py;
//   * tensor byte-range extraction so the runtime can stream slices from the
//     pack file on demand;
//   * the expert-cache slot accounting used by the CUDA runtime.
//
// CPU-only: no CUDA headers, so the CPU test suite links this directly.

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata {

struct JsonValue {
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  double number = 0.0;
  std::string string;
  std::vector<std::shared_ptr<JsonValue>> array;
  std::map<std::string, std::shared_ptr<JsonValue>> object;

  const JsonValue* find(const char* key) const {
    const auto it = object.find(key);
    return it == object.end() ? nullptr : it->second.get();
  }
};

/// Parse a JSON document; returns nullptr and fills `error` on failure.
std::shared_ptr<JsonValue> json_parse(const std::string& text, std::string* error);

struct StrataBand {
  int backbone_layer = 0;
  int donor_begin = 0;
  int donor_end = 0;
};

struct TensorRange {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::uint64_t start = 0;  // byte offset from payload start
  std::uint64_t end = 0;
};

struct StrataManifest {
  int version = 0;
  std::string magic;
  std::string backbone_name;
  int backbone_d = 0;
  int backbone_layers = 0;
  int backbone_f = 0;
  int backbone_heads = 0;
  int backbone_vocab = 0;
  std::string donor_name;
  int donor_d = 0;
  int donor_layers = 0;
  int donor_f = 0;
  int donor_heads = 0;
  int donor_vocab = 0;
  int experts = 0;
  bool calibrated = false;
  std::vector<int> group_sizes;
  std::vector<int> group_bounds;
  std::vector<StrataBand> bands;
  std::int64_t budget_backbone_params = 0;
  std::int64_t budget_expert_slice_params = 0;
  std::int64_t budget_active_params = 0;
  std::int64_t budget_gate_params = 0;
  std::int64_t budget_pack_params = 0;
};

/// Parse the manifest out of a `__metadata__` JSON object.
bool parse_manifest(const JsonValue& meta, StrataManifest* out, std::string* error);

/// Structural checks mirroring tools/strata_spec.validate_manifest.
bool validate_manifest(const StrataManifest& manifest, std::string* error);

/// Parse a full safetensors header: manifest from `__metadata__` plus every
/// tensor record's byte range (offsets relative to the payload start).
bool parse_safetensors_header(const JsonValue& header, StrataManifest* manifest,
                              std::vector<TensorRange>* tensors, std::string* error);

/// Donor layers hosted by a backbone layer; {-1, -1} when the layer is absent.
std::pair<int, int> band_of(const StrataManifest& manifest, int backbone_layer);

/// Number of expert cache slots for a GPU byte budget. One slot holds the
/// key+value pair of the largest group in float16.
std::int64_t cache_slot_count(std::int64_t cache_bytes, int channels, int max_group_size);

/// Bytes of one cache slot in float16 (key [g, C] + value [C, g], 2 B/elem).
std::int64_t cache_slot_bytes(int channels, int max_group_size);

}  // namespace strata
