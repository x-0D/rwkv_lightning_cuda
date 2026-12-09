#include "strata_runtime.hpp"

#include <algorithm>
#include <cstring>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "pinned_host_buffer.hpp"

namespace strata {
namespace {

using rwkv7_fast_v4::check_cuda;
using rwkv7_server::modeling::PinnedHostBuffer;

constexpr int kMaxSharedGroup = 12288;  // 48 KiB of fp32 accumulators per block
constexpr int kGateBlockThreads = 256;
constexpr int kExpertBlockThreads = 256;

float bf16_to_float(std::uint16_t raw) {
  const std::uint32_t bits = static_cast<std::uint32_t>(raw) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

std::uint16_t float_to_f16_bits(float value) {
  // cuda_fp16.h exposes __float2half for host code as well.
  return __half_as_ushort(__float2half(value));
}

std::vector<std::uint16_t> bf16_bytes_to_f16(const std::uint8_t* data, std::size_t elements) {
  std::vector<std::uint16_t> out(elements);
  for (std::size_t i = 0; i < elements; ++i) {
    const std::uint16_t raw = static_cast<std::uint16_t>(data[2 * i]) |
                              static_cast<std::uint16_t>(static_cast<std::uint16_t>(data[2 * i + 1]) << 8);
    out[i] = float_to_f16_bits(bf16_to_float(raw));
  }
  return out;
}

std::string expert_key_name(int ell, int g) {
  return "expert." + std::to_string(ell) + "." + std::to_string(g) + ".key";
}

std::string expert_value_name(int ell, int g) {
  return "expert." + std::to_string(ell) + "." + std::to_string(g) + ".value";
}

std::string gate_name(int ell) {
  return "gate." + std::to_string(ell) + ".weight";
}

void portable_seek(FILE* file, std::uint64_t offset) {
#ifdef _WIN32
  if (_fseeki64(file, static_cast<__int64>(offset), SEEK_SET) != 0) {
#else
  if (fseeko(file, static_cast<off_t>(offset), SEEK_SET) != 0) {
#endif
    throw std::runtime_error("strata pack seek failed");
  }
}

__global__ void strata_gate_argmax_kernel(int rows, int C, int E, const half* gate_l,
                                          const half* x, int* picks) {
  // One block per row; one warp per expert.
  extern __shared__ float shared_scores[];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  const half* x_row = x + static_cast<std::size_t>(row) * C;
  for (int e = warp; e < E; e += nwarps) {
    const half* gate_row = gate_l + static_cast<std::size_t>(e) * C;
    float acc = 0.0f;
    for (int c = lane; c < C; c += 32) {
      acc += __half2float(gate_row[c]) * __half2float(x_row[c]);
    }
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) shared_scores[e] = acc;
  }
  __syncthreads();
  if (tid == 0) {
    int best = 0;
    float best_score = shared_scores[0];
    for (int e = 1; e < E; ++e) {
      if (shared_scores[e] > best_score) {
        best_score = shared_scores[e];
        best = e;
      }
    }
    picks[row] = best;
  }
}

__global__ void strata_expert_ffn_kernel(int rows, int C, const int* group_sizes, const half* x,
                                         half* out, const int* picks, const SlotEntry* table,
                                         int ell, int E) {
  // One block per row: h = relu^2(key' @ x_row) in shared memory, then
  // out_row += value' @ h. The block reads its row's slot from the table.
  extern __shared__ float shared_h[];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = nthreads >> 5;
  const int pick = picks[row];
  const int G = group_sizes[pick];
  const SlotEntry entry = table[static_cast<std::size_t>(ell) * E + pick];
  const half* key = entry.key;      // [G, C]
  const half* value = entry.value;  // [C, G]
  const half* x_row = x + static_cast<std::size_t>(row) * C;
  for (int g = warp; g < G; g += nwarps) {
    const half* key_row = key + static_cast<std::size_t>(g) * C;
    float acc = 0.0f;
    for (int c = lane; c < C; c += 32) {
      acc += __half2float(key_row[c]) * __half2float(x_row[c]);
    }
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
      const float relu = acc > 0.0f ? acc : 0.0f;
      shared_h[g] = relu * relu;
    }
  }
  __syncthreads();
  for (int c = tid; c < C; c += nthreads) {
    const half* value_row = value + static_cast<std::size_t>(c) * G;
    float acc = 0.0f;
    for (int g = 0; g < G; ++g) {
      acc += __half2float(value_row[g]) * shared_h[g];
    }
    const std::size_t index = static_cast<std::size_t>(row) * C + c;
    out[index] = __float2half(__half2float(out[index]) + acc);
  }
}

struct PairHash {
  std::size_t operator()(const std::pair<int, int>& key) const {
    return static_cast<std::size_t>(key.first) * 1000003u +
           static_cast<std::size_t>(key.second);
  }
};

}  // namespace

struct StrataRuntime::Impl {
  Impl(const std::string& pack_path, int cache_mib, int expected_backbone_d) {
    std::FILE* handle = std::fopen(pack_path.c_str(), "rb");
    if (handle == nullptr) {
      throw std::runtime_error("failed to open strata pack: " + pack_path);
    }
    file.reset(handle);
    // Parse the safetensors header: 8-byte little-endian length + JSON.
    std::uint8_t length_bytes[8];
    if (std::fread(length_bytes, 1, sizeof(length_bytes), file.get()) != sizeof(length_bytes)) {
      throw std::runtime_error("strata pack truncated header length");
    }
    std::uint64_t header_length = 0;
    for (int i = 0; i < 8; ++i) {
      header_length |= static_cast<std::uint64_t>(length_bytes[i]) << (8 * i);
    }
    if (header_length == 0 || header_length > (1u << 30)) {
      throw std::runtime_error("strata pack header length out of range");
    }
    std::string header_text(header_length, '\0');
    if (std::fread(header_text.data(), 1, header_length, file.get()) != header_length) {
      throw std::runtime_error("strata pack truncated header");
    }
    data_start = 8 + header_length;
    std::string error;
    const auto root = json_parse(header_text, &error);
    if (root == nullptr) {
      throw std::runtime_error("strata pack header JSON invalid: " + error);
    }
    std::vector<TensorRange> tensors;
    if (!parse_safetensors_header(*root, &manifest, &tensors, &error)) {
      throw std::runtime_error("strata pack manifest invalid: " + error);
    }
    if (!validate_manifest(manifest, &error)) {
      throw std::runtime_error("strata pack manifest failed validation: " + error);
    }
    if (manifest.backbone_d != expected_backbone_d) {
      throw std::runtime_error("strata pack backbone width does not match the model");
    }
    for (auto& range : tensors) {
      ranges.emplace(range.name, std::move(range));
    }

    max_group = 0;
    for (const int size : manifest.group_sizes) {
      max_group = std::max(max_group, size);
    }
    if (max_group > kMaxSharedGroup) {
      throw std::runtime_error("strata expert group exceeds the kernel shared-memory budget");
    }

    const std::size_t key_elems = static_cast<std::size_t>(max_group) * manifest.backbone_d;
    slot_elems = 2 * key_elems;
    const std::int64_t slots = cache_slot_count(
        static_cast<std::int64_t>(cache_mib) << 20, manifest.backbone_d, max_group);
    n_slots = slots > 0 ? static_cast<std::size_t>(slots) : 1;
    const std::size_t table_count =
        static_cast<std::size_t>(manifest.donor_layers) * manifest.experts;
    table.resize(table_count, what_table);
    table_host.assign(table_count, SlotEntry{nullptr, nullptr});
    pool.resize(n_slots * slot_elems, what_pool);
    picks.resize(1, what_picks);
    group_sizes_dev.resize(manifest.experts, what_group_sizes);
    staging.resize(slot_elems * sizeof(std::uint16_t));
    check_cuda(cudaMemcpy(group_sizes_dev.p, manifest.group_sizes.data(),
                          manifest.group_sizes.size() * sizeof(int), cudaMemcpyHostToDevice),
               "upload strata group sizes");

    gate_elems = static_cast<std::size_t>(manifest.donor_layers) * manifest.experts *
                 manifest.backbone_d;
    gate_stage.resize(gate_elems * sizeof(std::uint16_t));
    auto* gate_out = reinterpret_cast<std::uint16_t*>(gate_stage.p);
    const std::size_t gate_block = static_cast<std::size_t>(manifest.experts) * manifest.backbone_d;
    for (int ell = 0; ell < manifest.donor_layers; ++ell) {
      for (int g = 0; g < manifest.experts; ++g) {
        expect_tensor(expert_key_name(ell, g),
                      {manifest.group_sizes[g], manifest.backbone_d});
        expect_tensor(expert_value_name(ell, g),
                      {manifest.backbone_d, manifest.group_sizes[g]});
      }
      expect_tensor(gate_name(ell), {manifest.experts, manifest.backbone_d});
      const TensorRange& range = ranges.at(gate_name(ell));
      std::vector<std::uint8_t> raw(range.end - range.start);
      read_bytes(range, raw.data());
      const std::vector<std::uint16_t> converted =
          bf16_bytes_to_f16(raw.data(), gate_block);
      std::memcpy(gate_out + static_cast<std::size_t>(ell) * gate_block, converted.data(),
                  gate_block * sizeof(std::uint16_t));
    }
    gates.resize(gate_elems, what_gates);
    check_cuda(cudaMemcpy(gates.p, gate_stage.p, gate_elems * sizeof(half),
                          cudaMemcpyHostToDevice),
               "upload strata gate tables");
  }

  ~Impl() {
    // DeviceBuffer/PinnedHostBuffer clean themselves up; the file closes too.
  }

  void expect_tensor(const std::string& name, const std::vector<int64_t>& shape) {
    const auto it = ranges.find(name);
    if (it == ranges.end()) {
      throw std::runtime_error("strata pack lacks tensor " + name);
    }
    if (it->second.dtype != "BF16") {
      throw std::runtime_error("strata tensor " + name + " must be BF16");
    }
    if (it->second.shape != shape) {
      throw std::runtime_error("strata tensor " + name + " shape mismatch");
    }
  }

  void read_bytes(const TensorRange& range, std::uint8_t* dest) {
    portable_seek(file.get(), data_start + range.start);
    const std::size_t bytes = static_cast<std::size_t>(range.end - range.start);
    if (std::fread(dest, 1, bytes, file.get()) != bytes) {
      throw std::runtime_error("strata pack read failed for " + range.name);
    }
  }

  void ensure_band_resident(cudaStream_t stream, int donor_begin, int donor_end) {
    for (int ell = donor_begin; ell < donor_end; ++ell) {
      for (int g = 0; g < manifest.experts; ++g) {
        const auto identity = std::make_pair(ell, g);
        if (slot_of.find(identity) != slot_of.end()) continue;
        const std::size_t slot = acquire_slot(identity);
        const std::size_t key_elems =
            static_cast<std::size_t>(manifest.group_sizes[g]) * manifest.backbone_d;
        const std::size_t value_elems = key_elems;
        const TensorRange& kr = ranges.at(expert_key_name(ell, g));
        const TensorRange& vr = ranges.at(expert_value_name(ell, g));
        if (kr.end - kr.start != key_elems * 2 || vr.end - vr.start != value_elems * 2) {
          throw std::runtime_error("strata slice byte span mismatch for layer " +
                                   std::to_string(ell) + " group " + std::to_string(g));
        }
        std::vector<std::uint8_t> raw((kr.end - kr.start) + (vr.end - vr.start));
        read_bytes(kr, raw.data());
        read_bytes(vr, raw.data() + (kr.end - kr.start));
        const std::vector<std::uint16_t> converted =
            bf16_bytes_to_f16(raw.data(), key_elems + value_elems);
        std::memcpy(staging.p, converted.data(),
                    (key_elems + value_elems) * sizeof(std::uint16_t));
        half* slot_key = pool.p + slot * slot_elems;
        half* slot_value = slot_key + key_elems;
        check_cuda(cudaMemcpyAsync(slot_key, staging.p, key_elems * sizeof(half),
                                   cudaMemcpyHostToDevice, stream),
                   "upload strata expert key");
        check_cuda(cudaMemcpyAsync(slot_value,
                                   staging.p + key_elems * sizeof(std::uint16_t),
                                   value_elems * sizeof(half), cudaMemcpyHostToDevice, stream),
                   "upload strata expert value");
        table_host[slot_index(ell, g)] = SlotEntry{slot_key, slot_value};
        slot_of.emplace(identity, slot);
        lru.push_front(identity);
      }
    }
    check_cuda(cudaMemcpyAsync(table.p, table_host.data(),
                               table_host.size() * sizeof(SlotEntry),
                               cudaMemcpyHostToDevice, stream),
               "upload strata slot table");
  }

  std::size_t acquire_slot(const std::pair<int, int>& identity) {
    if (slot_of.size() < n_slots) {
      return slot_of.size();
    }
    while (!lru.empty()) {
      const auto victim = lru.back();
      lru.pop_back();
      const auto it = slot_of.find(victim);
      if (it == slot_of.end()) continue;
      const std::size_t slot = it->second;
      table_host[slot_index(victim.first, victim.second)] = SlotEntry{nullptr, nullptr};
      slot_of.erase(it);
      return slot;
    }
    throw std::runtime_error("strata expert cache exhausted");
  }

  std::size_t slot_index(int ell, int g) const {
    return static_cast<std::size_t>(ell) * manifest.experts + g;
  }

  StrataManifest manifest;
  std::unique_ptr<FILE, int (*)(FILE*)> file{nullptr, &std::fclose};
  std::uint64_t data_start = 0;
  std::unordered_map<std::string, TensorRange> ranges;
  int max_group = 0;
  std::size_t slot_elems = 0;
  std::size_t n_slots = 0;
  std::size_t gate_elems = 0;
  DeviceBuffer<half> pool;
  DeviceBuffer<half> gates;
  DeviceBuffer<SlotEntry> table;
  DeviceBuffer<int> picks;
  DeviceBuffer<int> group_sizes_dev;
  PinnedHostBuffer staging;
  PinnedHostBuffer gate_stage;
  std::vector<SlotEntry> table_host;
  std::list<std::pair<int, int>> lru;
  std::unordered_map<std::pair<int, int>, std::size_t, PairHash> slot_of;

  static constexpr const char* what_pool = "alloc strata expert pool";
  static constexpr const char* what_gates = "alloc strata gates";
  static constexpr const char* what_table = "alloc strata slot table";
  static constexpr const char* what_picks = "alloc strata picks";
  static constexpr const char* what_group_sizes = "alloc strata group sizes";
};

StrataRuntime::StrataRuntime(const std::string& pack_path, int cache_mib,
                             int expected_backbone_d)
    : impl_(std::make_unique<Impl>(pack_path, cache_mib, expected_backbone_d)),
      manifest_(impl_->manifest) {}

StrataRuntime::~StrataRuntime() = default;

const StrataManifest& StrataRuntime::manifest() const { return manifest_; }

void StrataRuntime::add_expert_residual(cudaStream_t stream, int rows, int backbone_layer,
                                        const half* ln2_out, half* cmix_out) {
  Impl& s = *impl_;
  const auto band = band_of(s.manifest, backbone_layer);
  if (band.first < 0) return;
  s.picks.resize(static_cast<std::size_t>(rows), "resize strata picks");
  s.ensure_band_resident(stream, band.first, band.second);
  const int C = s.manifest.backbone_d;
  const int E = s.manifest.experts;
  const int shared_bytes = s.max_group * static_cast<int>(sizeof(float));
  for (int ell = band.first; ell < band.second; ++ell) {
    const half* gate_l =
        s.gates.p + static_cast<std::size_t>(ell) * E * C;
    strata_gate_argmax_kernel<<<rows, kGateBlockThreads, E * sizeof(float), stream>>>(
        rows, C, E, gate_l, ln2_out, s.picks.p);
    check_cuda(cudaGetLastError(), "launch strata gate argmax");
    strata_expert_ffn_kernel<<<rows, kExpertBlockThreads, shared_bytes, stream>>>(
        rows, C, s.group_sizes_dev.p, ln2_out, cmix_out, s.picks.p, s.table.p, ell, E);
    check_cuda(cudaGetLastError(), "launch strata expert ffn");
  }
}

}  // namespace strata
