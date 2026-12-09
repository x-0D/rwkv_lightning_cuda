// CPU tests for the Strata-MoE pack manifest parser and validator.
// No CUDA required: exercises the JSON subset parser, the manifest schema
// checks, band lookup and the expert-cache slot accounting that the CUDA
// runtime relies on.

#include "rwkv/strata/strata_manifest.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

// Standalone CPU harness: this test links only the host-side manifest code
// and must build without CUDA headers (unlike test_common.hpp users).
int g_failures = 0;

void expect_true_impl(bool value, const char *expr, const char *file, int line) {
  if (!value) {
    ++g_failures;
    std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, expr);
  }
}

#define TEST_CHECK(expr) expect_true_impl(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

const char *kValidHeader = R"json({
  "__metadata__": {
    "magic": "strata-pack",
    "version": "1",
    "backbone": "{\"d\":2048,\"f\":8192,\"heads\":32,\"layers\":2,\"name\":\"rwkv7-g1m-1.5b\",\"vocab\":65536}",
    "donor": "{\"d\":4096,\"f\":16384,\"heads\":64,\"layers\":5,\"name\":\"rwkv7-g1m-13.3b\",\"vocab\":65536}",
    "experts": "16",
    "calibrated": "false",
    "group_sizes": "[1024,1024,1024,1024,1024,1024,1024,1024,1024,1024,1024,1024,1024,1024,1024,1024]",
    "group_bounds": "[0,1024,2048,3072,4096,5120,6144,7168,8192,9216,10240,11264,12288,13312,14336,15360,16384]",
    "bands": [
      {"backbone_layer":0,"donor_begin":0,"donor_end":2},
      {"backbone_layer":1,"donor_begin":2,"donor_end":5}
    ],
    "graft": "{\"embed\":\"identity_zero_pad\",\"extra_params\":0,\"extract\":\"truncate_first_d_bb\"}",
    "budget": "{\"active_params\":1782994944,\"backbone_params\":1527142400,\"expert_slice_params\":255852544,\"gate_params\":1998848,\"pack_params\":14861301760}"
  },
  "expert.0.0.key": {"dtype": "BF16", "shape": [1024, 2048], "data_offsets": [0, 4194304]},
  "gate.0.weight": {"dtype": "BF16", "shape": [16, 2048], "data_offsets": [4194304, 4833280]}
})json";

std::shared_ptr<strata::JsonValue> parse_or_fail(const std::string &text) {
  std::string error;
  auto root = strata::json_parse(text, &error);
  TEST_CHECK(root != nullptr);
  TEST_CHECK(error.empty());
  return root;
}

}  // namespace

int main() {
  // valid header parses, validates and yields consistent lookups
  {
    auto root = parse_or_fail(kValidHeader);
    strata::StrataManifest manifest;
    std::vector<strata::TensorRange> tensors;
    std::string error;
    TEST_CHECK(strata::parse_safetensors_header(*root, &manifest, &tensors, &error));
    TEST_CHECK(error.empty());
    TEST_CHECK(strata::validate_manifest(manifest, &error));
    TEST_CHECK(error.empty());
    TEST_CHECK(manifest.magic == "strata-pack");
    TEST_CHECK(manifest.experts == 16);
    TEST_CHECK(manifest.donor_layers == 5);
    TEST_CHECK(manifest.budget_active_params == 1782994944);
    TEST_CHECK(static_cast<int>(tensors.size()) == 2);
    const auto band = strata::band_of(manifest, 1);
    TEST_CHECK(band.first == 2 && band.second == 5);
    const auto missing = strata::band_of(manifest, 23);
    TEST_CHECK(missing.first == -1 && missing.second == -1);
    const auto first = strata::band_of(manifest, 0);
    TEST_CHECK(first.first == 0 && first.second == 2);
    TEST_CHECK(strata::cache_slot_bytes(2048, 1024) == 2LL * 2048 * 1024 * 2);
    TEST_CHECK(strata::cache_slot_count(512LL << 20, 2048, 1024) == 64);
    TEST_CHECK(strata::cache_slot_count(0, 2048, 1024) == 0);
  }

  // truncated / corrupt JSON rejected
  {
    std::string error;
    TEST_CHECK(strata::json_parse("{\"a\": [1, 2", &error) == nullptr);
    TEST_CHECK(!error.empty());
    TEST_CHECK(strata::json_parse("{\"a\": 1} garbage", &error) == nullptr);
    TEST_CHECK(!error.empty());
  }

  // mutated manifests rejected with a reason
  {
    auto root = parse_or_fail(kValidHeader);
    strata::StrataManifest manifest;
    std::vector<strata::TensorRange> tensors;
    std::string error;
    TEST_CHECK(strata::parse_safetensors_header(*root, &manifest, &tensors, &error));

    auto rejects = [&](strata::StrataManifest bad) {
      std::string why;
      return !strata::validate_manifest(bad, &why) && !why.empty();
    };
    {
      strata::StrataManifest bad = manifest;
      bad.magic = "nope";
      TEST_CHECK(rejects(bad));
    }
    {
      strata::StrataManifest bad = manifest;
      bad.version = 99;
      TEST_CHECK(rejects(bad));
    }
    {
      strata::StrataManifest bad = manifest;
      bad.group_sizes[0] += 1;  // no longer partitions f
      TEST_CHECK(rejects(bad));
    }
    {
      strata::StrataManifest bad = manifest;
      bad.bands[1].donor_begin = 3;  // bands no longer tile the donor layers
      TEST_CHECK(rejects(bad));
    }
    {
      strata::StrataManifest bad = manifest;
      bad.backbone_d = 8192;  // wider than the donor is rejected
      TEST_CHECK(rejects(bad));
    }
    {
      strata::StrataManifest bad = manifest;
      bad.experts = 12;
      TEST_CHECK(rejects(bad));
    }
  }

  // malformed tensor records rejected
  {
    const char *bad_header = R"json({
      "__metadata__": {"magic": "strata-pack", "version": "1"},
      "expert.0.0.key": {"dtype": "BF16", "shape": [1024], "data_offsets": [5, 2]}
    })json";
    auto root = parse_or_fail(bad_header);
    strata::StrataManifest manifest;
    std::vector<strata::TensorRange> tensors;
    std::string error;
    // manifest here is incomplete (no backbone section) -> parse fails
    TEST_CHECK(!strata::parse_safetensors_header(*root, &manifest, &tensors, &error));
    TEST_CHECK(!error.empty());
  }

  if (g_failures == 0) {
    std::printf("strata manifest test: all checks passed\n");
  }
  return g_failures == 0 ? 0 : 1;
}
