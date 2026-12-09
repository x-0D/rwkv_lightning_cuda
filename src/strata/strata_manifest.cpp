#include "rwkv/strata/strata_manifest.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata {
namespace {

class Parser {
 public:
  Parser(const std::string& text, std::string* error) : text_(text), error_(error) {}

  std::shared_ptr<JsonValue> run() {
    skip_ws();
    auto value = parse_value(0);
    if (value == nullptr) return nullptr;
    skip_ws();
    if (pos_ != text_.size()) {
      fail("trailing characters after JSON document");
      return nullptr;
    }
    return value;
  }

 private:
  static constexpr int kMaxDepth = 64;

  void skip_ws() {
    while (pos_ < text_.size()) {
      const char c = text_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool fail(const std::string& message) {
    if (error_ != nullptr && error_->empty()) {
      *error_ = message + " (at byte " + std::to_string(pos_) + ")";
    }
    return false;
  }

  std::shared_ptr<JsonValue> parse_value(int depth) {
    if (depth > kMaxDepth) {
      fail("JSON nesting too deep");
      return nullptr;
    }
    skip_ws();
    if (pos_ >= text_.size()) {
      fail("unexpected end of input");
      return nullptr;
    }
    const char c = text_[pos_];
    if (c == '{') return parse_object(depth);
    if (c == '[') return parse_array(depth);
    if (c == '"') {
      auto node = std::make_shared<JsonValue>();
      node->type = JsonValue::Type::String;
      if (!parse_string(&node->string)) return nullptr;
      return node;
    }
    if (c == 't' || c == 'f') {
      auto node = std::make_shared<JsonValue>();
      node->type = JsonValue::Type::Bool;
      if (text_.compare(pos_, 4, "true") == 0) {
        node->boolean = true;
        pos_ += 4;
        return node;
      }
      if (text_.compare(pos_, 5, "false") == 0) {
        node->boolean = false;
        pos_ += 5;
        return node;
      }
      fail("bad boolean literal");
      return nullptr;
    }
    if (c == 'n' && text_.compare(pos_, 4, "null") == 0) {
      auto node = std::make_shared<JsonValue>();
      node->type = JsonValue::Type::Null;
      pos_ += 4;
      return node;
    }
    // number (integers and decimals)
    {
      const std::size_t begin = pos_;
      if (c == '-' || c == '+') ++pos_;
      bool digits = false;
      while (pos_ < text_.size()) {
        const char d = text_[pos_];
        if (d >= '0' && d <= '9') {
          digits = true;
          ++pos_;
        } else if (d == '.' || d == 'e' || d == 'E' || d == '-' || d == '+') {
          ++pos_;
        } else {
          break;
        }
      }
      if (!digits) {
        fail("expected number");
        return nullptr;
      }
      auto node = std::make_shared<JsonValue>();
      node->type = JsonValue::Type::Number;
      node->number = std::strtod(text_.c_str() + begin, nullptr);
      return node;
    }
  }

  bool parse_string(std::string* out) {
    if (pos_ >= text_.size() || text_[pos_] != '"') {
      fail("expected string");
      return false;
    }
    ++pos_;
    out->clear();
    while (pos_ < text_.size()) {
      const char c = text_[pos_++];
      if (c == '"') return true;
      if (c != '\\') {
        out->push_back(c);
        continue;
      }
      if (pos_ >= text_.size()) {
        fail("truncated escape");
        return false;
      }
      const char esc = text_[pos_++];
      switch (esc) {
        case '"': out->push_back('"'); break;
        case '\\': out->push_back('\\'); break;
        case '/': out->push_back('/'); break;
        case 'b': out->push_back('\b'); break;
        case 'f': out->push_back('\f'); break;
        case 'n': out->push_back('\n'); break;
        case 'r': out->push_back('\r'); break;
        case 't': out->push_back('\t'); break;
        case 'u': {
          unsigned code = 0;
          if (pos_ + 4 > text_.size()) {
            fail("truncated unicode escape");
            return false;
          }
          for (int i = 0; i < 4; ++i) {
            const char hex = text_[pos_++];
            code <<= 4;
            if (hex >= '0' && hex <= '9') {
              code |= static_cast<unsigned>(hex - '0');
            } else if (hex >= 'a' && hex <= 'f') {
              code |= static_cast<unsigned>(hex - 'a' + 10);
            } else if (hex >= 'A' && hex <= 'F') {
              code |= static_cast<unsigned>(hex - 'A' + 10);
            } else {
              fail("bad unicode escape");
              return false;
            }
          }
          // encode as UTF-8 (BMP only; surrogate pairs are not needed for
          // the manifest schema)
          if (code < 0x80) {
            out->push_back(static_cast<char>(code));
          } else if (code < 0x800) {
            out->push_back(static_cast<char>(0xC0 | (code >> 6)));
            out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
          } else {
            out->push_back(static_cast<char>(0xE0 | (code >> 12)));
            out->push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
          }
          break;
        }
        default:
          fail("unknown escape");
          return false;
      }
    }
    fail("unterminated string");
    return false;
  }

  std::shared_ptr<JsonValue> parse_object(int depth) {
    ++pos_;  // '{'
    auto node = std::make_shared<JsonValue>();
    node->type = JsonValue::Type::Object;
    skip_ws();
    if (pos_ < text_.size() && text_[pos_] == '}') {
      ++pos_;
      return node;
    }
    while (pos_ < text_.size()) {
      skip_ws();
      std::string key;
      if (!parse_string(&key)) return nullptr;
      skip_ws();
      if (pos_ >= text_.size() || text_[pos_] != ':') {
        fail("expected ':' in object");
        return nullptr;
      }
      ++pos_;
      auto value = parse_value(depth + 1);
      if (value == nullptr) return nullptr;
      node->object.emplace(std::move(key), std::move(value));
      skip_ws();
      if (pos_ < text_.size() && text_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < text_.size() && text_[pos_] == '}') {
        ++pos_;
        return node;
      }
      fail("expected ',' or '}' in object");
      return nullptr;
    }
    fail("unterminated object");
    return nullptr;
  }

  std::shared_ptr<JsonValue> parse_array(int depth) {
    ++pos_;  // '['
    auto node = std::make_shared<JsonValue>();
    node->type = JsonValue::Type::Array;
    skip_ws();
    if (pos_ < text_.size() && text_[pos_] == ']') {
      ++pos_;
      return node;
    }
    while (pos_ < text_.size()) {
      auto value = parse_value(depth + 1);
      if (value == nullptr) return nullptr;
      node->array.push_back(std::move(value));
      skip_ws();
      if (pos_ < text_.size() && text_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < text_.size() && text_[pos_] == ']') {
        ++pos_;
        return node;
      }
      fail("expected ',' or ']' in array");
      return nullptr;
    }
    fail("unterminated array");
    return nullptr;
  }

  const std::string& text_;
  std::string* error_;
  std::size_t pos_ = 0;
};

const JsonValue* as_object(const JsonValue* value, const char* what, std::string* error) {
  if (value == nullptr || value->type != JsonValue::Type::Object) {
    if (error != nullptr && error->empty()) {
      *error = std::string("expected object for ") + what;
    }
    return nullptr;
  }
  return value;
}

bool read_int(const JsonValue* value, int* out) {
  if (value == nullptr || value->type != JsonValue::Type::Number) return false;
  *out = static_cast<int>(std::llround(value->number));
  return true;
}

bool read_int64(const JsonValue* value, int64_t* out) {
  if (value == nullptr || value->type != JsonValue::Type::Number) return false;
  *out = static_cast<int64_t>(std::llround(value->number));
  return true;
}

bool read_string(const JsonValue* value, std::string* out) {
  if (value == nullptr || value->type != JsonValue::Type::String) return false;
  *out = value->string;
  return true;
}

bool read_int_vector(const JsonValue* value, std::vector<int>* out) {
  if (value == nullptr || value->type != JsonValue::Type::Array) return false;
  out->clear();
  for (const auto& item : value->array) {
    int entry = 0;
    if (!read_int(item.get(), &entry)) return false;
    out->push_back(entry);
  }
  return true;
}

bool parse_model_section(const JsonValue* section, const char* what, std::string* name,
                         int* d, int* layers, int* f, int* heads, int* vocab,
                         std::string* error) {
  const JsonValue* obj = as_object(section, what, error);
  if (obj == nullptr) return false;
  if (!read_string(obj->find("name"), name) || !read_int(obj->find("d"), d) ||
      !read_int(obj->find("layers"), layers) || !read_int(obj->find("f"), f) ||
      !read_int(obj->find("heads"), heads) || !read_int(obj->find("vocab"), vocab)) {
    if (error != nullptr && error->empty()) {
      *error = std::string("incomplete model section ") + what;
    }
    return false;
  }
  return true;
}

}  // namespace

std::shared_ptr<JsonValue> json_parse(const std::string& text, std::string* error) {
  if (error != nullptr) error->clear();
  Parser parser(text, error);
  return parser.run();
}

bool parse_manifest(const JsonValue& meta, StrataManifest* out, std::string* error) {
  if (error != nullptr) error->clear();
  if (meta.type != JsonValue::Type::Object) {
    if (error != nullptr && error->empty()) *error = "manifest must be an object";
    return false;
  }
  // __metadata__ values arrive as JSON-encoded strings (safetensors keeps the
  // metadata as a string map); decode them once, like tools/strata_surgery.
  JsonValue decoded;
  decoded.type = JsonValue::Type::Object;
  for (const auto& entry : meta.object) {
    if (entry.second->type == JsonValue::Type::String) {
      auto inner = json_parse(entry.second->string, nullptr);
      decoded.object.emplace(entry.first, inner != nullptr ? inner : entry.second);
    } else {
      decoded.object.emplace(entry.first, entry.second);
    }
  }
  const JsonValue& manifest = decoded;
  if (!read_string(manifest.find("magic"), &out->magic)) {
    if (error != nullptr && error->empty()) *error = "manifest lacks magic";
    return false;
  }
  const JsonValue* version = manifest.find("version");
  if (version == nullptr || version->type != JsonValue::Type::Number) {
    if (error != nullptr && error->empty()) *error = "manifest lacks version";
    return false;
  }
  out->version = static_cast<int>(std::llround(version->number));
  if (!parse_model_section(manifest.find("backbone"), "backbone", &out->backbone_name,
                           &out->backbone_d, &out->backbone_layers, &out->backbone_f,
                           &out->backbone_heads, &out->backbone_vocab, error)) {
    return false;
  }
  if (!parse_model_section(manifest.find("donor"), "donor", &out->donor_name, &out->donor_d,
                           &out->donor_layers, &out->donor_f, &out->donor_heads,
                           &out->donor_vocab, error)) {
    return false;
  }
  if (!read_int(manifest.find("experts"), &out->experts)) {
    if (error != nullptr && error->empty()) *error = "manifest lacks experts";
    return false;
  }
  const JsonValue* calibrated = manifest.find("calibrated");
  out->calibrated = calibrated != nullptr && calibrated->type == JsonValue::Type::Bool &&
                    calibrated->boolean;
  if (!read_int_vector(manifest.find("group_sizes"), &out->group_sizes)) {
    if (error != nullptr && error->empty()) *error = "manifest lacks group_sizes";
    return false;
  }
  if (!read_int_vector(manifest.find("group_bounds"), &out->group_bounds)) {
    if (error != nullptr && error->empty()) *error = "manifest lacks group_bounds";
    return false;
  }
  const JsonValue* bands = manifest.find("bands");
  if (bands == nullptr || bands->type != JsonValue::Type::Array) {
    if (error != nullptr && error->empty()) *error = "manifest lacks bands";
    return false;
  }
  out->bands.clear();
  for (const auto& item : bands->array) {
    const JsonValue* entry = as_object(item.get(), "band entry", error);
    if (entry == nullptr) return false;
    StrataBand band;
    if (!read_int(entry->find("backbone_layer"), &band.backbone_layer) ||
        !read_int(entry->find("donor_begin"), &band.donor_begin) ||
        !read_int(entry->find("donor_end"), &band.donor_end)) {
      if (error != nullptr && error->empty()) *error = "incomplete band entry";
      return false;
    }
    out->bands.push_back(band);
  }
  const JsonValue* budget = as_object(manifest.find("budget"), "budget", error);
  if (budget == nullptr) return false;
  read_int64(budget->find("backbone_params"), &out->budget_backbone_params);
  read_int64(budget->find("expert_slice_params"), &out->budget_expert_slice_params);
  read_int64(budget->find("active_params"), &out->budget_active_params);
  read_int64(budget->find("gate_params"), &out->budget_gate_params);
  read_int64(budget->find("pack_params"), &out->budget_pack_params);
  return true;
}

bool validate_manifest(const StrataManifest& m, std::string* error) {
  auto reject = [&](const std::string& why) {
    if (error != nullptr && error->empty()) *error = why;
    return false;
  };
  if (m.magic != "strata-pack") return reject("bad magic");
  if (m.version != 1) return reject("unsupported manifest version");
  if (m.backbone_d <= 0 || m.backbone_d > m.donor_d) {
    return reject("backbone width must be positive and within the donor width");
  }
  if (m.backbone_layers <= 0 || m.backbone_layers > m.donor_layers) {
    return reject("band count must be positive and within the donor layers");
  }
  if (m.donor_f <= 0 || m.donor_d <= 0 || m.donor_layers <= 0) {
    return reject("donor geometry must be positive");
  }
  if (m.experts <= 0) return reject("experts must be positive");
  if (static_cast<int>(m.group_sizes.size()) != m.experts) {
    return reject("group_sizes length must equal experts");
  }
  int64_t total = 0;
  for (const int size : m.group_sizes) {
    if (size <= 0) return reject("group sizes must be positive");
    total += size;
  }
  if (total != m.donor_f) return reject("group_sizes must partition the donor f axis");
  if (static_cast<int>(m.group_bounds.size()) != m.experts + 1) {
    return reject("group_bounds length must be experts + 1");
  }
  if (m.group_bounds.front() != 0 ||
      m.group_bounds.back() != m.donor_f) {
    return reject("group_bounds must cover the donor f axis");
  }
  for (std::size_t i = 1; i < m.group_bounds.size(); ++i) {
    if (m.group_bounds[i] <= m.group_bounds[i - 1]) {
      return reject("group_bounds must be increasing");
    }
  }
  if (static_cast<int>(m.bands.size()) != m.backbone_layers) {
    return reject("bands table must have one entry per backbone layer");
  }
  for (std::size_t l = 0; l < m.bands.size(); ++l) {
    const StrataBand& band = m.bands[l];
    if (band.backbone_layer != static_cast<int>(l)) {
      return reject("bands table backbone_layer mismatch");
    }
    if (band.donor_begin >= band.donor_end || band.donor_begin < 0 ||
        band.donor_end > m.donor_layers) {
      return reject("band donor range invalid");
    }
    if (l > 0 && band.donor_begin != m.bands[l - 1].donor_end) {
      return reject("bands must tile the donor layers");
    }
  }
  if (m.bands.front().donor_begin != 0 || m.bands.back().donor_end != m.donor_layers) {
    return reject("bands must cover the donor layers");
  }
  return true;
}

bool parse_safetensors_header(const JsonValue& header, StrataManifest* manifest,
                              std::vector<TensorRange>* tensors, std::string* error) {
  if (header.type != JsonValue::Type::Object) {
    if (error != nullptr && error->empty()) *error = "safetensors header must be an object";
    return false;
  }
  const JsonValue* meta = header.find("__metadata__");
  if (meta == nullptr) {
    if (error != nullptr && error->empty()) *error = "pack header lacks __metadata__";
    return false;
  }
  if (!parse_manifest(*meta, manifest, error)) return false;
  tensors->clear();
  for (const auto& entry : header.object) {
    if (entry.first == "__metadata__") continue;
    const JsonValue* rec = as_object(entry.second.get(), entry.first.c_str(), error);
    if (rec == nullptr) return false;
    TensorRange range;
    range.name = entry.first;
    if (!read_string(rec->find("dtype"), &range.dtype)) {
      if (error != nullptr && error->empty()) *error = entry.first + ": missing dtype";
      return false;
    }
    const JsonValue* shape = rec->find("shape");
    if (shape == nullptr || shape->type != JsonValue::Type::Array) {
      if (error != nullptr && error->empty()) *error = entry.first + ": missing shape";
      return false;
    }
    for (const auto& dim : shape->array) {
      int64_t value = 0;
      if (!read_int64(dim.get(), &value)) {
        if (error != nullptr && error->empty()) *error = entry.first + ": bad shape";
        return false;
      }
      range.shape.push_back(value);
    }
    const JsonValue* offsets = rec->find("data_offsets");
    if (offsets == nullptr || offsets->type != JsonValue::Type::Array ||
        offsets->array.size() != 2) {
      if (error != nullptr && error->empty()) *error = entry.first + ": bad data_offsets";
      return false;
    }
    int64_t start = 0;
    int64_t end = 0;
    if (!read_int64(offsets->array[0].get(), &start) ||
        !read_int64(offsets->array[1].get(), &end) || start < 0 || end < start) {
      if (error != nullptr && error->empty()) *error = entry.first + ": bad data_offsets";
      return false;
    }
    range.start = static_cast<std::uint64_t>(start);
    range.end = static_cast<std::uint64_t>(end);
    tensors->push_back(std::move(range));
  }
  return true;
}

std::pair<int, int> band_of(const StrataManifest& m, int backbone_layer) {
  for (const StrataBand& band : m.bands) {
    if (band.backbone_layer == backbone_layer) {
      return {band.donor_begin, band.donor_end};
    }
  }
  return {-1, -1};
}

std::int64_t cache_slot_bytes(int channels, int max_group_size) {
  // key [g, C] + value [C, g] float16, 2 bytes per element
  return 2LL * channels * max_group_size * 2;
}

std::int64_t cache_slot_count(std::int64_t cache_bytes, int channels, int max_group_size) {
  const std::int64_t per = cache_slot_bytes(channels, max_group_size);
  if (per <= 0 || cache_bytes <= 0) return 0;
  return cache_bytes / per;
}

}  // namespace strata
