#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace supervins {

struct MnnChunkedPair {
  uint32_t offA = 0;
  uint32_t cntA = 0;
  uint32_t offB = 0;
  uint32_t cntB = 0;
  size_t orig_pair_idx = 0;
};

struct MnnDescriptorBatch {
  // Unique keyframes uploaded into this batch's compact descriptor SSBO, in upload order.
  std::vector<int> kf_ids;
  // Compact descriptor offset (in descriptor units) inside this batch's SSBO for each kf_ids[i].
  std::vector<uint32_t> kf_local_offsets;
  uint32_t total_descs = 0;
  std::vector<MnnChunkedPair> pairs;
};

/// Plans 1 or more descriptor-budgeted Vulkan MNN batches so arbitrarily large keyframe maps
/// (exceeding hardware `maxStorageBufferRange`, e.g. 128 MB on Adreno 740) stay 100% on GPU
/// without ever falling back to CPU matching.
///
/// - When the whole map fits in `max_ssbo_bytes`, returns `single_pass_whole_map = true` and leaves
///   `out_batches` empty so the caller can upload `all_descs` verbatim in one memcpy/conversion.
/// - Otherwise partitions `pairs` (sorted by KF locality) into compact batches where each batch's
///   unique referenced KF descriptors strictly satisfy `batch_descs * desc_dim * 2 <= max_ssbo_bytes`.
inline bool planMnnDescriptorBatches(
    int total_descs,
    const int* kf_desc_offsets,
    const int* kf_desc_counts,
    int desc_dim,
    uint32_t max_kp_per_kf,
    size_t max_ssbo_bytes,
    const std::vector<std::pair<int, int>>& pairs,
    bool& single_pass_whole_map,
    std::vector<MnnDescriptorBatch>& out_batches) {
  single_pass_whole_map = false;
  out_batches.clear();
  if (total_descs <= 0 || !kf_desc_offsets || !kf_desc_counts || desc_dim <= 0 || pairs.empty()) {
    return false;
  }

  const size_t bytes_per_desc = static_cast<size_t>(desc_dim) * sizeof(uint16_t);
  if (bytes_per_desc == 0u || max_ssbo_bytes < bytes_per_desc) return false;
  const size_t max_descs_per_batch = max_ssbo_bytes / bytes_per_desc;

  int max_kf = -1;
  for (const auto& pr : pairs) {
    const int ka = pr.first;
    const int kb = pr.second;
    if (ka < 0 || kb < 0) return false;
    const int offA = kf_desc_offsets[ka];
    const int cntA = kf_desc_counts[ka];
    const int offB = kf_desc_offsets[kb];
    const int cntB = kf_desc_counts[kb];
    if (offA < 0 || cntA < 0 || offB < 0 || cntB < 0) return false;
    if (static_cast<uint32_t>(cntA) > max_kp_per_kf ||
        static_cast<uint32_t>(cntB) > max_kp_per_kf) {
      return false;
    }
    if ((cntA > 0 && offA + cntA > total_descs) ||
        (cntB > 0 && offB + cntB > total_descs)) {
      return false;
    }
    if (ka > max_kf) max_kf = ka;
    if (kb > max_kf) max_kf = kb;
  }

  const size_t full_bytes = static_cast<size_t>(total_descs) * bytes_per_desc;
  if (full_bytes <= max_ssbo_bytes) {
    single_pass_whole_map = true;
    return true;
  }

  // Sort pair indices by (min(ka, kb), max(ka, kb)) so spatially/temporally adjacent pairs share
  // the same keyframes inside each GPU upload batch.
  std::vector<size_t> order(pairs.size());
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) {
    const int la = std::min(pairs[lhs].first, pairs[lhs].second);
    const int lb = std::max(pairs[lhs].first, pairs[lhs].second);
    const int ra = std::min(pairs[rhs].first, pairs[rhs].second);
    const int rb = std::max(pairs[rhs].first, pairs[rhs].second);
    if (la != ra) return la < ra;
    if (lb != rb) return lb < rb;
    return lhs < rhs;
  });

  // Per-KF sentinel table tracking local offset within the currently open batch.
  std::vector<int64_t> kf_local_off(static_cast<size_t>(max_kf + 1), -1);
  MnnDescriptorBatch cur;

  auto flush_batch = [&]() {
    if (cur.pairs.empty()) return;
    for (int kf : cur.kf_ids) {
      kf_local_off[static_cast<size_t>(kf)] = -1;
    }
    out_batches.push_back(std::move(cur));
    cur = MnnDescriptorBatch{};
  };

  for (size_t idx : order) {
    const int ka = pairs[idx].first;
    const int kb = pairs[idx].second;
    const uint32_t cntA = static_cast<uint32_t>(kf_desc_counts[ka]);
    const uint32_t cntB = static_cast<uint32_t>(kf_desc_counts[kb]);

    const size_t single_pair_need =
        (ka == kb) ? static_cast<size_t>(cntA)
                   : (static_cast<size_t>(cntA) + static_cast<size_t>(cntB));
    if (single_pair_need > max_descs_per_batch) {
      return false;
    }

    size_t add_descs = 0;
    if (kf_local_off[static_cast<size_t>(ka)] < 0) add_descs += cntA;
    if (kb != ka && kf_local_off[static_cast<size_t>(kb)] < 0) add_descs += cntB;

    if (!cur.pairs.empty() && static_cast<size_t>(cur.total_descs) + add_descs > max_descs_per_batch) {
      flush_batch();
    }

    auto ensure_kf = [&](int kf, uint32_t cnt) -> uint32_t {
      int64_t& slot = kf_local_off[static_cast<size_t>(kf)];
      if (slot < 0) {
        slot = static_cast<int64_t>(cur.total_descs);
        cur.kf_ids.push_back(kf);
        cur.kf_local_offsets.push_back(cur.total_descs);
        cur.total_descs += cnt;
      }
      return static_cast<uint32_t>(slot);
    };

    const uint32_t locA = ensure_kf(ka, cntA);
    const uint32_t locB = ensure_kf(kb, cntB);
    cur.pairs.push_back(MnnChunkedPair{locA, cntA, locB, cntB, idx});
  }
  flush_batch();
  return !out_batches.empty();
}

}  // namespace supervins
