#include <cassert>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

#include "vk_mnn_batch_planner.h"

static void verifyBatches(
    int total_descs,
    const std::vector<int>& offsets,
    const std::vector<int>& counts,
    int desc_dim,
    size_t max_ssbo_bytes,
    const std::vector<std::pair<int, int>>& pairs,
    const std::vector<supervins::MnnDescriptorBatch>& batches) {
  std::vector<int> seen(pairs.size(), 0);
  const size_t bytes_per_desc = static_cast<size_t>(desc_dim) * sizeof(uint16_t);
  for (const auto& b : batches) {
    assert(static_cast<size_t>(b.total_descs) * bytes_per_desc <= max_ssbo_bytes);
    assert(b.kf_ids.size() == b.kf_local_offsets.size());
    // Build compact verification descriptor ID table: each descriptor carries its original global index.
    std::vector<int> compact_ids(b.total_descs, -1);
    for (size_t i = 0; i < b.kf_ids.size(); ++i) {
      const int kf = b.kf_ids[i];
      const uint32_t loc = b.kf_local_offsets[i];
      const int cnt = counts[kf];
      for (int c = 0; c < cnt; ++c) {
        compact_ids[loc + static_cast<uint32_t>(c)] = offsets[kf] + c;
      }
    }
    for (const auto& mp : b.pairs) {
      assert(mp.orig_pair_idx < pairs.size());
      seen[mp.orig_pair_idx]++;
      const int ka = pairs[mp.orig_pair_idx].first;
      const int kb = pairs[mp.orig_pair_idx].second;
      assert(static_cast<int>(mp.cntA) == counts[ka]);
      assert(static_cast<int>(mp.cntB) == counts[kb]);
      for (uint32_t c = 0; c < mp.cntA; ++c) {
        assert(compact_ids[mp.offA + c] == offsets[ka] + static_cast<int>(c));
      }
      for (uint32_t c = 0; c < mp.cntB; ++c) {
        assert(compact_ids[mp.offB + c] == offsets[kb] + static_cast<int>(c));
      }
    }
  }
  for (size_t p = 0; p < pairs.size(); ++p) {
    assert(seen[p] == 1);
  }
}

int main() {
  // 1. Single-pass fast path when whole map fits in 128 MB.
  {
    const int kfs = 100;
    const int kp = 1536;
    std::vector<int> off(kfs), cnt(kfs, kp);
    for (int i = 0; i < kfs; ++i) off[i] = i * kp;
    std::vector<std::pair<int, int>> pairs;
    for (int i = 0; i + 1 < kfs; ++i) pairs.emplace_back(i, i + 1);
    bool whole = false;
    std::vector<supervins::MnnDescriptorBatch> batches;
    bool ok = supervins::planMnnDescriptorBatches(
        kfs * kp, off.data(), cnt.data(), 128, 2048u, 128u * 1024u * 1024u,
        pairs, whole, batches);
    assert(ok && whole && batches.empty());
  }

  // 2. Exact Fold5 capture 20261223-194957 case: 474 KFs x 1536 kp x 128-D FP16 (~186 MB) on 128 MB Adreno 740 SSBO limit.
  {
    const int kfs = 474;
    const int kp = 1536;
    std::vector<int> off(kfs), cnt(kfs, kp);
    for (int i = 0; i < kfs; ++i) off[i] = i * kp;
    std::vector<std::pair<int, int>> pairs;
    // Sequential + loop pairs (~4221 pairs)
    for (int i = 0; i < kfs; ++i) {
      for (int d = 1; d <= 3 && i + d < kfs; ++d) pairs.emplace_back(i, i + d);
    }
    std::mt19937 rng(42);
    for (int l = 0; l < 2805; ++l) {
      int a = rng() % kfs;
      int b = rng() % kfs;
      pairs.emplace_back(a, b);
    }
    bool whole = false;
    std::vector<supervins::MnnDescriptorBatch> batches;
    const size_t limit = 128u * 1024u * 1024u;
    bool ok = supervins::planMnnDescriptorBatches(
        kfs * kp, off.data(), cnt.data(), 128, 2048u, limit,
        pairs, whole, batches);
    assert(ok && !whole && !batches.empty());
    verifyBatches(kfs * kp, off, cnt, 128, limit, pairs, batches);
    std::printf("Fold5 474-KF (186 MB / 128 MB cap) -> %zu GPU batches for %zu pairs OK\n",
                batches.size(), pairs.size());
  }

  // 3. Extreme 2,000-KF unlimited 20-minute scan (~786 MB) on 128 MB SSBO cap + empty KF + self-pair.
  {
    const int kfs = 2000;
    const int kp = 1536;
    std::vector<int> off(kfs), cnt(kfs, kp);
    cnt[17] = 0;
    int cur = 0;
    for (int i = 0; i < kfs; ++i) { off[i] = cur; cur += cnt[i]; }
    std::vector<std::pair<int, int>> pairs;
    pairs.emplace_back(5, 5);    // self-pair
    pairs.emplace_back(17, 18);  // empty KF
    for (int i = 0; i + 1 < kfs; ++i) pairs.emplace_back(i, i + 1);
    for (int i = 0; i + 500 < kfs; i += 2) pairs.emplace_back(i, i + 500);
    bool whole = false;
    std::vector<supervins::MnnDescriptorBatch> batches;
    const size_t limit = 128u * 1024u * 1024u;
    bool ok = supervins::planMnnDescriptorBatches(
        cur, off.data(), cnt.data(), 128, 2048u, limit,
        pairs, whole, batches);
    assert(ok && !whole && batches.size() >= 6);
    verifyBatches(cur, off, cnt, 128, limit, pairs, batches);
    std::printf("Extreme 2000-KF (786 MB / 128 MB cap) -> %zu GPU batches for %zu pairs OK\n",
                batches.size(), pairs.size());
  }

  std::printf("ALL vk_mnn_batch_planner_test CHECKS PASSED!\n");
  return 0;
}
