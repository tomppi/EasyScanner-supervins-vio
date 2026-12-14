// Copyright (c) 2021, Viktor Larsson
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
//     * Neither the name of the copyright holder nor the
//       names of its contributors may be used to endorse or promote products
//       derived from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "homography.h"

#include "PoseLib/robust/bundle.h"
#include "PoseLib/solvers/homography_4pt.h"

namespace poselib {

void HomographyEstimator::generate_models(std::vector<Eigen::Matrix3d> *models) {
    sampler.generate_sample(&sample);
    for (size_t k = 0; k < sample_sz; ++k) {
        x1s[k] = u1[sample[k]];
        x2s[k] = u2[sample[k]];
    }
    Eigen::Matrix3d H;
    int sols = homography_4pt(x1s, x2s, &H, true);
    if (sols > 0) {
        models->push_back(H);
    }
}

double HomographyEstimator::score_model(const Eigen::Matrix3d &H, size_t *inlier_count) const {
    return compute_homography_msac_score(H, x1, x2, opt.max_reproj_error * opt.max_reproj_error, inlier_count);
}

double HomographyEstimator::score_model_bounded(const Eigen::Matrix3d &H, size_t *inlier_count,
                                                double best_score, size_t best_inliers) const {
    const double sq_threshold = opt.max_reproj_error * opt.max_reproj_error;
    const double H0_0 = H(0, 0), H0_1 = H(0, 1), H0_2 = H(0, 2);
    const double H1_0 = H(1, 0), H1_1 = H(1, 1), H1_2 = H(1, 2);
    const double H2_0 = H(2, 0), H2_1 = H(2, 1), H2_2 = H(2, 2);

    const size_t n = x1.size();
    size_t inl = 0;
    double score = 0.0;
    for (size_t k = 0; k < n; ++k) {
        const double x1_0 = x1[k](0), x1_1 = x1[k](1);
        const double x2_0 = x2[k](0), x2_1 = x2[k](1);
        const double inv_Hx1_2 = 1.0 / (H2_0 * x1_0 + H2_1 * x1_1 + H2_2);
        const double r0 = (H0_0 * x1_0 + H0_1 * x1_1 + H0_2) * inv_Hx1_2 - x2_0;
        const double r1 = (H1_0 * x1_0 + H1_1 * x1_1 + H1_2) * inv_Hx1_2 - x2_1;
        const double r2 = r0 * r0 + r1 * r1;
        if (r2 < sq_threshold) {
            ++inl;
            score += r2;
        } else {
            score += sq_threshold;
        }
        if (score >= best_score && inl + (n - 1 - k) <= best_inliers) {
            *inlier_count = 0;
            return best_score;
        }
    }
    *inlier_count = inl;
    return score;
}

void HomographyEstimator::refine_model(Eigen::Matrix3d *H) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_reproj_error;
    bundle_opt.max_iterations = 25;

    refine_homography(x1, x2, H, bundle_opt);
}

} // namespace poselib