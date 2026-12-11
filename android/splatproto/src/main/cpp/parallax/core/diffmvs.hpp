// Parallax: Neural Confidence-Aware Diffusion MVS (CasDiffMVS_MVG, Apache-2.0) via TFLite + QNN HTP.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>
#include <vector>

#include "internal.hpp"

namespace parallax {

// Configures the directory holding the 6 CasDiffMVS TFLite sub-models and the app's nativeLibraryDir
// (for QNN Hexagon HTP skel/stub libraries). Safe to call from JNI before Reconstructor::run().
void setDiffMvsPaths(const std::string& modelDir, const std::string& nativeLibDir);

// Runs multi-view CasDiffMVS_MVG dense reconstruction on all registered SfM views and returns
// oriented, voxel-fused world-space dense points. Sets `outCancelled = true` if `progress` returned
// false. Sets `outAvailable = false` when model assets are absent or TFLite initialization fails so
// the caller can fall back cleanly to classic PatchMatch MVS.
std::vector<DensePoint> diffMvsReconstruct(
    const State& s,
    const ProgressFn& progress,
    float p0,
    float p1,
    const std::string& outputDir,
    bool& outAvailable,
    bool& outCancelled);

}  // namespace parallax
