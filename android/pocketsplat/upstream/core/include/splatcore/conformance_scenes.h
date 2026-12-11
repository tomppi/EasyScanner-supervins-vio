#pragma once

// Synthetic scenes for the cross-vendor conformance probe (Phase 12). Built in code so every
// device renders the same splats without test data: positions in RUB, generated with a hand-
// written integer RNG (std distributions differ between standard libraries) and float math that
// rounds the same on every IEEE platform (splatcore builds with -ffp-contract=off).

#include <cstdint>

#include "splatcore/pack.h"
#include "splatcore/result.h"
#include "splatcore/splat_cloud.h"

namespace splatcore {

// One bright splat at the origin elongated along world +x+y, viewed head-on from +z, plus four
// dim anchors at (+-1, +-1, 0). With y-down pixels its projected streak must run up-right: a
// y-mirrored covariance (the S12 EWA Jacobian sign bug) flips the slope. The same scene as
// scripts/chiral_check.py. SH degree 0.
SplatCloud make_chiral_scene();

// `count` splats of random colour, opacity, size and orientation inside the cube [-1, 1]^3, so
// many overlap at different depths: the image depends on the sort's back-to-front order, its
// stability for equal 16-bit keys and the blending. SH degree 1 with random coefficients, so the
// view-dependent colour path runs too. Deterministic in (count, seed).
SplatCloud make_overlap_scene(std::uint32_t count, std::uint64_t seed);

// Morton reorder + build_pack, as load_scene_pack does after reading a file.
Result<GpuPack> pack_synthetic(SplatCloud cloud);

}  // namespace splatcore
