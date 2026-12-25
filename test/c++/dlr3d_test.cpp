// SPDX-License-Identifier: Apache-2.0
#include <cppdlr2d/cppdlr2d.hpp>
#include <gtest/gtest.h>
#include <set>

TEST(DLR3D, InterpolateOffGrid) {
  using namespace cppdlr2d;
  auto grid = build_dlr3d(16., 1e-4);
  // Off-pole FFF, crossed PH, PP and static PH terms in signed incoming coordinates.
  auto value = [](int m, int n, int p) {
    auto a = cppdlr::k_if_fermion(n, 1.2);
    auto b = cppdlr::k_if_fermion(-n - m - 1, -2.3);
    auto c = cppdlr::k_if_fermion(p + m, 3.4);
    auto d = cppdlr::k_if_fermion(-p - 1, -0.5);
    return a * b * c + a * b * cppdlr::k_if_boson(n - p, 2.7) + c * d * cppdlr::k_if_boson(m + n + p + 1, -1.6)
         + (m == 0 ? b * d : 0.);
  };
  std::set<std::array<int, 3>> measured;
  nda::vector<dcomplex> samples(grid.nodes.shape(0));
  for (long i = 0; i < samples.size(); ++i) {
    int m = grid.nodes(i, 0), n = grid.nodes(i, 1), p = grid.nodes(i, 2);
    measured.insert({m, n, p});
    samples(i) = value(m, n, p);
  }
  std::vector<std::array<int, 3>> missing;
  double peak = 0.;
  for (int m = -4; m <= 4; ++m)
    for (int n = -7; n < 7; ++n)
      for (int p = -7; p < 7; ++p) {
        peak = std::max(peak, std::abs(value(m, n, p)));
        if (!measured.contains({m, n, p})) missing.push_back({m, n, p});
      }
  ASSERT_FALSE(missing.empty());
  nda::array<int, 2> targets(missing.size(), 3);
  for (long i = 0; i < targets.shape(0); ++i)
    for (int j = 0; j < 3; ++j) targets(i, j) = missing[i][j];
  auto w = interpolation_matrix(grid, targets);
  nda::matrix<double> y(samples.size(), 2);
  for (long j = 0; j < samples.size(); ++j) {
    y(j, 0) = samples(j).real();
    y(j, 1) = samples(j).imag();
  }
  auto reconstructed = dlr3d_fit(grid, y).evaluate(targets, 73);
  double worst = 0., difference = 0.;
  for (long i = 0; i < targets.shape(0); ++i) {
    dcomplex v = 0;
    for (long j = 0; j < samples.size(); ++j) v += w(i, j) * samples(j);
    auto err = std::abs(v - value(targets(i, 0), targets(i, 1), targets(i, 2)));
    auto delta = std::abs(v - dcomplex{reconstructed(i, 0), reconstructed(i, 1)});
    ASSERT_TRUE(std::isfinite(err));
    ASSERT_TRUE(std::isfinite(delta));
    worst = std::max(worst, err);
    difference = std::max(difference, delta);
  }
  std::cout << "DLR3D held out=" << missing.size() << " max error/peak=" << worst / peak << " fit vs W/peak=" << difference / peak << '\n';
  EXPECT_LE(worst / peak, 1e-3);
  EXPECT_LE(difference / peak, 1e-8);
}
