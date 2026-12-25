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

  auto augmented = augment_dlr3d(grid, true, 80, 1);
  EXPECT_EQ(augmented.basis_size(), grid.nodes.shape(0));
  EXPECT_EQ(augmented.rf, grid.rf);
  ASSERT_GT(augmented.nodes.shape(0), grid.nodes.shape(0));
  nda::matrix<double> data(augmented.nodes.shape(0), 2);
  for (long j = 0; j < data.shape(0); ++j) {
    auto v = value(augmented.nodes(j, 0), augmented.nodes(j, 1), augmented.nodes(j, 2));
    data(j, 0) = v.real();
    data(j, 1) = v.imag();
  }
  auto fit = dlr3d_fit(augmented, data);
  auto symmetric = fit.evaluate(targets);
  double sym_error = 0.;
  for (long i = 0; i < targets.shape(0); ++i) {
    auto err = std::abs(dcomplex{symmetric(i, 0), symmetric(i, 1)} - value(targets(i, 0), targets(i, 1), targets(i, 2)));
    ASSERT_TRUE(std::isfinite(err));
    sym_error = std::max(sym_error, err);
  }
  std::cout << "DLR3D augmented nodes=" << data.shape(0) << " max error/peak=" << sym_error / peak << '\n';
  EXPECT_LE(sym_error / peak, 1e-3);

  // A nonzero odd component must survive. No conjugation is imposed on the input.
  nda::array<int, 2> probes{{7, 9, -5}, {-7, -10, 4}, {1, 79, 79}, {1, 78, -80}};
  auto result = fit.evaluate(probes, 1);
  EXPECT_NEAR(result(0, 0), result(1, 0), 1e-8 * peak);
  EXPECT_NEAR(result(0, 1), -result(1, 1), 1e-8 * peak);
  EXPECT_GT(std::abs(result(0, 1)), 1e-8 * peak);
  // Independent MC observations on either high-frequency diagonal are returned
  // exactly, and cannot change the off-grid fit.
  for (long j = grid.basis_size(); j < data.shape(0); ++j)
    if (augmented.nodes(j, 0) == 1 && augmented.nodes(j, 1) >= 78) data(j, 0) = 17.;
  auto updated = dlr3d_fit(augmented, data).evaluate(probes);
  nda::matrix<double> reference = interpolation_matrix(augmented, probes) * data;
  for (long i = 0; i < 4; ++i)
    for (long j = 0; j < 2; ++j) EXPECT_NEAR(updated(i, j), reference(i, j), 1e-8 * peak);
  EXPECT_NEAR(updated(0, 0), result(0, 0), 1e-8 * peak);
  EXPECT_EQ(updated(2, 0), 17.);
  EXPECT_EQ(updated(3, 0), 17.);
}

TEST(DLR3D, RejectPairedCentralPoles) {
  // A pre-1.4 cache may be mirror symmetric but lack the fixed point (#19).
  cppdlr2d::dlr3d_grid legacy{{{0, 0, 0}}, {-0.00130680955, 0.00130680955}};
  EXPECT_THROW(cppdlr2d::augment_dlr3d(legacy, true, 0, 0), std::invalid_argument);
}
