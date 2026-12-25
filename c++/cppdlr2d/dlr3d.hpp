// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nda/nda.hpp>

namespace cppdlr2d {
  /// Four-point sampling grid. Rows of nodes are integer PH triples (m,n,n').
  /// Signed incoming legs in units of pi/beta: (2n+1,-2(n+m)-1,2(n'+m)+1,-2n'-1).
  struct dlr3d_grid {
    nda::array<int, 2> nodes;
    nda::vector<double> rf; // symmetric, dimensionless one-particle poles

    long basis_size() const { return nodes.shape(0); }
  };

  /// Relative truncation of the tensor-product QR pivots, then of the joint
  /// Lehmann row space. eps is a kernel tolerance, not an observable error bound.
  dlr3d_grid build_dlr3d(double lambda, double eps);

  /// Write the sample Gram factorization directly into caller-owned (possibly
  /// shared) contiguous storage. Dimensions: basis_size() squared and basis_size().
  void factorize_dlr3d(dlr3d_grid const &grid, nda::matrix_view<double> lu, nda::vector_view<int> piv);

  /// Fit once, then evaluate arbitrary PH tiles without constructing W.
  /// Each column is a real observable (e.g. split real/imaginary parts of
  /// connected G2). A fit owns its data and does not retain the LU storage.
  class dlr3d_fit {
    public:
    dlr3d_fit(dlr3d_grid const &grid, nda::matrix_const_view<double> samples);
    dlr3d_fit(dlr3d_grid const &grid, nda::matrix_const_view<double> samples, nda::matrix_const_view<double> lu,
              nda::vector_const_view<int> piv);

    nda::matrix<double> evaluate(nda::array_const_view<int, 2> targets, long block_size = 256) const;

    private:
    dlr3d_grid grid;
    nda::matrix<double, nda::F_layout> coefficients;
    void solve(nda::matrix_const_view<double> samples, nda::matrix_const_view<double> lu, nda::vector_const_view<int> piv);
  };

  /// W(target, sample) interpolates grid values to arbitrary PH triples.
  /// The minimum-norm kernel fit is for regular four-point correlators, not
  /// a prescription for extrapolating an amputated vertex with a constant tail.
  nda::matrix<double> interpolation_matrix(dlr3d_grid const &grid, nda::array_const_view<int, 2> targets);
} // namespace cppdlr2d
