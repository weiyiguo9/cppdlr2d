// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nda/nda.hpp>

namespace cppdlr2d {
  /// Four-point sampling grid. Rows of nodes are integer PH triples (m,n,n').
  /// Signed incoming legs in units of pi/beta: (2n+1,-2(n+m)-1,2(n'+m)+1,-2n'-1).
  struct dlr3d_grid {
    nda::array<int, 2> nodes;
    nda::vector<double> rf; // symmetric, dimensionless one-particle poles
  };

  /// Relative truncation of the tensor-product QR pivots, then of the joint
  /// Lehmann row space. eps is a kernel tolerance, not an observable error bound.
  dlr3d_grid build_dlr3d(double lambda, double eps);

  /// W(target, sample) interpolates grid values to arbitrary PH triples.
  /// The minimum-norm kernel fit is for regular four-point correlators, not
  /// a prescription for extrapolating an amputated vertex with a constant tail.
  nda::matrix<double> interpolation_matrix(dlr3d_grid const &grid, nda::array_const_view<int, 2> targets);
} // namespace cppdlr2d
