// SPDX-License-Identifier: Apache-2.0
#include "dlr3d.hpp"
#include "utils.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <set>

namespace cppdlr2d {
  namespace {
    using legs = std::array<int, 4>;

    // Pivot the 1D Matsubara rows. The products of the three triangular
    // diagonals give a downward-closed index set before merging channels.
    struct pivot {
      int n;
      double weight;
    };

    std::vector<pivot> pivots(double lambda, nda::vector_const_view<double> rf, cppdlr::statistic_t stat) {
      cppdlr::imfreq_ops ops(lambda, rf, stat, true);
      auto nodes = ops.get_ifnodes();
      fmatrix a(rf.size(), nodes.size());
      for (long j = 0; j < nodes.size(); ++j)
        for (long i = 0; i < rf.size(); ++i) a(i, j) = cppdlr::k_if(nodes(j), rf(i), stat);
      auto perm = nda::zeros<int>(nodes.size());
      nda::vector<dcomplex> tau(rf.size());
      nda::lapack::geqp3(a, perm, tau);
      std::vector<pivot> out;
      for (long i = 0; i < rf.size(); ++i) out.push_back({nodes(perm(i) - 1), std::abs(a(i, i) / a(0, 0))});
      return out;
    }

    // q_i are signed fermionic indices, sum q_i = -2. Permuting external
    // legs covers all four FFF and twelve FBF cuts. No independent fourth axis.
    nda::array<int, 2> candidates(double lambda, nda::vector_const_view<double> rf, double eps) {
      auto f = pivots(lambda, rf, cppdlr::Fermion);
      auto b = pivots(lambda, rf, cppdlr::Boson);
      std::set<legs> orbits;
      auto add = [&](legs q) {
        std::sort(q.begin(), q.end());
        orbits.insert(q);
      };
      for (auto x : f)
        for (auto y : f) {
          for (auto z : f)
            if (x.weight * y.weight * z.weight >= eps) add({x.n, y.n, z.n, -2 - x.n - y.n - z.n});
          for (auto z : b)
            if (x.weight * y.weight * z.weight >= eps) add({x.n, z.n - x.n - 1, y.n, -z.n - y.n - 1});
        }
      std::vector<legs> points;
      for (auto q : orbits) {
        do { points.push_back(q); } while (std::next_permutation(q.begin(), q.end()));
      }
      nda::array<int, 2> out(points.size(), 3);
      for (long i = 0; i < out.shape(0); ++i) {
        auto const &q = points[i];
        out(i, 0) = -q[0] - q[1] - 1;
        out(i, 1) = q[0];
        out(i, 2) = -q[3] - 1;
      }
      return out;
    }

    // With +/- pole pairs the 1D row inner products are real. The bosonic
    // zero pole is proportional to delta_{m,0}, including the static planes.
    nda::matrix<double> overlaps(std::map<int, int> const &indices, nda::vector_const_view<double> rf, cppdlr::statistic_t stat) {
      nda::matrix<double> values(indices.size(), 2 * rf.size());
      for (auto [n, i] : indices)
        for (long j = 0; j < rf.size(); ++j) {
          auto k = cppdlr::k_if(n, rf(j), stat);
          values(i, 2 * j)     = k.real();
          values(i, 2 * j + 1) = k.imag();
        }
      return values * nda::transpose(values);
    }

    // Gram of the concatenated multichannel basis. Factor the inner products
    // instead of materializing a matrix with 16*r^3 complex columns.
    struct kernel {
      std::vector<std::array<int, 7>> idx;
      nda::matrix<double> f, b;

      kernel(nda::vector_const_view<double> rf, std::initializer_list<nda::array_const_view<int, 2>> sets) {
        std::map<int, int> fi, bi;
        for (auto nodes : sets) {
          if (nodes.shape(1) != 3) throw std::invalid_argument("DLR3D expects (m,n,n') triples");
          for (long i = 0; i < nodes.shape(0); ++i) {
            int m = nodes(i, 0), n = nodes(i, 1), p = nodes(i, 2);
            legs q{n, -n - m - 1, p + m, -p - 1};
            auto &row = idx.emplace_back();
            for (int j = 0; j < 4; ++j) row[j] = fi.try_emplace(q[j], fi.size()).first->second;
            for (int j = 1; j < 4; ++j) row[3 + j] = bi.try_emplace(q[0] + q[j] + 1, bi.size()).first->second;
          }
        }
        f = overlaps(fi, rf, cppdlr::Fermion);
        b = overlaps(bi, rf, cppdlr::Boson);
      }

      double operator()(long i, long j) const {
        auto const &x = idx[i], &y = idx[j];
        double a = f(x[0], y[0]), c = f(x[1], y[1]), d = f(x[2], y[2]), e = f(x[3], y[3]);
        return a * c * (d + e) + d * e * (a + c) + b(x[4], y[4]) * (a + c) * (d + e)
             + b(x[5], y[5]) * (a + d) * (c + e) + b(x[6], y[6]) * (a + e) * (c + d);
      }
    };
  } // namespace

  dlr3d_grid build_dlr3d(double lambda, double eps) {
    if (!(lambda > 0 && eps > std::sqrt(std::numeric_limits<double>::epsilon()) && eps < 1))
      throw std::invalid_argument("DLR3D requires lambda > 0 and sqrt(machine epsilon) < eps < 1 for Gram pivoting");
    auto rf   = cppdlr::build_dlr_rf(lambda, eps, true);
    auto fine = candidates(lambda, rf, eps);
    kernel gram(rf, {fine});
    long count = fine.shape(0);
    nda::vector<double> residual(count);
    for (long i = 0; i < count; ++i) residual(i) = gram(i, i);
    double threshold = eps * eps * nda::max_element(residual);

    // Pivoted Cholesky = row ID of the joint basis. Only compute selected
    // columns, and project against them in panels rather than forming K K^T.
    constexpr int width = 64;
    std::vector<nda::matrix<double, nda::F_layout>> panels;
    std::vector<long> selected;
    while (true) {
      long p = std::max_element(residual.begin(), residual.end()) - residual.begin();
      if (residual(p) <= threshold) break;
      double norm = std::sqrt(residual(p));
      nda::vector<double> v(count);
      for (long i = 0; i < count; ++i) v(i) = gram(i, p);
      long remaining = selected.size();
      for (auto const &panel : panels) {
        auto used = nda::range(std::min<long>(width, remaining));
        nda::blas::gemv(-1., panel(nda::range::all, used), panel(p, used), 1., v);
        remaining -= width;
      }
      int pos = selected.size() % width;
      if (pos == 0) panels.emplace_back(count, width);
      for (long i = 0; i < count; ++i) {
        double u = v(i) / norm;
        panels.back()(i, pos) = u;
        residual(i) -= u * u;
      }
      residual(p) = 0;
      selected.push_back(p);
    }
    nda::array<int, 2> nodes(selected.size(), 3);
    for (long i = 0; i < nodes.shape(0); ++i) nodes(i, nda::range::all) = fine(selected[i], nda::range::all);
    return {std::move(nodes), std::move(rf)};
  }

  nda::matrix<double> interpolation_matrix(dlr3d_grid const &grid, nda::array_const_view<int, 2> targets) {
    kernel gram(grid.rf, {grid.nodes, targets});
    int n = grid.nodes.shape(0), k = targets.shape(0);
    nda::matrix<double> a(n, n), w(k, n);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) a(i, j) = a(j, i) = gram(i, j);
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < n; ++j) w(i, j) = gram(n + i, j);
    // Solve G_SS W^T = G_ST for all target rows together.
    nda::vector<int> ipiv(n);
    int info = nda::lapack::getrf(a, ipiv);
    if (info != 0) throw std::runtime_error("DLR3D interpolation getrf failed, info=" + std::to_string(info));
    info = nda::lapack::getrs(a, nda::transpose(w), ipiv);
    if (info != 0) throw std::runtime_error("DLR3D interpolation getrs failed, info=" + std::to_string(info));
    return w;
  }
} // namespace cppdlr2d
