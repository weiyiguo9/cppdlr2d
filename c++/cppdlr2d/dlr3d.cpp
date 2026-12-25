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
    using triple = std::array<int, 3>;

    triple row(nda::array_const_view<int, 2> nodes, long i) { return {nodes(i, 0), nodes(i, 1), nodes(i, 2)}; }

    triple mirror(triple t) { return {-t[0], -t[1] - 1, -t[2] - 1}; }

    void check_poles(nda::vector_const_view<double> rf) {
      // cppdlr <= 1.3 paired even the central pole. Do not silently import
      // that near-null odd direction from an old grid cache (cppdlr#19).
      if (rf.size() % 2 == 0 || rf(rf.size() / 2) != 0. || std::count(rf.begin(), rf.end(), 0.) != 1 || !cppdlr::is_symmetrized(rf))
        throw std::invalid_argument("DLR3D requires symmetric poles with a single zero (cppdlr >= 1.4); rebuild the grid");
    }

    nda::array_const_view<int, 2> basis(dlr3d_grid const &grid) {
      long n = grid.basis_size();
      if (n <= 0 || n > grid.nodes.shape(0) || grid.nodes.shape(1) != 3) throw std::invalid_argument("Invalid DLR3D pivot prefix");
      return grid.nodes(nda::range(n), nda::range::all);
    }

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
    check_poles(rf);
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

  dlr3d_grid augment_dlr3d(dlr3d_grid grid, bool symmetrize, int diagonal_niv, int diagonal_niw) {
    check_poles(grid.rf);
    if (diagonal_niv < 0 || diagonal_niw < 0) throw std::invalid_argument("DLR3D diagonal cutoffs must be nonnegative");
    if (grid.symmetrize || grid.basis_size() != grid.nodes.shape(0)) throw std::invalid_argument("Augment a bare DLR3D grid only");
    if (!symmetrize && diagonal_niv == 0) return grid;
    auto pivots = basis(grid);
    long n = pivots.shape(0);
    std::set<triple> seen;
    for (long i = 0; i < n; ++i) seen.insert(row(pivots, i));
    std::vector<triple> extra;
    auto add = [&](triple t) {
      if (seen.insert(t).second) extra.push_back(t);
    };
    if (symmetrize)
      for (long i = 0; i < n; ++i) add(mirror(row(pivots, i)));
    // Both diagonals are closed under reflection inside the signed box.
    for (int m = -diagonal_niw; m <= diagonal_niw; ++m)
      for (int i = -diagonal_niv; i < diagonal_niv; ++i) {
        add({m, i, i});
        int j = -m - i - 1;
        if (j >= -diagonal_niv && j < diagonal_niv) add({m, i, j});
      }
    nda::array<int, 2> nodes(n + extra.size(), 3);
    nodes(nda::range(n), nda::range::all) = pivots;
    for (long i = n; i < nodes.shape(0); ++i)
      for (int j = 0; j < 3; ++j) nodes(i, j) = extra[i - n][j];
    return {std::move(nodes), std::move(grid.rf), n, symmetrize};
  }

  void factorize_dlr3d(dlr3d_grid const &grid, nda::matrix_view<double> lu, nda::vector_view<int> piv) {
    long n = grid.basis_size();
    if (n <= 0 || lu.shape(0) != n || lu.shape(1) != n || piv.size() != n)
      throw std::invalid_argument("DLR3D factor dimensions do not match the basis");
    check_poles(grid.rf);
    kernel gram(grid.rf, {basis(grid)});
    for (long i = 0; i < n; ++i)
      for (long j = 0; j <= i; ++j) lu(i, j) = lu(j, i) = gram(i, j);
    int info = nda::lapack::getrf(lu, piv);
    if (info != 0) throw std::runtime_error("DLR3D interpolation getrf failed, info=" + std::to_string(info));
  }

  namespace {
    void solve_gram(nda::matrix_const_view<double> lu, nda::vector_const_view<int> piv, nda::matrix_view<double, nda::F_layout> rhs) {
      long n = rhs.shape(0);
      if (lu.shape(0) != n || lu.shape(1) != n || piv.size() != n) throw std::invalid_argument("DLR3D solve dimensions do not match");
      int info = nda::lapack::getrs(lu, rhs, piv);
      if (info != 0) throw std::runtime_error("DLR3D interpolation getrs failed, info=" + std::to_string(info));
    }

    void cross_kernel(dlr3d_grid const &grid, nda::array_const_view<int, 2> targets, nda::matrix_view<double> block) {
      kernel gram(grid.rf, {basis(grid), targets});
      long n = grid.basis_size();
      for (long i = 0; i < targets.shape(0); ++i)
        for (long j = 0; j < n; ++j) block(i, j) = gram(n + i, j);
    }

    std::map<triple, long> sample_index(dlr3d_grid const &grid) {
      std::map<triple, long> rows;
      if (grid.symmetrize || grid.n_basis != 0)
        for (long i = 0; i < grid.nodes.shape(0); ++i) rows.emplace(row(grid.nodes, i), i);
      return rows;
    }

    nda::array<int, 2> reflected(nda::array_const_view<int, 2> targets) {
      nda::array<int, 2> result(targets.shape());
      for (long i = 0; i < targets.shape(0); ++i) {
        auto t = mirror(row(targets, i));
        for (int j = 0; j < 3; ++j) result(i, j) = t[j];
      }
      return result;
    }
  } // namespace

  dlr3d_fit::dlr3d_fit(dlr3d_grid const &g, nda::matrix_const_view<double> samples) : grid(g) {
    long n = grid.basis_size();
    nda::matrix<double> lu(n, n);
    nda::vector<int> piv(n);
    factorize_dlr3d(grid, lu, piv);
    solve(samples, lu, piv);
  }

  dlr3d_fit::dlr3d_fit(dlr3d_grid const &g, nda::matrix_const_view<double> samples, nda::matrix_const_view<double> lu,
                       nda::vector_const_view<int> piv) : grid(g) {
    solve(samples, lu, piv);
  }

  void dlr3d_fit::solve(nda::matrix_const_view<double> samples, nda::matrix_const_view<double> lu, nda::vector_const_view<int> piv) {
    if (samples.shape(0) != grid.nodes.shape(0) || samples.shape(1) == 0) throw std::invalid_argument("DLR3D expects one sample row per node");
    rows = sample_index(grid);
    if (!rows.empty()) measured = samples;
    long n = grid.basis_size(), c = samples.shape(1);
    coefficients.resize(n, grid.symmetrize ? 2 * c : c);
    coefficients(nda::range::all, nda::range(c)) = samples(nda::range(n), nda::range::all);
    // The second RHS is data on R(S), in the order of S. Use the same
    // independent pivots twice, never a solve on the union of S and R(S).
    if (grid.symmetrize)
      for (long j = 0; j < n; ++j)
        coefficients(j, nda::range(c, 2 * c)) = samples(rows.at(mirror(row(grid.nodes, j))), nda::range::all);
    solve_gram(lu, piv, coefficients);
  }

  nda::matrix<double> dlr3d_fit::evaluate(nda::array_const_view<int, 2> targets, long block_size) const {
    if (targets.shape(1) != 3 || block_size <= 0) throw std::invalid_argument("DLR3D expects PH triples and a positive block size");
    long k = targets.shape(0), c = coefficients.shape(1) / (grid.symmetrize ? 2 : 1);
    nda::matrix<double> out(k, c), scratch(std::min(block_size, k), grid.basis_size());
    // K_TS (K_SS^{-1} Y) needs one solve per observable, not per target.
    for (long i = 0; i < k; i += block_size) {
      auto tile = nda::range(i, std::min(i + block_size, k));
      auto block = scratch(nda::range(tile.size()), nda::range::all);
      auto points = targets(tile, nda::range::all);
      auto values = out(tile, nda::range::all);
      cross_kernel(grid, points, block);
      nda::blas::gemm(grid.symmetrize ? 0.5 : 1., block, coefficients(nda::range::all, nda::range(c)), 0., values);
      if (grid.symmetrize) {
        cross_kernel(grid, reflected(points), block);
        nda::blas::gemm(0.5, block, coefficients(nda::range::all, nda::range(c, 2 * c)), 1., values);
      }
      if (!rows.empty())
        for (long j : tile)
          if (auto it = rows.find(row(targets, j)); it != rows.end()) out(j, nda::range::all) = measured(it->second, nda::range::all);
    }
    return out;
  }

  nda::matrix<double> interpolation_matrix(dlr3d_grid const &grid, nda::array_const_view<int, 2> targets) {
    long n = grid.basis_size();
    nda::matrix<double> lu(n, n), w(targets.shape(0), n);
    nda::vector<int> piv(n);
    factorize_dlr3d(grid, lu, piv);
    cross_kernel(grid, targets, w);
    solve_gram(lu, piv, nda::transpose(w));
    auto rows = sample_index(grid);
    if (rows.empty()) return w;
    long k = targets.shape(0);
    nda::matrix<double> result = nda::zeros<double>(k, grid.nodes.shape(0));
    result(nda::range::all, nda::range(n)) = w;
    if (grid.symmetrize) {
      cross_kernel(grid, reflected(targets), w);
      solve_gram(lu, piv, nda::transpose(w));
      for (long j = 0; j < n; ++j) result(nda::range::all, rows.at(mirror(row(grid.nodes, j)))) += w(nda::range::all, j);
      result *= 0.5;
    }
    for (long i = 0; i < k; ++i)
      if (auto it = rows.find(row(targets, i)); it != rows.end()) {
        result(i, nda::range::all) = 0;
        result(i, it->second) = 1.;
      }
    return result;
  }
} // namespace cppdlr2d
