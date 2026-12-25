# Discrete Lehmann representation of three-point functions

Main author: [Jason Kaye](https://users.flatironinstitute.org/~jkaye/)

The code in this repository implements the methods described in [D. Kiese, H. U. R. Strand, K. Chen, N. Wentzell, O. Parcollet, J. Kaye, "Discrete Lehmann representation of three-point functions", arXiv:2405.06716 (2024).](https://arxiv.org/abs/2405.06716) Some modifications/extensions of those ideas are also implemented.

It is a starting point for generalizations of the discrete Lehmann representation beyond the single-particle Green's function. The examples from the preprint above can more or less be generated using this code.

At this stage, this is a research code, and results should not be relied upon. Use at your own risk. Do not expect thorough documentation, though some can be found inside the code.

Please email jkaye@flatironinstitute.org with questions, complaints, or ideas.

### Three-frequency four-point data

`cppdlr2d/dlr3d.hpp` uses PH triples `(m,n,p)`. Fit the connected correlator,
with real and imaginary parts in separate columns, before amputation:

```cpp
auto pivots = cppdlr2d::build_dlr3d(lambda, eps);
auto grid = cppdlr2d::augment_dlr3d(std::move(pivots), true, 80, 0);
// Measure Y in grid.nodes order, including all additional rows.
cppdlr2d::dlr3d_fit fit(grid, Y);
auto values = fit.evaluate(targets, 256);
```

The optional arguments to the augmentation step select reflection, the
fermionic half-width and the largest absolute transfer index of the two
direct lines `p=n` and `p=-m-n-1`. Here both lines are measured at `m=0`
for `-80 <= n,p < 80`. Skip augmentation for a bare pivot grid.
Persist `n_basis` and `symmetrize` with `nodes` and `rf` for augmented data.

Only the original pivot prefix S is factorized. A fit solves
`K(S,S) C = Y(S)` once and evaluates `K(T,S) C` in blocks. With reflection
`R(m,n,p)=(-m,-n-1,-p-1)`, a second set of right-hand sides uses `Y(RS)`
in the same order. For an unmeasured target, average the first prediction
at T and the second at RT. No physical particle-hole symmetry is assumed.
On an augmented grid every measured target returns its own observation.
Neither mirrored nor diagonal additions create new inverse directions.
Symmetric poles must include a single zero (cppdlr >= 1.4; see
[cppdlr #19](https://github.com/flatironinstitute/cppdlr/issues/19)).

For N pivots and B target rows per block, serial factorization needs one
N-by-N real matrix, released before evaluation. The cross-kernel scratch
is at most B-by-N. For parallel fits, `factorize_dlr3d` can write directly
to node-shared storage, passed read-only to the four-argument fit constructor.
`interpolation_matrix` is for small target sets needing explicit weights;
its output grows with the number of targets times **all** measured rows.
