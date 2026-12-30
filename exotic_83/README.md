# Certified PL Simplification and Puncture Chain (106,723v -> 83v)

## Scope of Certification
This archive provides a reproducible, independently replayable PL equivalence chain from the
pinned closed 4-manifold triangulation `data/source/Lean_witness.tri.npz` (`f = [106723, 1256690, 3959550, 4682635, 1873054]`,
SHA-256 `e4b9713303c4af6474d3162804a5889a738ef888f64668d6008435fac697f89d`) to an 83-vertex closed ordinary simplicial triangulation
(`f = [83, 1929, 6906, 8430, 3372]`, SHA-256
`61fda4236a8046522f4ae27db75a9e582ac44488b8bf8b943e0ad6459db37844`), together with a certified
single-simplex puncture producing an 83-vertex compact 4-ball (`f = [83, 1929, 6906, 8430, 3371]`,
$\chi = 1$, standard $\partial\Delta^4$ boundary, SHA-256
`49996b0e6bfd417dbba7a15ab1670fcde4436eea08b07668ed36373b1b77af5b`) with bit-for-bit reclosure.

These move journals certify PL equivalence *relative to the pinned input* (assuming it is a closed
combinatorial 4-manifold); they do not independently certify pre-input smooth construction history.

## Archive Layout (Two-Part Distribution)
1. `lean_e_83v_core.tar.gz` (~60 MB): scripts, `release_manifest.json`, `SHA256SUMS.txt`,
   pinned source, Stage 0/1/1b milestones, final 83-vertex closed complex, and Stage 3 4-ball.
2. `lean_e_83v_journals.tar.*` (~1.5-2.5 GB): Stage 1, Stage 1b, and 273 compacted straight-line
   Stage 2 move journals (`80,415,984` total events) plus intermediate Stage 2 checkpoints.

## Quick Verification
Requirements: Python 3.10+, `numpy`, `scipy`, and a C++17 compiler (`c++`).

```bash
# Extract core archive (and journals archive for full end-to-end replay)
tar -xzf lean_e_83v_core.tar.gz
# If verifying all 80.4M moves (~18 min with C++17 verifier):
#   zstd -dc lean_e_83v_journals.tar.zst | tar -xf -    (or tar -xzf lean_e_83v_journals.tar.gz)

cd zenodo_lean_e_83v

# Fast check (source, Stage 0 quotient isomorphism, final 83v complex, Stage 3 puncture/reclosure):
python3 scripts/verify_bundle.py --core-only

# Full end-to-end replay across all 277 stages + pure-Python dual-check on final 84v->83v cycle:
python3 scripts/verify_bundle.py --dual-check-final
```
