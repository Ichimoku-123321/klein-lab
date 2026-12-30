# klein-lab — 4D Repulsive Surfaces, 2026 Untangler & Exotic $S^4$ ($K_{83}$)

**[Launch Live Demo](https://ichimoku-123321.github.io/klein-lab/)**

Built as an interactive browser-native playground for 4D non-orientable geometry and exotic 4-manifolds — zero external libraries, zero Three.js, zero bundlers.

Raw **ISO C11**, **WASM SIMD128**, and **WebGL 2** packed into a single self-contained `index.html` (257 KB total) running straight in the browser.

## What's Inside (Two Engines in One WASM Binary)

### 1. Klein Bottle & Non-Orientable Surface Lab (`klein_core.c`)

- **4D Repulsive Klein Bottle ($\mathbb{R}^4$)**: Tangent-Point Energy ([Yu et al., SIGGRAPH Asia 2021](https://arxiv.org/html/2107.01664v1)) accelerated by a 4D Morton-code BVH, exact Newton's 3rd law Barnes–Hut pushdown, branchless 4-wide SoA SIMD128 leaf kernels, CSR $H^1$ Sobolev preconditioning (12-iter PCG in ~0.03 ms), and strict Armijo backtracking.
- **True $S^3$ Lawson Klein Bottle ($\tau_{2,1}$)**: Exact minimal immersion on the 3-sphere ($\|p\|_4 \equiv R$ to `2.4e-7`) with half-$v$ seam triangulation so 4D TPE can pull its Alexander-duality self-intersection curve apart into an embedded 4D Klein bottle.
- **3D Energy Sandbox**: Subcritical/supercritical TPE ($p \in [1.5, 8.0]$) + exact discrete Willmore flow with finite-difference-verified gradients.
- **2026 Non-Orientable Mesh Untangler**: Shape-level Gaussian self-contact + mesh-level Minkowski SAT penalty (including exact coplanar edge-cross-normal derivatives), untangling the self-intersecting `Möbius 2026` band down to `isect = 0`.
- **Mesh I/O**: Drag-and-drop 3D/4D `.obj` import (with automatic pause on heavy meshes to keep the UI responsive), 4D `.obj` export, CSV telemetry export, and a DOM-pooled ring logger with live `:cmd` console.

### 2. Exotic 4-Sphere $K_{83}$ Explorer (`s4_exotic.c`)

An isolated C11 context (`S4Ctx`) visualizing the 83-vertex triangulation of the OpenAI Lean Exotic $S^4$ ($f = [83, 1929, 6906, 8430, 3372]$, $\chi = 2$) — all 3,372 pentachora packed into 16.8 KB (`k83_data.h`, fits in L1 cache).

- **$83 \times 83$ Spectral Engine**: Full double-precision Householder tridiagonalization + Wilkinson-shifted implicit QL for both unnormalized ($L = D - A$) and normalized ($L_{\text{norm}}$) Laplacians (~1.5 ms for both, orthogonality & residual $\sim 10^{-14}$). Pick any 4 or 5 eigenmodes with sphere normalization and cascaded `5D → 4D → 3D` projection.
- **3D Tomograph (Marching Pentachora)**: Cuts all active 4-simplices by hyperplane $w = c \in [-1, 1]$ (4:1 tetrahedra and 3:2 triangular prisms) with zero per-frame allocations (~0.17 ms/slice) + auto-scan. *(Slices the spectral embedding of $K_{83}$, not the 1.87M-simplex assembly seams.)*
- **Vertex Link Inspector ($\text{lk}(v) \cong S^3$)**: Inspect the 3D tetrahedral link of any vertex $v \in [0, 82]$ (presets: hub `v=52` deg 71 / star 332 and thin `v=81` deg 19 / star 66, or click any vertex in Spectral view). Verified $\chi(\text{lk}(v)) = 0$ and 100% manifold triangles across all 83 vertices.
- **Puncture `#97` (Exotic 4-Ball)**: Removes 4-simplex `#97` (`{14, 32, 55, 72, 79}`, $\chi: 2 \to 1$) and highlights the 5 boundary tetrahedra $\partial\Delta^4 \cong S^3$ in both Spectral and Tomograph views.

## Controls & Console

| Key / Input | Klein Bottle Scene | Exotic $S^4$ ($K_{83}$) Scene |
| :--- | :--- | :--- |
| **LMB Drag / Click** | Orbit camera | Orbit camera / Click vertex to inspect $\text{lk}(v)$ |
| **RMB Drag** | Screen-space pan | Screen-space pan |
| **Wheel** | Zoom | Zoom |
| **Space** | Play / Pause solver | Toggle Auto-Scan (Tomograph) / Auto 4D–5D Spin |
| **1..5** | Switch surface preset | `1` Spectral · `2` Tomograph · `3` Vertex Link |
| **S / R** | Single step / Reset | — |
| **W / F / C** | Wireframe / Facet / Color mode | — |
| **U / L** | Toggle HUD / Ring Logger | Toggle HUD / Ring Logger |

**Built-in `:cmd` Console** (inside Ring Logger):
- `:scene klein|s4` — switch scene
- `:mode 0..2`, `:preset 1..5`, `:p X`, `:beta X`, `:dt X`, `:step`, `:play`, `:reset`
- `:eig i j k l [m]` — select 4 or 5 distinct $K_{83}$ eigenmodes (`1..82`)
- `:slice <c>` (`-1..1`), `:link <v>` (`0..82`), `:puncture 0|1`

## Build & Test (Debian / Linux + Emscripten)

```bash
make test
./build.sh
python3 -m http.server 8080
```

Then open `http://localhost:8080/index.html`.

All C11 modules compile cleanly under `-std=c11 -O3 -Wall -Wextra -Werror -pedantic`, pass ASan/UBSan with zero leaks, and stay under `< 4 KB` stack per frame in `s4_exotic.c`.

## Bug Reports & Mathematical Disputes

Spotted a cursed simplex, an uninvited self-intersection, or want to argue about exotic smooth structures on $\mathbb{R}^4$?

[File your complaints directly on Twitter](https://www.youtube.com/watch?v=dQw4w9WgXcQ).

## License & Credits

- **Original code** (`klein_core.*`, `s4_exotic.*`, `shell.html`, `index.html`, `test_stage*.c`, `scripts/pack_k83.py`, `Makefile`, `build.sh`): **The Unlicense** (Public Domain — see `LICENSE`).
- **$K_{83}$ triangulation data** (`exotic_83/` and packed simplex table in `k83_data.h`): Vance Faber & Michael Murphy, *"An 83-vertex triangulation of the OpenAI Lean Exotic 4-sphere"* (`arXiv:2612.25448`, Zenodo [doi:10.5281/zenodo.25209191](https://doi.org/10.5281/zenodo.25209191)), redistributed under the dataset's original Zenodo terms.
- **Mathematical foundations**:
  - Yu, Brakensiek, Schumacher, Crane — [*Repulsive Surfaces*](https://arxiv.org/html/2107.01664v1) (SIGGRAPH Asia 2021)
  - Minarčík, Liu, Crane, Li — [*Untangling Surfaces via Shape and Mesh Repulsion*](https://simulation-intelligence.github.io/Mesh-Untangling/) (ACM TOG / SIGGRAPH 2026)
