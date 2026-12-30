#!/usr/bin/env python3
"""Stage 3: Certified puncture of a closed ordinary simplicial 4-manifold and
independent exact reclosure verification (Release Plan Section 3)."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from collections import deque
from pathlib import Path

import numpy as np


def require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_facets_sha256(simplices: np.ndarray) -> str:
    s = np.sort(np.asarray(simplices, dtype="<i8"), axis=1)
    order = np.lexsort((s[:, 4], s[:, 3], s[:, 2], s[:, 1], s[:, 0]))
    canon = np.ascontiguousarray(s[order], dtype="<i8")
    return hashlib.sha256(canon.tobytes(order="C")).hexdigest()


def perm_sign(p) -> int:
    inv = 0
    for i in range(len(p)):
        pi = int(p[i])
        for j in range(i + 1, len(p)):
            if pi > int(p[j]):
                inv += 1
    return -1 if (inv & 1) else 1


def check_orientability(adj: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """BFS orientation assignment ori[t] = -ori[s] * sgn(perm[s,f]). Raises if non-orientable or disconnected."""
    n = int(adj.shape[0])
    ori = np.zeros(n, dtype=np.int8)
    ori[0] = 1
    q = deque([0])
    visited = 1
    while q:
        s = q.popleft()
        os_ = int(ori[s])
        for f in range(5):
            t = int(adj[s, f])
            if t < 0:
                continue
            expected = -os_ * perm_sign(perm[s, f])
            if ori[t] == 0:
                ori[t] = expected
                visited += 1
                q.append(t)
            else:
                require(int(ori[t]) == expected, f"Non-orientable gluing between {s} (f={f}) and {t}")
    require(visited == n, f"Disconnected complex: visited {visited} of {n} pentachora")
    return ori


def face_counts_ordinary(simplices: np.ndarray) -> list[int]:
    s = np.sort(np.asarray(simplices, dtype=np.int64), axis=1)
    n = int(s.shape[0])
    counts = []
    for k in range(1, 5):
        cols = list(itertools.combinations(range(5), k))
        stacked = np.vstack([s[:, c] for c in cols])
        stacked = np.ascontiguousarray(stacked, dtype="<i8")
        uniq = np.unique(stacked.view(np.dtype((np.void, 8 * k)))).size
        counts.append(int(uniq))
    counts.append(n)
    return counts


def verify_closed_ordinary_simplicial(simplices: np.ndarray, adj: np.ndarray, perm: np.ndarray) -> dict:
    require(simplices.ndim == 2 and simplices.shape[1] == 5, "Bad simplices shape")
    n = int(simplices.shape[0])
    require(n >= 2 and adj.shape == (n, 5) and perm.shape == (n, 5, 5), "Bad array shapes")
    require(bool(np.all((adj >= 0) & (adj < n))), "Input is not closed")
    require(bool(np.all((perm >= 0) & (perm < 5))), "Permutation out of range")

    s_sorted = np.sort(simplices, axis=1)
    require(bool(np.all(s_sorted[:, 1:] != s_sorted[:, :-1])), "Repeated vertex in a 4-simplex")
    u4 = np.unique(np.ascontiguousarray(s_sorted, dtype="<i8").view(np.dtype((np.void, 40)))).size
    require(u4 == n, "Duplicate 4-simplex vertex set")

    t_idx = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], (n, 5))
    f_idx = np.broadcast_to(np.arange(5, dtype=np.int64)[None, :], (n, 5))
    require(bool(np.all(adj != t_idx)), "Self-glued simplex")
    require(bool(np.all(np.sort(perm, axis=2) == np.arange(5, dtype=perm.dtype))), "Invalid permutation")
    opp_f = perm[t_idx, f_idx, f_idx].astype(np.int64)
    require(bool(np.all(adj[adj, opp_f] == t_idx)), "Non-symmetric facet pairing")
    for i in range(5):
        pi = perm[:, :, i].astype(np.int64)
        require(bool(np.all(perm[adj, opp_f, pi] == i)), "Non-inverse facet permutation")
    for f in range(5):
        nbr = adj[:, f]
        pf = perm[:, f, :]
        for v in range(5):
            if v != f:
                require(bool(np.all(simplices[nbr, pf[:, v]] == simplices[:, v])),
                        "Facet vertex map disagrees with vertex labels")

    ori = check_orientability(adj, perm)
    fvec = face_counts_ordinary(simplices)
    chi = sum(((-1) ** i) * x for i, x in enumerate(fvec))
    return {"f_vector": fvec, "chi": int(chi), "orientable": True, "ori": ori}


def independent_verify_puncture(
    closed_path: Path,
    ball_path: Path,
    record: dict,
) -> dict:
    """Independently check all four Release Plan Section 3 acceptance conditions."""
    with np.load(closed_path, allow_pickle=False) as zc:
        c_simp = np.array(zc["simplices"], copy=False)
        c_adj = np.array(zc["adjacent"], copy=False)
        c_perm = np.array(zc["permutations"], copy=False)

    with np.load(ball_path, allow_pickle=False) as zb:
        w_simp = np.array(zb["simplices"], copy=False)
        w_adj = np.array(zb["adjacent"], copy=False)
        w_perm = np.array(zb["permutations"], copy=False)

    # Verify closed source
    c_meta = verify_closed_ordinary_simplicial(c_simp, c_adj, c_perm)
    n = int(c_simp.shape[0])
    sid = int(record["removed_simplex_index"])
    b_verts = [int(v) for v in record["removed_simplex_vertices"]]
    require(0 <= sid < n, "Invalid removed_simplex_index")
    require(len(b_verts) == 5 and len(set(b_verts)) == 5, "Removed ball is not a 5-vertex simplex")
    require(c_simp[sid].tolist() == b_verts, "Removed simplex vertex tuple disagrees with closed input")

    # Condition 1: Removed piece is an embedded standard PL 4-ball with no unintended identifications
    nbrs = [int(c_adj[sid, f]) for f in range(5)]
    require(all(nb != sid for nb in nbrs), "Removed simplex has a self-glued facet")
    require(len(set(nbrs)) == 5, "Two facets of removed simplex glue to the same neighbor")

    # Condition 2: Complementary simplex and facet data agree exactly with the puncture
    require(w_simp.shape == (n - 1, 5) and w_adj.shape == (n - 1, 5) and w_perm.shape == (n - 1, 5, 5),
            "Bad complement array shapes")
    w_ori = check_orientability(w_adj, w_perm)
    w_fvec = face_counts_ordinary(w_simp)
    w_chi = sum(((-1) ** i) * x for i, x in enumerate(w_fvec))
    require(w_chi == 1, f"Complement Euler characteristic is {w_chi}, expected 1 for a 4-ball")

    # Condition 3: Entire boundary of W is the specified standard S^3 = d(Delta^4),
    # with explicit parametrization and consistent induced orientation
    bdry_locs = np.argwhere(w_adj < 0)
    require(bdry_locs.shape == (5, 2), f"Expected exactly 5 boundary tetrahedra, found {bdry_locs.shape[0]}")
    bdry_set = {(int(s), int(f)) for s, f in bdry_locs}
    param = record["boundary_parametrization"]
    require(len(param) == 5, "Boundary parametrization must list 5 facets")

    seen_f = set()
    seen_bdry_locs = set()
    # Map each boundary triangle (sorted 3-tuple of standard Delta^4 vertices) -> list of induced oriented 3-tuples
    tri_orientations: dict[tuple[int, int, int], list[int]] = {}
    for entry in param:
        f = int(entry["standard_facet"])
        ws = int(entry["complement_simplex"])
        wg = int(entry["complement_facet"])
        vmap = [int(x) for x in entry["standard_to_complement_local_perm"]]
        require(0 <= f < 5 and f not in seen_f, "Duplicate or out-of-range standard_facet")
        seen_f.add(f)
        require((ws, wg) in bdry_set and (ws, wg) not in seen_bdry_locs,
                "Parametrized facet is not an unmatched boundary facet of W")
        seen_bdry_locs.add((ws, wg))
        require(sorted(vmap) == [0, 1, 2, 3, 4] and vmap[f] == wg, "Invalid boundary local permutation")

        # Verify global vertex agreement on all 4 vertices of this boundary tetrahedron
        for i in range(5):
            if i != f:
                require(int(w_simp[ws, vmap[i]]) == b_verts[i],
                        f"Boundary parametrization vertex mismatch at facet {f}, local {i}")

        # Induced orientation of this boundary tetrahedron from W, pulled back to standard [0,..,^f,..,4]
        # On W, facet wg of ws has sign w_ori[ws] * (-1)^wg on local [0,..,^wg,..,4].
        # Pulling back along vmap (with vmap[f]=wg) multiplies by sgn(vmap) * (-1)^(f+wg),
        # so the sign on standard [0,..,^f,..,4] is w_ori[ws] * sgn(vmap) * (-1)^f.
        tet_sign = int(w_ori[ws]) * perm_sign(vmap) * (-1 if (f & 1) else 1)
        std_tet = [i for i in range(5) if i != f]
        for drop_pos in range(4):
            tri = tuple(std_tet[k] for k in range(4) if k != drop_pos)
            # Induced orientation on triangle `tri` (already in ascending order)
            tri_sign = tet_sign * (-1 if (drop_pos & 1) else 1)
            tri_orientations.setdefault(tri, []).append(tri_sign)

    require(seen_bdry_locs == bdry_set, "Parametrization does not cover entire boundary of W")
    require(len(tri_orientations) == 10, f"Expected 10 boundary triangles on d(Delta^4), got {len(tri_orientations)}")
    for tri, signs in tri_orientations.items():
        require(len(signs) == 2 and signs[0] + signs[1] == 0,
                f"Inconsistent boundary orientation across standard triangle {tri}: {signs}")

    # Condition 4: Gluing back the recorded ball reconstructs the original triangulation exactly
    rec_simp = np.empty((n, 5), dtype=w_simp.dtype)
    rec_adj = np.empty((n, 5), dtype=w_adj.dtype)
    rec_perm = np.empty((n, 5, 5), dtype=w_perm.dtype)

    def w_to_c(ws_idx: int) -> int:
        return ws_idx if ws_idx < sid else ws_idx + 1

    # Place W simplices back into their original slots and lift internal adjacency indices
    for ws_idx in range(n - 1):
        cs = w_to_c(ws_idx)
        rec_simp[cs] = w_simp[ws_idx]
        rec_perm[cs] = w_perm[ws_idx]
        for f in range(5):
            nb = int(w_adj[ws_idx, f])
            rec_adj[cs, f] = w_to_c(nb) if nb >= 0 else -1

    # Insert the removed simplex at slot `sid` and glue all 5 boundary facets + exact inverses
    rec_simp[sid] = np.array(b_verts, dtype=w_simp.dtype)
    for entry in param:
        f = int(entry["standard_facet"])
        ws = int(entry["complement_simplex"])
        wg = int(entry["complement_facet"])
        vmap = [int(x) for x in entry["standard_to_complement_local_perm"]]
        inv_map = [0] * 5
        for i, j in enumerate(vmap):
            inv_map[j] = i

        cs = w_to_c(ws)
        require(rec_adj[cs, wg] == -1, "Reclosure overwrote an interior facet")
        rec_adj[sid, f] = cs
        rec_perm[sid, f] = np.array(vmap, dtype=w_perm.dtype)
        rec_adj[cs, wg] = sid
        rec_perm[cs, wg] = np.array(inv_map, dtype=w_perm.dtype)

    require(bool(np.all(rec_adj >= 0)), "Reclosed complex still has boundary facets")
    require(np.array_equal(rec_simp, c_simp), "Reclosed simplices do not match original exactly")
    require(np.array_equal(rec_adj, c_adj), "Reclosed adjacent array does not match original exactly")
    require(np.array_equal(rec_perm, c_perm), "Reclosed permutations do not match original exactly")
    require(canonical_facets_sha256(rec_simp) == canonical_facets_sha256(c_simp),
            "Reclosed canonical facet hash mismatch")

    return {
        "closed_f_vector": c_meta["f_vector"],
        "closed_chi": c_meta["chi"],
        "complement_f_vector": w_fvec,
        "complement_chi": int(w_chi),
        "boundary_f_vector": [5, 10, 10, 5],
        "boundary_is_standard_dDelta4": True,
        "boundary_orientation_consistent": True,
        "exact_bit_for_bit_reclosure": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="Verified closed ordinary simplicial .tri.npz")
    ap.add_argument("--outdir", type=Path, default=Path("release_chain/stage3_puncture"))
    ap.add_argument("--simplex-id", type=int, default=-1,
                    help="4-simplex index to puncture (default: -1 picks lowest total vertex-degree simplex)")
    args = ap.parse_args()

    t0 = time.monotonic()
    src = args.input.resolve()
    outdir = args.outdir.resolve()
    require(src.is_file(), f"Missing input NPZ: {src}")
    outdir.mkdir(parents=True, exist_ok=True)

    ball_npz = outdir / "exotic_4ball_punctured.tri.npz"
    cert_json = outdir / "puncture_certificate.json"
    if ball_npz.exists() or cert_json.exists():
        raise SystemExit(f"Refusing to overwrite existing puncture files in {outdir}")

    with np.load(src, allow_pickle=False) as z:
        c_simp = np.array(z["simplices"], copy=True)
        c_adj = np.array(z["adjacent"], copy=True)
        c_perm = np.array(z["permutations"], copy=True)

    verify_closed_ordinary_simplicial(c_simp, c_adj, c_perm)
    n = int(c_simp.shape[0])

    if args.simplex_id >= 0:
        sid = args.simplex_id
        require(0 <= sid < n, f"simplex-id {sid} out of range [0, {n})")
    else:
        # Pick the 4-simplex with minimal sum of vertex degrees (deterministic tie-break by index)
        vmax = int(c_simp.max()) + 1
        vdeg = np.bincount(c_simp.ravel(), minlength=vmax)
        scores = vdeg[c_simp].sum(axis=1)
        sid = int(np.argmin(scores))

    # Build complement W by removing pentachoron `sid`
    keep_mask = np.ones(n, dtype=bool)
    keep_mask[sid] = False
    w_simp = c_simp[keep_mask].copy()
    w_adj = c_adj[keep_mask].copy()
    w_perm = c_perm[keep_mask].copy()

    # Remap old pentachoron indices > sid down by 1; mark facets formerly glued to `sid` as boundary (-1)
    hits_sid = (w_adj == sid)
    w_adj[w_adj > sid] -= 1
    w_adj[hits_sid] = -1
    w_perm[hits_sid] = -1

    # Record explicit boundary parametrization & reclosure instructions
    def c_to_w(cs: int) -> int:
        return cs if cs < sid else cs - 1

    bdry_param = []
    for f in range(5):
        cs = int(c_adj[sid, f])
        wg = int(c_perm[sid, f, f])
        vmap = [int(c_perm[sid, f, i]) for i in range(5)]
        bdry_param.append({
            "standard_facet": f,
            "complement_simplex": c_to_w(cs),
            "complement_facet": wg,
            "standard_to_complement_local_perm": vmap,
            "global_tet_vertices_in_standard_order": [int(c_simp[sid, i]) for i in range(5) if i != f],
        })

    np.savez_compressed(ball_npz, simplices=w_simp, adjacent=w_adj, permutations=w_perm)

    record = {
        "removed_simplex_index": sid,
        "removed_simplex_vertices": [int(v) for v in c_simp[sid].tolist()],
        "boundary_parametrization": bdry_param,
    }

    # Independent verification of all four Section 3 acceptance conditions
    check = independent_verify_puncture(src, ball_npz, record)

    cert = {
        "stage": "stage3_certified_puncture_and_reclosure",
        "status": "PASS",
        "closed_input_path": str(src),
        "closed_input_sha256": file_sha256(src),
        "closed_canonical_facets_sha256": canonical_facets_sha256(c_simp),
        "punctured_ball_path": str(ball_npz),
        "punctured_ball_sha256": file_sha256(ball_npz),
        "punctured_canonical_facets_sha256": canonical_facets_sha256(w_simp),
        "puncture_record": record,
        "verification": check,
        "seconds": round(time.monotonic() - t0, 3),
        "conclusion": (
            "Removed piece is an embedded standard closed 4-simplex; complement W has "
            "chi=1 and entire boundary PL-isomorphic to standard S^3 = d(Delta^4) with "
            "consistent induced orientation; gluing the recorded simplex back reproduces "
            "the closed input bit-for-bit."
        ),
    }
    cert_json.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cert, indent=2))


if __name__ == "__main__":
    main()
