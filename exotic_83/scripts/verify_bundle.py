#!/usr/bin/env python3
"""One-command fresh end-to-end verifier for the Lean_E 83-vertex Zenodo bundle.

Run from the root of the extracted bundle:
  python3 scripts/verify_bundle.py
  python3 scripts/verify_bundle.py --core-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BUNDLE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import stage3_certify_puncture as s3
import verify_pl_journal_cpp as vcpp

PINNED_SOURCE_SHA256 = "e4b9713303c4af6474d3162804a5889a738ef888f64668d6008435fac697f89d"


def require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_cpp_replay(inp: Path, journal: Path, out: Path, build_dir: Path) -> dict:
    cmd = [
        sys.executable, "-B",
        str(SCRIPTS_DIR / "verify_pl_journal_cpp.py"),
        str(inp), str(journal), str(out),
        "--build-dir", str(build_dir),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Replay FAILED for {journal.name}: {(proc.stderr or proc.stdout).strip()}")
    res = json.loads(proc.stdout)
    require(res.get("status") == "PASS", f"Replay did not PASS for {journal.name}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--core-only",
        action="store_true",
        help="Verify pinned source, Stage 0 quotient isomorphism, final 83v closed complex, "
             "and Stage 3 puncture/reclosure without requiring the Stage 1/2 move journals.",
    )
    ap.add_argument(
        "--dual-check-final",
        action="store_true",
        help="Also cross-check the final 84v->83v cycle with pure-Python verify_pl_journal.py.",
    )
    args = ap.parse_args()

    t0 = time.monotonic()
    data = BUNDLE_ROOT / "data"

    src = data / "source/Lean_witness.tri.npz"
    s0 = data / "stage0/stage0_simplicial.tri.npz"
    s3_dir = data / "stage3_final_83v"
    cert_path = s3_dir / "puncture_certificate.json"
    ball_npz = s3_dir / "exotic_4ball_punctured.tri.npz"
    final_closed_core = s3_dir / "closed_83v.tri.npz"

    # 1. Pinned source & Stage 0 exact quotient isomorphism
    src_sha = file_sha256(src)
    require(src_sha == PINNED_SOURCE_SHA256, f"Pinned source SHA-256 mismatch: {src_sha}")
    with np.load(src, allow_pickle=False) as zs, np.load(s0, allow_pickle=False) as z0:
        require(np.array_equal(zs["adjacent"], z0["adjacent"]), "Stage 0 adjacent mismatch")
        require(np.array_equal(zs["permutations"], z0["permutations"]), "Stage 0 permutations mismatch")
    s0_facets = vcpp.load_strict_closed_npz(s0)
    s0_sha = file_sha256(s0)
    print(f"[PASS] Stage 0: pinned source -> {s0.name} (f4={len(s0_facets):,})", flush=True)

    if args.core_only:
        cur_npz = final_closed_core
        cur_sha = file_sha256(cur_npz)
        vcpp.load_strict_closed_npz(cur_npz)
        print(f"[PASS] Core final closed complex verified ordinary simplicial ({cur_sha[:16]})", flush=True)
    else:
        build_dir = BUNDLE_ROOT / ".verify_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        cur_npz = s0
        cur_sha = s0_sha

        # 2. Stage 1 & Stage 1b
        for name, j_rel, out_rel in [
            ("stage1_pre_reduce", "stage1/stage1.moves.jsonl", "stage1/stage1_reduced.tri.npz"),
            ("stage1b_reduce_33", "stage1b/stage1b.moves.jsonl", "stage1b/stage1b_reduced.tri.npz"),
        ]:
            j_path = data / j_rel
            out_path = data / out_rel
            require(j_path.is_file(), f"Missing journal (extract journals archive first): {j_path}")
            res = run_cpp_replay(cur_npz, j_path, out_path, build_dir)
            require(res["input_sha256"] == cur_sha, f"{name}: input hash break")
            cur_npz = out_path
            cur_sha = res["output_sha256"]
            fv = res["final"]["f_vector"]
            print(f"[PASS] {name}: f0={fv[0]:,}, f4={fv[4]:,} ({res['seconds']}s)", flush=True)

        # 3. Stage 2 compacted straight-line chain (273 cycles)
        s2_dir = data / "stage2_compact"
        run_meta = json.loads((s2_dir / "run.json").read_text(encoding="utf-8"))
        require(file_sha256(s2_dir / run_meta["input_file"]) == cur_sha,
                "Stage 2 input hash mismatch against Stage 1b")
        checkpoints = [c for c in run_meta["checkpoints"] if c.get("status") == "CHECKED"]
        for cp in checkpoints:
            cp_in = s2_dir / cp["input_file"]
            cp_j = s2_dir / cp["journal"]
            cp_out = s2_dir / cp["output_file"]
            require(file_sha256(cp_in) == cur_sha, f"Cycle {cp['cycle']}: input hash break")
            res = run_cpp_replay(cp_in, cp_j, cp_out, build_dir)
            require(res["output_sha256"] == cp["output_sha256"], f"Cycle {cp['cycle']}: output hash mismatch")
            cur_npz = cp_out
            cur_sha = res["output_sha256"]
            if cp["cycle"] in (1, 8, 28, 68, 118, 241, 261, 273) or cp["cycle"] % 50 == 0:
                fv = res["final"]["f_vector"]
                print(
                    f"[PASS] stage2_compact/cycle_{cp['cycle']:03d}: f0={fv[0]:,}, f4={fv[4]:,} "
                    f"({res['seconds']}s)",
                    flush=True,
                )

        require(file_sha256(final_closed_core) == cur_sha,
                "stage3_final_83v/closed_83v.tri.npz does not match final Stage 2 output")

        if args.dual_check_final:
            last = checkpoints[-1]
            py_cmd = [
                sys.executable, "-B", str(SCRIPTS_DIR / "verify_pl_journal.py"),
                str(s2_dir / last["input_file"]),
                str(s2_dir / last["journal"]),
                str(s2_dir / last["output_file"]),
            ]
            p = subprocess.run(py_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            require(p.returncode == 0, f"Pure-Python dual-check failed: {p.stderr or p.stdout}")
            print("[PASS] Dual-verifier pure-Python check on final cycle_273", flush=True)

    # 4. Stage 3 certified puncture and bit-for-bit reclosure
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    require(cert["closed_input_sha256"] == cur_sha, "Stage 3 closed input SHA-256 mismatch")
    require(cert["punctured_ball_sha256"] == file_sha256(ball_npz), "Stage 3 punctured ball SHA-256 mismatch")
    p_check = s3.independent_verify_puncture(cur_npz, ball_npz, cert["puncture_record"])
    wfv = p_check["complement_f_vector"]
    print(
        f"[PASS] Stage 3 puncture & exact reclosure: f0={wfv[0]}, f4={wfv[4]}, chi={p_check['complement_chi']}",
        flush=True,
    )

    mode = "CORE-ONLY" if args.core_only else "FULL END-TO-END"
    print(f"\nBUNDLE VERIFICATION ({mode}) PASS in {time.monotonic() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
