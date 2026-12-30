import json
import pathlib
import sys
import numpy as np


def main():
    in_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("exotic_83/data/stage3_final_83v")
    out_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("k83_data.h")

    closed = np.load(in_dir / "closed_83v.tri.npz")
    simplices = closed["simplices"]
    if simplices.shape != (3372, 5):
        raise ValueError(f"Expected (3372, 5), got {simplices.shape}")
    if int(simplices.min()) != 0 or int(simplices.max()) != 82:
        raise ValueError(f"Unexpected vertex range [{simplices.min()}, {simplices.max()}]")

    cert = json.loads((in_dir / "puncture_certificate.json").read_text(encoding="utf-8"))
    rec = cert["puncture_record"]
    p_idx = int(rec["removed_simplex_index"])
    p_verts = [int(x) for x in rec["removed_simplex_vertices"]]
    if p_idx != 97 or simplices[p_idx].tolist() != p_verts:
        raise ValueError(f"Puncture mismatch: idx={p_idx} verts={p_verts} actual={simplices[p_idx].tolist()}")

    lines = [
        "#ifndef K83_DATA_H",
        "#define K83_DATA_H",
        "",
        "#include <stdint.h>",
        "",
        "#define K83_NV 83u",
        "#define K83_NF4 3372u",
        f"#define K83_PUNCTURE_IDX {p_idx}u",
        "",
        "static const uint8_t K83_PUNCTURE_VERTS[5] = {",
        "    " + ", ".join(f"{v}u" for v in p_verts),
        "};",
        "",
        "static const uint8_t K83_SIMPLICES[K83_NF4][5] = {",
    ]
    for row in simplices:
        lines.append("    {" + ",".join(f"{int(v):2d}u" for v in row) + "},")
    lines.append("};")
    lines.append("")
    lines.append("#endif")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes, {len(simplices)} simplices, puncture=#{p_idx})")


if __name__ == "__main__":
    main()
