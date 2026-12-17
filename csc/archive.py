"""Reconstruct the two-hardware Table 1 replay from saved batch counts."""

from statistics import fmean

from .dependencies import ROOT
from .verify import TARGETS, read, require, verify_run


def archived_run(name):
    matches = [p for p in (ROOT / "evidence").glob(f"*/{name}") if p.is_dir()]
    require(len(matches) == 1, f"{name}: expected one archive, found {len(matches)}")
    return matches[0]


def results():
    rows = []
    for name, (paper_clean, paper_robust) in TARGETS.items():
        folder = archived_run(name)
        clean, robust = verify_run(folder, name)
        gpu = read(folder / "manifest.json")["gpu"]
        rows.append((name, gpu, paper_clean, clean, paper_robust, robust))
    return rows


def markdown(rows):
    lines = [
        "| Dataset | GPU | Paper clean | Replay | Delta | Paper robust | Replay | Delta |",
        "|:--|:--|--:|--:|--:|--:|--:|--:|",
    ]
    averages = [fmean(row[i] for row in rows) for i in range(2, 6)]
    for name, gpu, pc, rc, pr, rr in [*rows, ("**Mean**", "", *averages)]:
        gpu = gpu.removeprefix("NVIDIA ").removeprefix("GeForce ")
        lines.append(
            f"| {name} | {gpu} | {pc:.2f} | {rc:.2f} | {rc - pc:+.2f} | "
            f"{pr:.2f} | {rr:.2f} | {rr - pr:+.2f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(markdown(results()))
