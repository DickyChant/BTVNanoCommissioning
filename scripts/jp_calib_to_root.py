#!/usr/bin/env python
"""Convert the output of the JP_calib workflow to JetProbability calibration templates.

Writes one ROOT file per IP type with the TH1D histograms ``histoCat0`` ...
``histoCat9`` (10000 bins of -IP significance in [0, 50]), the layout read by
``JPCalibHandler`` (src/BTVNanoCommissioning/data/JPCalib/<campaign>/) and by
``writeJPXmlFromHists.C`` of https://github.com/mandrenguyen/trkProbCalibration,
which turns it into the XML that ``JPXmlToDB`` writes to the conditions DB.

Example:
    python scripts/jp_calib_to_root.py -i hists_JP_calib_data.coffea \
        -o calibeHistoWrite_Data2026C --datasets 'JetMET'
produces calibeHistoWrite_Data2026C.root (3D) and, if the 2D columns were
present in the input nano, calibeHistoWrite_Data2026C_2D.root.
"""

import argparse
import re

import hist
import numpy as np
import uproot
from coffea.util import load

N_CAT = 10


def merge(outputs, pattern):
    """Sum the outputs whose dataset names match the regex ``pattern``.

    ``outputs`` is a list of (dataset, output) pairs; the same dataset may
    appear several times (one per batch job) and is summed.
    """
    total, used = {}, []
    for dataset, out in outputs:
        if pattern and not re.search(pattern, dataset):
            continue
        if dataset not in used:
            used.append(dataset)
        for key in ("ipsig3d", "ipsig2d"):
            if key in out:
                total[key] = total[key] + out[key] if key in total else out[key].copy()
        cf = total.setdefault("cutflow", {})
        for k, v in out.get("cutflow", {}).items():
            cf[k] = cf.get(k, 0.0) + v
    if not used:
        raise SystemExit(
            f"no dataset matches '{pattern}' in {sorted({d for d, _ in outputs})}"
        )
    return total, used


def write_templates(h, path, provenance):
    with uproot.recreate(path) as f:
        for i in range(N_CAT):
            f[f"histoCat{i}"] = h[{"cat": hist.loc(i)}]
        f["provenance"] = provenance
    print(f"wrote {path}")
    for i in range(N_CAT):
        hc = h[{"cat": hist.loc(i)}]
        print(
            f"  histoCat{i}: sum of weights {hc.sum().value:.1f}, "
            f"non-empty bins {np.count_nonzero(hc.values())}/{hc.size - 2}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-i",
        "--input",
        nargs="+",
        required=True,
        help="coffea output file(s) of the JP_calib workflow (e.g. one per batch job)",
    )
    parser.add_argument(
        "-o", "--output", required=True, help="output name without extension"
    )
    parser.add_argument(
        "--datasets",
        default="",
        help="regex selecting the datasets to merge (default: all)",
    )
    args = parser.parse_args()

    outputs = []
    for name in args.input:
        outputs.extend(load(name).items())

    total, used = merge(outputs, args.datasets)
    print("datasets merged:", ", ".join(used))
    print("cutflow (weighted):")
    for k, v in total["cutflow"].items():
        print(f"  {k:16s} {v:.1f}")

    provenance = f"JP_calib workflow, datasets: {', '.join(used)}"
    write_templates(total["ipsig3d"], f"{args.output}.root", provenance + " (3D IP)")
    if "ipsig2d" in total:
        write_templates(
            total["ipsig2d"], f"{args.output}_2D.root", provenance + " (2D IP)"
        )


if __name__ == "__main__":
    main()
