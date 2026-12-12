#!/usr/bin/env python
"""Closure test of JetProbability calibration templates on (held-out) PFNano.

For negative-IP tracks passing the JP_calib selection, the track probability
P = integral_{|IPsig|}^{inf} / integral_0^{inf} of the template of the track's
category must be uniform in [0, 1] if the templates describe the sample. The
script reports, for each template file given, the fraction of tracks with
P < 0.01 and P < 0.05 (expected 0.01 and 0.05), a chi2/ndf of the P histogram
against a flat line, per category and in total, and draws the P distributions.

Example:
    python scripts/jp_calib_closure.py --nano heldout_*.root \
        --templates new=calibeHistoWrite_Data2026C.root \
        --templates old=src/BTVNanoCommissioning/data/JPCalib/Summer23/calibeHistoWrite_Data2023C-22Sep2023_v1.root \
        --plot closure_2026C.png
"""

import argparse

import awkward as ak
import numpy as np
import uproot
from coffea.nanoevents import NanoEventsFactory, PFNanoAODSchema

from BTVNanoCommissioning.workflows.JP_calib import N_CAT, select_tracks

NBINS_P = 50


def load_templates(path):
    f = uproot.open(path)
    vals = np.array([f[f"histoCat{i}"].values() for i in range(N_CAT)], dtype=float)
    edges = f["histoCat0"].axes[0].edges()
    above = np.cumsum(vals[:, ::-1], axis=1)[:, ::-1]  # integral from bin i to the end
    return vals.sum(axis=1), above, edges


def track_proba(templates, sig, cat):
    total, above, edges = templates
    idx = np.clip(
        np.searchsorted(edges, np.abs(sig), side="right") - 1, 0, above.shape[1] - 1
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return above[cat, idx] / total[cat]


def collect(files, max_events, ipkind):
    sig, cat = [], []
    nev = 0
    for name in files:
        stop = None if max_events is None else max(max_events - nev, 0)
        if stop == 0:
            break
        ev = NanoEventsFactory.from_root(
            name, schemaclass=PFNanoAODSchema, entry_stop=stop
        ).events()
        nev += len(ev)
        cand = ev.JetPFCands
        _, trk_sel, category = select_tracks(cand)
        ipval = cand[f"btagSip{ipkind}Val"]
        ipsig = cand[f"btagSip{ipkind}Sig"]
        keep = trk_sel & (ipval < 0) & (category >= 0) & np.isfinite(ipsig)
        sig.append(ak.to_numpy(ak.flatten(ipsig[keep])))
        cat.append(ak.to_numpy(ak.flatten(category[keep])))
    return nev, np.concatenate(sig), np.concatenate(cat)


def flatness(p):
    h, _ = np.histogram(p, bins=NBINS_P, range=(0, 1))
    expected = len(p) / NBINS_P
    chi2 = np.sum((h - expected) ** 2 / expected) if expected > 0 else np.nan
    return h, chi2 / (NBINS_P - 1), np.mean(p < 0.01), np.mean(p < 0.05)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nano", nargs="+", required=True, help="held-out PFNano files")
    ap.add_argument(
        "--templates",
        action="append",
        required=True,
        help="LABEL=file.root with histoCat0-9 (repeatable)",
    )
    ap.add_argument("--ip", choices=["3d", "2d"], default="3d")
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--plot", default=None, help="output image of the P distributions")
    a = ap.parse_args()

    nev, sig, cat = collect(a.nano, a.max_events, a.ip)
    print(f"{nev} events, {len(sig)} selected negative-IP tracks ({a.ip.upper()} IP)")
    results = {}
    for spec in a.templates:
        label, path = spec.split("=", 1)
        p = track_proba(load_templates(path), sig, cat)
        results[label] = p
        h, chi2ndf, f01, f05 = flatness(p)
        print(f"\n[{label}] {path}")
        print(
            f"  all:   chi2/ndf vs flat {chi2ndf:8.2f}   P<0.01: {f01:.4f}   P<0.05: {f05:.4f}"
        )
        for c in range(N_CAT):
            pc = p[cat == c]
            if len(pc) == 0:
                continue
            _, c2, c01, c05 = flatness(pc)
            print(
                f"  cat{c}: chi2/ndf {c2:8.2f}   P<0.01: {c01:.4f}   P<0.05: {c05:.4f}   tracks {len(pc)}"
            )

    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.5))
        for label, p in results.items():
            ax.hist(
                p,
                bins=NBINS_P,
                range=(0, 1),
                histtype="step",
                linewidth=1.5,
                density=True,
                label=label,
            )
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel(f"track probability ({a.ip.upper()} IP, negative-IP tracks)")
        ax.set_ylabel("normalised tracks")
        ax.set_title(f"JP calibration closure: {len(sig)} tracks, {nev} events")
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print(f"\nwrote {a.plot}")


if __name__ == "__main__":
    main()
