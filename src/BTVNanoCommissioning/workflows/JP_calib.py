"""JetProbability track-probability calibration from (BTV) PFNano.

Fills, per track category, the distribution of minus the IP significance of
negative-IP tracks in jets: the input of the JetProbability calibration
(``TrackProbabilityCalibration``, records ``BTagTrackProbability3DRcd`` and
``BTagTrackProbability2DRcd``). The output is converted to the usual
``histoCat0`` ... ``histoCat9`` ROOT layout by ``scripts/jp_calib_to_root.py``,
which both ``JPCalibHandler`` (this framework) and the XML/SQLite writer
(https://github.com/mandrenguyen/trkProbCalibration) read.

Selection follows ``fillJPHistosFromForest.C`` of trkProbCalibration; the
category assignment follows CMSSW ``TrackClassFilter`` (which applies the
calibration), using the track momentum and pseudorapidity.

Input requirements (BTV nano, ``NANO:@BTV``):
- ``JetPFCands``: ``jetIdx``, ``pFCandsIdx``, ``dxyFromPV``, ``dzFromPV``,
  ``btagSip3dVal``, ``btagSip3dSig``, ``btagJetDistVal``, ``btagDecayLenVal``
- ``PFCands``: ``trkPt``, ``trkP``, ``trkEta``, ``trkChi2``, ``numberOfHits``,
  ``numberOfPixelHits``, ``lostInnerHits``
- optional ``JetPFCands_btagSip2dVal/Sig`` (2D calibration); stored with
  ``JetConstituentTableProducer`` patched to write them.
Store the IP columns at full precision (``btagIPPrecision = -1``): the default
10-bit mantissa is coarser than the 0.005-wide calibration bins.
"""

import awkward as ak
import hist
import numpy as np
from coffea import processor

from BTVNanoCommissioning.helpers.func import dump_lumi
from BTVNanoCommissioning.utils.AK4_parameters import correction_config as config
from BTVNanoCommissioning.utils.correction import load_lumi

# Track categories of the JetProbability calibration (Run 2/3 definitions).
# Must stay identical to the categories written into the calibration payload
# (e.g. writeJPXmlFromHists.C).
# (pMin, pMax, etaMin, etaMax, nHitsMin, nHitsMax, nPixMin, nPixMax, chiMin, chiMax, withFirstPixel)
JP_CATEGORIES = [
    (0.1, 999.0, 0.0, 4.5, 1, 50, 1, 99, 0.0, 5.0, -1),
    (0.1, 999.0, 0.0, 4.5, 1, 50, 1, 3, 0.0, 5.0, 1),
    (0.1, 3.0, 0.0, 1.0, 1, 50, 4, 99, 0.0, 5.0, 1),
    (3.0, 6.0, 0.0, 1.0, 1, 50, 4, 99, 0.0, 5.0, 1),
    (6.0, 999.0, 0.0, 1.0, 1, 50, 4, 99, 0.0, 5.0, 1),
    (0.1, 6.0, 1.0, 2.0, 1, 50, 4, 99, 0.0, 5.0, 1),
    (6.0, 12.0, 1.0, 2.0, 1, 50, 4, 99, 0.0, 5.0, 1),
    (12.0, 999.0, 1.0, 2.0, 1, 50, 4, 99, 0.0, 5.0, 1),
    (0.1, 18.0, 2.0, 4.5, 1, 50, 4, 99, 0.0, 5.0, 1),
    (18.0, 999.0, 2.0, 4.5, 1, 50, 4, 99, 0.0, 5.0, 1),
]
N_CAT = len(JP_CATEGORIES)
# Binning of the calibration histograms (as in the CMSSW payloads)
IPSIG_BINS, IPSIG_MIN, IPSIG_MAX = 10000, 0.0, 50.0

CUTFLOW = [
    "events",
    "lumimask",
    "jetConstituents",
    "inSelectedJets",
    "passTrackSel",
    "negativeIp3d",
    "ipSig3dInRange",
    "categorized3d",
]


def assign_category(p, abseta, nhits, npix, chi2, first_pixel):
    """Index of the first matching JP category, -1 if none (CMSSW TrackClassFilter)."""
    cat = ak.zeros_like(p, dtype=np.int32) - 1
    for i, (
        pmin,
        pmax,
        emin,
        emax,
        hmin,
        hmax,
        xmin,
        xmax,
        cmin,
        cmax,
        fp,
    ) in enumerate(JP_CATEGORIES):
        if fp == 1:
            pass_fp = first_pixel
        elif fp == -1:
            pass_fp = ~first_pixel
        else:
            pass_fp = ak.ones_like(first_pixel, dtype=bool)
        if cmin <= 0.01 and cmax <= 0.01:
            pass_chi = ak.ones_like(first_pixel, dtype=bool)
        else:
            pass_chi = (chi2 >= cmin) & (chi2 < cmax)
        passes = (
            (p > pmin)
            & (p < pmax)
            & (abseta > emin)
            & (abseta < emax)
            & (nhits >= hmin)
            & (nhits <= hmax)
            & (npix >= xmin)
            & (npix <= xmax)
            & pass_chi
            & pass_fp
        )
        cat = ak.where((cat < 0) & passes, i, cat)
    return cat


def select_tracks(cand, minJetPt=10.0, maxJetAbsEta=2.5):
    """JP calibration selection on JetPFCands (with ``.jet``/``.pf`` links).

    Returns ``(in_jet, trk_sel, category)``: constituents of selected jets, tracks
    passing the selection of fillJPHistosFromForest.C (trkProbCalibration), and the
    JP category of each constituent (-1 if none). Candidates without track details
    have trkPt = -1 and fail the pt > 1 cut.
    """
    jet, pf = cand.jet, cand.pf
    in_jet = (abs(jet.eta) < maxJetAbsEta) & (jet.pt >= minJetPt)
    deta = pf.eta - jet.eta
    dphi = (pf.phi - jet.phi + np.pi) % (2 * np.pi) - np.pi
    trk_sel = (
        in_jet
        & (pf.numberOfHits >= 8)
        & (pf.numberOfPixelHits >= 2)
        & (pf.trkPt > 1.0)
        & (pf.trkChi2 < 5.0)
        & (abs(cand.dxyFromPV) < 0.2)
        & (abs(cand.dzFromPV) < 17.0)
        & (cand.btagDecayLenVal < 5.0)
        & (abs(cand.btagJetDistVal) < 0.07)
        & (np.sqrt(deta**2 + dphi**2) < 0.3)
    )
    category = assign_category(
        pf.trkP,
        abs(pf.trkEta),
        pf.numberOfHits,
        pf.numberOfPixelHits,
        pf.trkChi2,
        pf.lostInnerHits == -1,  # valid hit in the first pixel barrel layer
    )
    return in_jet, trk_sel, category


class NanoProcessor(processor.ProcessorABC):
    def __init__(
        self,
        year="2026",
        campaign="",
        name="",
        isSyst=False,
        isArray=False,
        noHist=False,
        chunksize=75000,
        minJetPt=10.0,
        maxJetAbsEta=2.5,
    ):
        self._year = year
        self._campaign = campaign
        self.name = name
        self.chunksize = chunksize
        self.minJetPt = minJetPt
        self.maxJetAbsEta = maxJetAbsEta
        # The golden JSON is optional: campaigns without one in AK4_parameters
        # (e.g. new data-taking years) run without a lumi mask.
        self.lumiMask = None
        if campaign in config and "DC" in config[campaign].get("default", {}):
            self.lumiMask = load_lumi(campaign)
        else:
            print(
                f"JP_calib: no golden JSON configured for campaign '{campaign}', "
                "data will not be lumi-masked"
            )

    @staticmethod
    def _ipsig_hist():
        return hist.Hist(
            hist.axis.IntCategory(
                list(range(N_CAT)), name="cat", label="JP track category"
            ),
            hist.axis.Regular(
                IPSIG_BINS, IPSIG_MIN, IPSIG_MAX, name="ipsig", label="-IP significance"
            ),
            hist.storage.Weight(),
        )

    def process(self, events):
        dataset = events.metadata["dataset"]
        isRealData = not hasattr(events, "genWeight")
        cand = events.JetPFCands
        has2d = "btagSip2dSig" in cand.fields

        output = {
            "sumw": (
                float(len(events)) if isRealData else float(ak.sum(events.genWeight))
            ),
            "cutflow": {c: 0.0 for c in CUTFLOW},
            "ipsig3d": self._ipsig_hist(),
        }
        if has2d:
            output["ipsig2d"] = self._ipsig_hist()
            output["cutflow"].update({"negativeIp2d": 0.0, "categorized2d": 0.0})

        # event weight: 1 for data, genWeight for MC
        evw = (
            ak.ones_like(events.run, dtype=np.float64)
            if isRealData
            else ak.values_astype(events.genWeight, np.float64)
        )
        output["cutflow"]["events"] += float(ak.sum(evw))

        if isRealData and self.lumiMask is not None:
            req_lumi = self.lumiMask(events.run, events.luminosityBlock)
            output = dump_lumi(events[req_lumi], output)
            events, evw, cand = events[req_lumi], evw[req_lumi], cand[req_lumi]
        output["cutflow"]["lumimask"] += float(ak.sum(evw))

        w, _ = ak.broadcast_arrays(evw, cand.dxyFromPV)

        def count(mask, key):
            output["cutflow"][key] += float(ak.sum(w[mask]))

        count(ak.ones_like(cand.dxyFromPV, dtype=bool), "jetConstituents")
        in_jet, trk_sel, category = select_tracks(
            cand, self.minJetPt, self.maxJetAbsEta
        )
        count(in_jet, "inSelectedJets")
        count(trk_sel, "passTrackSel")

        variants = [("3d", cand.btagSip3dVal, cand.btagSip3dSig)]
        if has2d:
            variants.append(("2d", cand.btagSip2dVal, cand.btagSip2dSig))
        for tag, ipval, ipsig in variants:
            neg = trk_sel & (ipval < 0)
            count(neg, f"negativeIp{tag}")
            sig = -ipsig
            in_range = neg & np.isfinite(sig) & (sig >= IPSIG_MIN) & (sig < IPSIG_MAX)
            if tag == "3d":
                count(in_range, "ipSig3dInRange")
            filled = in_range & (category >= 0)
            count(filled, f"categorized{tag}")
            output[f"ipsig{tag}"].fill(
                cat=ak.to_numpy(ak.flatten(category[filled])),
                ipsig=ak.to_numpy(ak.flatten(sig[filled])),
                weight=ak.to_numpy(ak.flatten(w[filled])),
            )

        return {dataset: output}

    def postprocess(self, accumulator):
        return accumulator
