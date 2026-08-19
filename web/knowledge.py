"""Process knowledge: what a defect means, what caused it, and what to do about it.

WHY THIS MODULE EXISTS
----------------------
A classifier that says "silk_spot, 0.91" has not solved a manufacturer's problem.
It has solved a computer-vision problem. The gap between the two is this file.

The real complaints from a plant, and what each one needs:

1. **"It tells me what, never why."**
   A defect name does not say which machine to look at. Every entry below carries
   the upstream process step that produces it and the team that owns that step, so
   a finding routes to somebody instead of to a report.

2. **"A verdict isn't a decision."**
   FAIL does not say whether to scrap the coil, send it to rework, downgrade it to
   a lower grade, or release it. Those are four different costs. `disposition()`
   makes that call from severity, coverage and defect type.

3. **"We only find out it was systemic after we've scrapped a week of product."**
   One defective plate is noise; the same defect on 30% of a shift is a process
   fault bleeding money. The dashboards compare a defect's recent rate against its
   own baseline (see `web/routers/dashboard.py`) rather than against a fixed number
   somebody guessed.

4. **"Two defects on one plate get logged as one."**
   Handled by the multi-label head, not here — but the consequence lives here:
   several defect types usually mean several *different* causes, so the causes are
   reported per type rather than merged.

5. **"I can't prove to a customer what we shipped."**
   Every disposition is derived from stored fields and reproducible from the audit
   record months later.

WHAT THIS IS NOT
----------------
These cause attributions are the standard, well-documented ones for each defect
class in steel rolling, sheet forming and ferrite tile pressing. They are a
starting hypothesis for an engineer, not a diagnosis — the same surface mark can
have more than one cause, and only the plant knows its own line. The UI says so
wherever this data is shown; it must never be presented as a certainty.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# Dispositions — what actually happens to the material
# ---------------------------------------------------------------------------

RELEASE = "release"
DOWNGRADE = "downgrade"
REWORK = "rework"
SCRAP = "scrap"
HOLD = "hold"

DISPOSITIONS: Dict[str, Dict[str, str]] = {
    RELEASE: {
        "label": "Release",
        "detail": "No defect evidence. Ship against the original order.",
        "badge": "badge--pass",
    },
    DOWNGRADE: {
        "label": "Downgrade",
        "detail": "Cosmetic only. Sell to a lower surface grade rather than scrap.",
        "badge": "badge--info",
    },
    REWORK: {
        "label": "Rework",
        "detail": "Recoverable — regrind, repickle or crop the affected length.",
        "badge": "badge--warn",
    },
    SCRAP: {
        "label": "Scrap / reject",
        "detail": "Structural or extensive. Do not ship; return to melt or reject.",
        "badge": "badge--fail",
    },
    HOLD: {
        "label": "Hold for review",
        "detail": "The models are not confident enough to dispose of this material.",
        "badge": "badge--review",
    },
}

# Defects that compromise the metal itself rather than only its appearance. A
# cosmetic mark can be downgraded and sold; these cannot, because the material
# will fail in service or in the customer's forming press.
STRUCTURAL = {
    "crazing",        # crack network — propagates under load
    "inclusion",      # non-metallic matter — stress raiser, fails on forming
    "crack",
    "break",
    "blowhole",       # porosity — the tile fractures in assembly
    "crease",         # folded metal — a permanent thickness/strength discontinuity
    "waist_folding",
}

# Defects that are almost always surface-only. Ugly, sometimes unacceptable for a
# visible panel, but the metal underneath is sound.
COSMETIC = {"water_spot", "oil_spot", "patches", "silk_spot"}


# ---------------------------------------------------------------------------
# Per-defect process knowledge
# ---------------------------------------------------------------------------

PROCESS_KNOWLEDGE: Dict[str, Dict[str, str]] = {
    # --- NEU-DET: hot-rolled steel strip ------------------------------------
    "crazing": {
        "cause": "Thermal stress during cooling — an over-fast or uneven run-out "
                 "table quench, or a coiling temperature outside window.",
        "owner": "Run-out table / coiling",
        "action": "Check cooling header pattern and coiling temperature uniformity "
                  "across the width for this coil.",
    },
    "inclusion": {
        "cause": "Non-metallic matter rolled into the surface — deoxidation "
                 "products, entrained slag, or eroded refractory carried from the "
                 "caster.",
        "owner": "Steelmaking / continuous casting",
        "action": "Trace the heat number. Review ladle and tundish practice and "
                  "mould flux for that cast.",
    },
    "patches": {
        "cause": "Uneven oxide or coating coverage, usually incomplete descaling "
                 "or non-uniform cooling.",
        "owner": "Descaler / reheat furnace",
        "action": "Check descaler nozzle pressure and spray pattern; look for "
                  "blocked headers.",
    },
    "pitted_surface": {
        "cause": "Small corrosion cavities — over-pickling, spent acid, or "
                 "condensation during storage.",
        "owner": "Pickling line",
        "action": "Check acid concentration, bath temperature and immersion time; "
                  "review coil storage humidity.",
    },
    "rolled-in_scale": {
        "cause": "Furnace scale not removed before rolling and then pressed into "
                 "the strip by the work rolls.",
        "owner": "Reheat furnace / descaler",
        "action": "Check descaler header pressure and furnace atmosphere; scale "
                  "growth rises with soak time.",
    },
    "scratches": {
        "cause": "Mechanical contact — worn guides, damaged table rollers, or hard "
                 "particles carried on a roll.",
        "owner": "Mill mechanical / roll shop",
        "action": "Inspect side guides, table rollers and coiler wraps along the "
                  "line for a witness mark at the same width position.",
    },
    # --- GC10-DET: sheet metal ----------------------------------------------
    "punching_hole": {
        "cause": "Punch or die wear, misalignment, or incorrect clearance in the "
                 "press.",
        "owner": "Press shop / tooling",
        "action": "Measure punch-to-die clearance and check the tool for wear; "
                  "regrind or replace.",
    },
    "weld_line": {
        "cause": "The seam where two coils were joined at the entry welder. "
                 "Expected, not a fault in itself — but the joint is weaker and "
                 "must be tracked.",
        "owner": "Entry welder",
        "action": "Confirm the weld is within spec and crop the joint before "
                  "despatch if the order does not permit it.",
    },
    "crescent_gap": {
        "cause": "Edge material lost at the side trimmer — worn or misaligned "
                 "shear blades.",
        "owner": "Trimmer / side shear",
        "action": "Check blade clearance, overlap and wear; recentre the strip.",
    },
    "water_spot": {
        "cause": "Cooling or rinse water left to dry on the surface — failed "
                 "blow-off or an underperforming dryer.",
        "owner": "Cooling / drying section",
        "action": "Check air knife pressure and alignment, and dryer temperature.",
    },
    "oil_spot": {
        "cause": "Lubricant contamination — excess rolling oil, a hydraulic leak, "
                 "or a failed seal dripping onto the strip.",
        "owner": "Mill lubrication / maintenance",
        "action": "Find the leak above the pass line; review lubricant application "
                  "rate.",
    },
    "silk_spot": {
        "cause": "Fine streaked texture from uneven roll surface texture or "
                 "inconsistent lubrication across the width.",
        "owner": "Roll shop",
        "action": "Review roll grinding and texturing schedule; check for uneven "
                  "roll wear.",
    },
    "rolled_pit": {
        "cause": "Debris on the roll or strip pressed in during rolling, leaving a "
                 "periodic indentation.",
        "owner": "Roll shop / mill housekeeping",
        "action": "Check for a repeating pitch along the length — that gives the "
                  "roll circumference and identifies the roll.",
    },
    "crease": {
        "cause": "Folded metal from incorrect coiling tension or mishandling.",
        "owner": "Coiler / material handling",
        "action": "Review tension control at the coiler and crane handling "
                  "procedure.",
    },
    "waist_folding": {
        "cause": "Uneven tension across the width — a shape or flatness problem "
                 "folding the strip along its waist.",
        "owner": "Mill shape control",
        "action": "Check flatness measurement, roll bending and tension profile.",
    },
    # --- MT-Defect: sintered magnetic tile -----------------------------------
    "blowhole": {
        "cause": "Gas porosity — air trapped in the powder during pressing, or "
                 "binder not fully burned out before sintering.",
        "owner": "Pressing / sintering",
        "action": "Check powder fill, pressing dwell and the binder burn-out ramp.",
    },
    "break": {
        "cause": "Fracture from mechanical overload during pressing, demoulding or "
                 "handling.",
        "owner": "Pressing / handling",
        "action": "Check ejection force and handling fixtures between press and "
                  "kiln.",
    },
    "crack": {
        "cause": "Thermal or mechanical stress during sintering — usually too fast "
                 "a heating or cooling ramp.",
        "owner": "Sintering",
        "action": "Review the kiln profile; flatten the ramp through the quartz "
                  "inversion range.",
    },
    "fray": {
        "cause": "Edge chipping from grinding — worn wheel, excessive infeed, or "
                 "poor part support.",
        "owner": "Grinding",
        "action": "Dress or replace the wheel and reduce infeed rate.",
    },
    "uneven_grind": {
        "cause": "Non-uniform material removal — wheel wear, fixture play, or "
                 "inconsistent coolant.",
        "owner": "Grinding",
        "action": "Check wheel dressing interval, fixture clamping and coolant "
                  "delivery.",
    },
    "defect_free": {
        "cause": "No defect found. This is the classifier positively recognising a "
                 "clean surface, not merely failing to find one.",
        "owner": "—",
        "action": "Release against the original order.",
    },
}


def knowledge_for(slug: Optional[str]) -> Optional[Dict[str, str]]:
    """Process knowledge for a defect class, or None if the class is unknown."""
    if not slug:
        return None
    return PROCESS_KNOWLEDGE.get(slug)


def causes_for(defect_slugs: Sequence[str]) -> List[Dict[str, str]]:
    """One entry per defect, in the order given, skipping unknown classes.

    Deliberately not deduplicated by owner: two defects owned by the same team are
    still two separate things to check, and merging them loses the specific action.
    """
    found: List[Dict[str, str]] = []
    for slug in defect_slugs:
        entry = knowledge_for(slug)
        if entry:
            found.append({"defect": slug, **entry})
    return found


def disposition(
    verdict: str,
    severity: str,
    defect_slugs: Sequence[str],
    area_fraction: float = 0.0,
) -> Dict[str, str]:
    """What should physically happen to this material.

    A verdict is not a decision. FAIL covers everything from a cosmetic water mark
    that can still be sold at a lower grade, to a crack network that has to go back
    to melt — and those differ by orders of magnitude in cost. The rules:

    * anything the models could not settle confidently → HOLD, never a disposal;
    * any structural defect → SCRAP, regardless of how little of the surface it
      covers, because a crack does not become safe by being small;
    * purely cosmetic defects → DOWNGRADE when light, REWORK when extensive
      enough that reprocessing is cheaper than losing the grade;
    * everything else defective → REWORK.

    Returns the disposition record plus the reason, which is stored and shown
    rather than recomputed, so a decision stays explainable after the thresholds
    move.
    """
    slugs = [s for s in defect_slugs if s and s != "defect_free"]

    if verdict == "REVIEW" or (severity == "unlocalised" and not slugs):
        return {
            **DISPOSITIONS[HOLD],
            "key": HOLD,
            "reason": "The model was not confident enough to dispose of this "
                      "material automatically.",
        }

    if verdict == "PASS" and not slugs:
        return {
            **DISPOSITIONS[RELEASE],
            "key": RELEASE,
            "reason": "No defect evidence from either model.",
        }

    structural = [s for s in slugs if s in STRUCTURAL]
    if structural:
        names = ", ".join(structural)
        return {
            **DISPOSITIONS[SCRAP],
            "key": SCRAP,
            "reason": f"{names} affects the metal itself, not just its appearance. "
                      "Extent does not change that — this cannot be downgraded and "
                      "sold.",
        }

    if slugs and all(s in COSMETIC for s in slugs):
        if severity in ("critical", "major") or area_fraction >= 0.15:
            return {
                **DISPOSITIONS[REWORK],
                "key": REWORK,
                "reason": "Cosmetic, but over enough of the surface that "
                          "reprocessing beats losing the grade.",
            }
        return {
            **DISPOSITIONS[DOWNGRADE],
            "key": DOWNGRADE,
            "reason": "Surface appearance only — the material is sound and can be "
                      "sold to a lower surface grade.",
        }

    if not slugs:
        return {
            **DISPOSITIONS[HOLD],
            "key": HOLD,
            "reason": "Marked defective but no defect type was identified.",
        }

    return {
        **DISPOSITIONS[REWORK],
        "key": REWORK,
        "reason": "Recoverable by reprocessing the affected length.",
    }
