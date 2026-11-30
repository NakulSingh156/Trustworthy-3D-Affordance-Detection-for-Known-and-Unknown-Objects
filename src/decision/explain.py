"""Presentation of a decision record — text and figure. No scoring happens here.

Every sentence is assembled from fields of the record returned by
`trust_score.evaluate_request`, so the explanation cannot say something the
decision logic did not decide.
"""
from __future__ import annotations

import numpy as np

from src.decision.trust_score import FACTORS, VERDICT_CRITERIA

FACTOR_LABEL = {"support": "Support (calibrated model evidence)", "coherence": "Coherence (one solid part)",
                "corroboration": "Corroboration (second model agrees)",
                "condition_reliability": "Condition reliability (measured honesty)"}


def _region_line(c: dict) -> str:
    return (f"region #{c['id']}: {c['n_points']} points ({c['share_of_object']:.0%} of the object), "
            f"centred at ({', '.join(f'{v:+.2f}' for v in c['centroid'])}); formed from "
            f"{c.get('origin', 'supported points')}")


def _check_lines(checks: list) -> list[str]:
    out = []
    for c in checks:
        tag = "mandatory" if c["mandatory"] else "advisory"
        out += [f"  {c['id']} {c['name']} [{tag}] .... {c['result'].upper()}",
                f"       checked : {c['what']}",
                f"       evidence: {c['evidence']}",
                f"       why     : {c['why']}",
                f"       impact  : {c['impact']}"]
    return out


def rationale(rec: dict) -> str:
    d = rec["decision"]
    if rec["selected"] is None:
        if not rec["candidates"]:
            return "No region can be acted on. " + " ".join(d["reasons"]) + "."
        best = max(rec["candidates"], key=lambda c: c["trust_score"])
        failed = [f"{c['id']} {c['name']} ({c['evidence']})" for c in best["checks"]
                  if c["mandatory"] and c["result"] == "fail"]
        return (f"No region can be acted on: every candidate fails a mandatory check. The highest-scoring "
                f"candidate (#{best['id']}, trust score {best['trust_score']:.1f}) fails {'; '.join(failed)}. "
                f"A mandatory failure is never outweighed by a high score.")
    c = next(c for c in rec["candidates"] if c["id"] == rec["selected"])
    f = c["factors"]
    strongest = max(FACTORS, key=lambda k: f[k]["contribution"])
    weakest = max(FACTORS, key=lambda k: 100 * f[k]["weight"] - f[k]["contribution"])
    passed = [f"{x['id']}" for x in c["checks"] if x["mandatory"] and x["result"] == "pass"]
    na = [f"{x['id']}" for x in c["checks"] if x["mandatory"] and x["result"] == "not applicable"]
    text = (f"Region #{c['id']} is the selected '{rec['request']['action']}' region because it passes every "
            f"mandatory check (C1, C2{', ' + ', '.join(passed) if passed else ''}"
            f"{'; ' + ', '.join(na) + ' not applicable' if na else ''}) and has the highest trust score among "
            f"candidates that do ({c['trust_score']:.1f}/100). Its strongest evidence is "
            f"{FACTOR_LABEL[strongest].split(' (')[0].lower()} — {f[strongest]['evidence']}. "
            f"The largest deduction comes from {FACTOR_LABEL[weakest].split(' (')[0].lower()} — "
            f"{f[weakest]['evidence']}. Verdict: {d['verdict']} — {'; '.join(d['reasons'])}.")
    n_alt = len(rec["candidates"]) - 1
    if n_alt:
        text += f" {n_alt} alternative region(s) were rejected or ranked lower (section F)."
    return text


def to_text(rec: dict) -> str:
    r, d = rec["request"], rec["decision"]
    seen = {True: "seen in training", False: "NOT seen in training", None: "familiarity unknown"}[
        r["object_type_seen_in_training"]]
    L = ["=" * 92,
         f"TRUST EVALUATION — action '{r['action']}' · object {r['object_type'] or 'unknown'} ({seen}) · "
         f"view {r['view']} · model {r['model']} (reference: {r['reference_model'] or 'none'})",
         f"config {rec['reproducibility']['config_hash']} · input {rec['reproducibility']['input_hash']} · "
         f"deterministic",
         "=" * 92,
         f"VERDICT: {d['verdict']}  →  {d['decision']}", ""]
    sel = next((c for c in rec.get("candidates", []) if c["id"] == rec["selected"]), None)

    L.append("A. PROPOSED ACTION")
    L.append(f"  '{r['action']}' on {_region_line(sel)}" if sel else
             f"  '{r['action']}' — no region selected")
    L += ["", "B. SUPPORTING EVIDENCE"]
    focus = sel or (max(rec["candidates"], key=lambda c: c["trust_score"]) if rec.get("candidates") else None)
    if focus:
        mc = focus["model_confidence"]
        L.append(f"  model confidence: mean calibrated probability {mc['mean']:.3f} (max {mc['max']:.3f}) "
                 f"— the model's own belief, reported separately from the trust score")
        for k in FACTORS:
            L.append(f"  {FACTOR_LABEL[k]}: {focus['factors'][k]['evidence']}")
    else:
        L.append("  none — see checks")
    L += ["", "C. VALIDATION RESULTS"]
    L += _check_lines(rec["request_checks"] + (focus["checks"] if focus else []))
    L += ["", "D. TRUST SCORE BREAKDOWN", f"  {rec['method']['formula']}"]
    if focus:
        L.append(f"  {'factor':42s} {'value':>6s} {'weight':>7s} {'contribution':>13s}   deduction")
        for k in FACTORS:
            f = focus["factors"][k]
            v = "  n/a" if f["value"] is None else f"{f['value']:6.3f}"
            L.append(f"  {FACTOR_LABEL[k]:42s} {v} {f['weight']:7.3f} {f['contribution']:13.1f}   "
                     f"{f['deduction'] or '—'}")
        L.append(f"  {'TRUST SCORE':42s} {'':6s} {'1.000':>7s} {focus['trust_score']:13.1f} / 100")
        b = focus["empirical_success"]
        if b:
            L.append(f"  historical evidence (held-out validation, not a guarantee): regions scoring "
                     f"{b['low']:.0f}–{b['high']:.0f} were correct in {b['success_rate']:.0%} of {b['n']} cases")
    L += ["", "E. DECISION RATIONALE", "  " + rationale(rec)]
    L += ["", "F. ALTERNATIVE ACTIONS"]
    alts = [c for c in rec.get("candidates", []) if not c.get("selected")]
    if not rec.get("candidates"):
        L.append("  none — no candidate region was found")
    elif not alts:
        L.append("  none — only one candidate region was found")
    for c in alts:
        L.append(f"  #{c['id']}: {_region_line(c)} · trust {c['trust_score']:.1f} · {c['verdict']}")
        L.append(f"       not selected: {c['why_not_selected']}")
    if rec.get("fragments_set_aside"):
        L.append(f"  {len(rec['fragments_set_aside'])} fragment(s) too small to count as evidence were set aside")
    t = rec["method"]["thresholds"]
    L += ["", "G. FINAL VERDICT", f"  {d['verdict']}: {VERDICT_CRITERIA[d['verdict']]}",
          f"  (thresholds: Trusted >= {t['trusted_at_least']:.0f}; Not Trusted < {t['not_trusted_below']:.0f})"]
    if rec.get("uncertainties"):
        L += ["", "UNCERTAINTIES / MISSING INFORMATION"] + [f"  - {u}" for u in rec["uncertainties"]]
    L += ["", "Note: a high trust score means the action is well supported by the evidence this system can "
              "measure; it is not proof that the action is correct."]
    return "\n".join(L)


def to_figure(rec: dict, xyz: np.ndarray, path) -> None:
    """Object with candidate regions, factor contributions, and the checks — one PNG, drawn at print size
    (6.4 in wide), so the font sizes are the sizes on a printed page."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10})
    fig = plt.figure(figsize=(6.4, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.85, 1.15], height_ratios=[1.0, 1.05], hspace=0.25, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0])
    a, e = np.radians(-60), np.radians(20)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    p = xyz @ (rx @ ry).T
    colour = np.full(len(xyz), "#DDE3E9", dtype=object)
    for c in rec.get("candidates", []):
        colour[c["points"]] = "#15703F" if c.get("selected") else ("#B23B3B" if not c["passes_mandatory"]
                                                                   else "#C46A00")
    o = np.argsort(-p[:, 2])
    ax.scatter(p[o, 0], p[o, 1], c=list(colour[o]), s=3, linewidths=0)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"'{rec['request']['action']}': green = selected,\norange = ranked lower,\n"
                 f"red = fails a mandatory check", fontsize=9.5)

    ax = fig.add_subplot(gs[0, 1])
    sel = next((c for c in rec.get("candidates", []) if c["id"] == rec["selected"]), None)
    focus = sel or (max(rec["candidates"], key=lambda c: c["trust_score"]) if rec.get("candidates") else None)
    if focus:
        names = [FACTOR_LABEL[k].split(" (")[0].replace("Condition reliability", "Condition\nreliability")
                 for k in FACTORS][::-1]
        maxes = [100 * focus["factors"][k]["weight"] for k in FACTORS][::-1]
        got = [focus["factors"][k]["contribution"] for k in FACTORS][::-1]
        ax.barh(names, maxes, color="#E3EEF6", label="maximum (weight × 100)")
        ax.barh(names, got, color="#1B5C8A", label="contribution")
        for i, (g, m) in enumerate(zip(got, maxes)):
            ax.text(m + 1.5, i, f"{g:.1f} / {m:.1f}", va="center", fontsize=9)
        ax.set_xlim(0, max(maxes) * 1.6)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        ax.set_title(f"trust score {focus['trust_score']:.1f} / 100", fontsize=10.5)
        ax.tick_params(labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(gs[1, :]); ax.axis("off")
    d = rec["decision"]
    col = {"Trusted": "#15703F", "Conditionally Trusted": "#C46A00", "Not Trusted": "#B23B3B",
           "Insufficient Evidence": "#7D8894"}[d["verdict"]]
    ax.text(0, 1.0, d["verdict"], fontsize=13, fontweight="bold", color=col, va="top")
    ax.text(0, 0.88, d["decision"], fontsize=9.5, va="top")
    y = 0.76
    checks = rec["request_checks"] + (focus["checks"] if focus else [])
    for c in checks:
        mark = {"pass": "✓", "fail": "✗", "unknown": "?", "not applicable": "–"}[c["result"]]
        ccol = {"pass": "#15703F", "fail": "#B23B3B", "unknown": "#C46A00", "not applicable": "#7D8894"}[c["result"]]
        ax.text(0, y, mark, color=ccol, fontsize=9.5, va="top", family="DejaVu Sans")
        ax.text(0.03, y, f"{c['id']} {c['name']}", color=ccol, fontsize=9.5, va="top")
        ax.text(0.035, y - 0.062, c["evidence"][:105] + ("…" if len(c["evidence"]) > 105 else ""),
                fontsize=8.5, color="#1F2933", va="top")
        y -= 0.128
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
