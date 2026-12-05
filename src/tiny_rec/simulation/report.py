"""Offline, portable output for the seeded simulation."""

from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt


def figure(output: Path, result: dict):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), layout="constrained")
    colors = {"reader": "#15766e", "docs": "#935038"}
    methods = ["base_rate", "fixed", "model"]
    for i, (app, data) in enumerate(result["apps"].items()):
        metrics = data["signal"]["metrics"]
        if metrics:
            axes[0].bar(
                np.arange(3) + (i - 0.5) * 0.34,
                [metrics["log_loss"][m] for m in methods],
                width=0.34,
                label=app,
                color=colors[app],
            )
            bins = metrics["calibration"]
            axes[1].scatter(
                [b["predicted"] for b in bins],
                [b["observed"] for b in bins],
                s=[12 + 0.35 * b["n"] for b in bins],
                color=colors[app],
                alpha=0.8,
                label=app,
            )
        loop = data["closed_loop"]
        lo, hi = loop["ci95"]
        axes[2].plot([lo, hi], [i, i], color=colors[app], linewidth=3)
        axes[2].scatter([loop["difference"]], [i], color=colors[app], zorder=3)
    axes[0].set(
        xticks=range(3),
        xticklabels=["Base rate", "Fixed", "L2"],
        ylabel="Mean log loss",
        title="Held-out prediction error",
    )
    axes[0].legend(frameon=False)
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#78918a", linewidth=1)
    axes[1].set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Predicted probability",
        ylabel="Observed frequency",
        title="Calibration by app",
    )
    axes[2].axvline(0, color="#78918a", linestyle="--", linewidth=1)
    axes[2].set(
        yticks=[0, 1],
        yticklabels=list(result["apps"]),
        ylim=(-0.65, 1.65),
        xlabel="Outcomes per assigned user, L2 − fixed",
        title="Ranking effect and 95% interval",
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.13)
    fig.savefig(output / "evaluation.png", dpi=145, facecolor="white")
    plt.close(fig)


def fmt(x):
    return f"{x:.3f}"


def esc(x):
    return html.escape(str(x))


def section(app, data):
    label = "Editorial reader" if app == "reader" else "Documentation portal"
    target = "retained bookmarks" if app == "reader" else "confirmed imports"
    fit, cold = data["signal"], data["first_feed"]
    metrics, loop = fit["metrics"], data["closed_loop"]
    if metrics:
        loss = metrics["log_loss"]
        perf = (
            f"<p>The candidate scored <b>{fmt(loss['model'])}</b> held-out log loss. "
            f"The calibrated fixed rule scored {fmt(loss['fixed'])} and the historical base rate scored "
            f"{fmt(loss['base_rate'])}. Test visits came from {metrics['test_actors']} users.</p>"
        )
        perf += "<table><tr><th>Reference</th><th>Relative improvement</th><th>95% interval for absolute loss reduction</th></tr>"
        for k in ("base_rate", "fixed"):
            lo, hi = metrics["gain_ci95"][k]
            perf += f"<tr><td>{esc(k.replace('_', ' '))}</td><td>{100 * metrics['relative_gain'][k]:.1f}%</td><td>{fmt(lo)} to {fmt(hi)}</td></tr>"
        perf += "</table>"
    else:
        perf = (
            f"<p>Candidate assessment ended with {esc(', '.join(fit['reasons']))}.</p>"
        )
    verdict = "Passed" if cold["passed"] else "Failed"
    txt = f"<section><h2>{label}</h2><h3>First feed after signup</h3><p>{verdict} across {cold['draws_per_group']} first-feed draws per preference group. The host excluded the onboarding examples from the eligible list, so every card measured is a different document.</p>"
    for i, ex in enumerate(cold["examples"]):
        counterpart = cold["topic_shares"][1 - i][i]
        own = cold["topic_shares"][i][i]
        txt += (
            f"<p><b>{esc(' + '.join(ex['selected']))}</b> accounted for {own:.0%} of first-feed slots "
            f"with these onboarding choices and {counterpart:.0%} with the other choices. "
            f"Example feed in order: {esc(', '.join(ex['first_feed_topics']))}.</p>"
        )
    paired = data["paired_signal"]
    if paired["with_detail"] is not None and paired["without_detail"] is not None:
        perf += (
            f"<p>On the same document with identical dwell and progress, adding <code>{esc(paired['action'])}</code> "
            f"changed the predicted probability from {paired['without_detail']:.1%} to {paired['with_detail']:.1%}.</p>"
        )
    txt += f"<h3>Predicting {target}</h3><p>Status: <b>{esc(fit['status'])}</b>. Training used {fit['counts']['train']} visits, tuning used {fit['counts']['tune']}, and testing used {fit['counts']['test']}.</p>{perf}"
    txt += (
        f"<h3>Effect on the feed</h3><p>Version {fit['version'] if loop['learned_active'] else 0} served in the learned arm. "
        f"{loop['actors_per_arm'][0]} users per arm received {loop['steps_per_actor']} opportunities each. "
        f"The shared VW version in the fixed and learned arms was {esc(loop['frozen_vw_versions']['fixed'])} and {esc(loop['frozen_vw_versions']['learned'])} respectively. "
        f"The fixed arm produced {fmt(loop['fixed_mean'])} {target} per assigned user and the learned arm "
        f"produced {fmt(loop['learned_mean'])}. Absolute difference: <b>{fmt(loop['difference'])}</b>, "
        f"95% actor-bootstrap interval [{fmt(loop['ci95'][0])}, {fmt(loop['ci95'][1])}]. "
        f"The simulated ranking effect is <b>{esc(loop['verdict'])}</b>.</p>"
    )
    txt += "<h3>Matched user walkthrough</h3><p>A separate fresh user starts each arm with the same request, hidden tastes, and random stream. The next feed is requested before the first visit’s explicit outcome arrives.</p>"
    for arm, trace in loop["trace"].items():
        snap = trace["prediction_at_cutoff"] or {}
        p = snap.get("probability")
        prob = fmt(p) if p is not None else "fixed rules"
        events = ", ".join(
            f"{v['action']} = {v['value']:.2f}"
            if type(v["value"]) is float
            else v["action"]
            for v in trace["early_observations"]
        )
        txt += (
            f"<details><summary>{esc(arm.title())} arm · {esc(trace['selected'])} · weight "
            f"{fmt(trace['profile_after']['weight'])}</summary><dl><dt>First feed</dt><dd>{esc(', '.join(trace['shown']))}</dd>"
            f"<dt>Selected</dt><dd>{esc(trace['selected'])}</dd><dt>Early observations</dt><dd>{esc(events)}</dd>"
            f"<dt>Probability at cutoff</dt><dd>{prob}</dd><dt>Private profile weight</dt><dd>{fmt(trace['weight_before'])} → "
            f"{fmt(trace['profile_after']['weight'])}</dd><dt>Next feed</dt><dd>{esc(', '.join(trace['next_feed']))}</dd></dl></details>"
        )
    check = data["leakage_retry"]
    txt += (
        f"<p>Timing and retry checks: <b>{'passed' if check['passed'] else 'failed'}</b>. "
        f"{check['duplicate_acks']} retried events received duplicate acknowledgements and left {check['training_rows_after_retry']} training row for this visit. "
        f"Original prediction and feature values were compared after later progress and outcome events arrived.</p></section>"
    )
    return txt


def write_report(output, results):
    figure(output, results)
    (output / "results.json").write_text(
        json.dumps(results, allow_nan=False, sort_keys=True, indent=2) + "\n"
    )
    text = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Tiny Rec simulation</title><style>
*{box-sizing:border-box}body{max-width:1050px;margin:auto;padding:36px 24px 64px;color:#172e32;
font:16px/1.55 system-ui,sans-serif;background:#fafbf8}h1,h2,h3{line-height:1.2}h1{font-size:2.7rem;font-weight:720}
h2{margin-top:2rem;font-size:1.8rem}h3{font-weight:650;font-size:1.12rem;margin-top:1.6rem}
section{border-top:1px solid #c9d5cc;margin-top:32px}img{width:100%;height:auto;background:white}
table{border-collapse:collapse;width:100%;text-align:left}th,td{padding:8px 6px;border-bottom:1px solid #d8e0db}
th{font-size:.9rem}a{color:#07594e}summary{cursor:pointer;padding:.45rem 0;color:#205a50}dt{font-weight:bold}
dd{margin:0 0 .45rem}details{border-top:1px solid #e0e6e0}code{font-size:.95em}
</style><main><h1>Tiny Rec simulation</h1>"""
    text += (
        f"<p>Replay seed <b>{results['seed']}</b>. Each application indexes {results['catalog_documents_per_app']} "
        f"text documents through the API. VW selects every feed position from {results['eligible_documents_per_app']} eligible documents.</p>"
        f"<p><b>Implementation checks {'passed' if results['passed'] else 'failed'}.</b> Prediction checks compare L2 to two baselines. "
        f"The randomized ranking trial separately measures the effect on subsequent simulated outcomes.</p>"
        '<p><a href="results.json">Machine-readable results</a> · <a href="simulation.sqlite">Trained SQLite snapshot</a></p>'
        '<img src="evaluation.png" alt="Held-out log loss, probability calibration, and per-user outcome differences">'
    )
    text += "".join(section(app, data) for app, data in results["apps"].items())
    text += "<section><h2>Negative controls</h2>"
    for name, result in results["controls"].items():
        text += f"<p><b>{esc(name.title())}</b> · {result['generated']} synthetic visits · status <b>{esc(result['status'])}</b>. {esc(', '.join(result.get('reasons', []))).replace('_', ' ')}.</p>"
    text += (
        "</section><section><h2>How to interpret the experiment</h2><p>Historical behavior, held-out outcomes and the closed-loop "
        "reader populations are synthetic. Hidden interest drives early activity and a later voluntary outcome through separate draws. "
        "The learner sees only timestamped visit evidence. The null control draws outcomes independently of activity. "
        "Promotion requires at least 2% relative held-out log-loss reduction over each baseline, positive lower bounds and acceptable calibration. "
        "Closed-loop outcome counts include all assigned users. Positive, negative or uncertain simulated effects need independent evaluation on real traffic.</p>"
        "<p>Reproduce with <code>tiny-rec simulate --seed "
        + str(results["seed"])
        + "</code>.</p></section></main></html>"
    )
    (output / "report.html").write_text(text)
