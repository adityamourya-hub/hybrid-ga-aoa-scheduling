"""
Draw every data figure of Chapters 3-5 from the saved results in ./results.

    Fig. 3.2   model inputs (household demand, tariffs)
    Fig. 5.1   S1 household load: unscheduled, MILP optimum, best hybrid run
    Fig. 5.2   allowed windows, preferred and optimal runs (S1, Rules-based ToD)
    Fig. 5.3   optimal true daily cost and peak import, 3 scenarios x 3 tariffs
    Fig. 5.4   optimal operation in S3 (hourly energy balance and SOC)
    Fig. 5.5   distribution of the final F over 30 runs
    Fig. 5.6   mean best-so-far convergence
    Fig. 5.7   mean optimality gap against evaluation budget
    Fig. 5.8   mean gap for the three battery representations (needs run_encoding.py)
    Fig. 5.9   cost-peak trade-off of the MILP optimum
    Fig. 5.10  effect of battery capacity

Usage:  python make_figures.py        (PNG files are written to ./figures)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from dsm.model import APPLIANCES, FIXED_LOAD, TARIFF_LABELS, TARIFFS
from dsm.runner import FIGURES, RESULTS, load_json

# Validated categorical palette (first three slots pass all-pairs CVD checks)
C_GA, C_AOA, C_HYB = "#257de0", "#f47230", "#00b894"
ALG_COLORS = {"GA": C_GA, "AOA": C_AOA, "Hybrid": C_HYB}
TARIFF_COLORS = {"flat": "#6b6b6b", "rules_tod": C_GA, "derc_tod": C_AOA}
C_UNSCHED = "#9a9a9a"
C_MILP = "#191919"
C_S2, C_S3 = "#00b894", "#6a4ce2"
LOW_SHADE, HIGH_SHADE = "#f7e7b4", "#f6c9cc"
HOURS = np.arange(24)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "lines.linewidth": 1.6, "xtick.color": "#555555", "ytick.color": "#555555",
})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}")


def step(ax, y, **kw):
    """Hourly profile drawn as a step (slot t covers t:00 to t+1:00)."""
    y = np.asarray(y)
    return ax.step(np.r_[HOURS, 24], np.r_[y, y[-1]], where="post", **kw)


def hour_axis(ax):
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Hour of day (IST)")


def shade_tariff(ax, tariff, label=True):
    price = np.asarray(TARIFFS[tariff])
    lo, hi = price.min(), price.max()
    if np.isclose(lo, hi):
        return
    for t in range(24):
        if np.isclose(price[t], lo):
            ax.axvspan(t, t + 1, color=LOW_SHADE, lw=0, zorder=0)
        elif np.isclose(price[t], hi):
            ax.axvspan(t, t + 1, color=HIGH_SHADE, lw=0, zorder=0)


def have(name):
    if (RESULTS / name).exists():
        return True
    print(f"  (skipped: results/{name} not found)")
    return False


# --------------------------------------------------------------------------
def fig3_2(e1):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]
    base = e1["baseline"]["rules_tod"]
    step(ax, FIXED_LOAD, color=C_MILP, label="Non-shiftable load")
    step(ax, base["load"], color=C_AOA, ls="--", label="Unscheduled total load")
    ax.set_title("(a) Household demand")
    ax.set_ylabel("Power (kW)")
    ax.set_ylim(0, 4.3)
    hour_axis(ax)
    ax.legend(loc="upper left")
    ax = axes[1]
    for k, lab in TARIFF_LABELS.items():
        step(ax, TARIFFS[k], color=TARIFF_COLORS[k], label=lab)
    ax.set_title("(b) Tariffs")
    ax.set_ylabel("Price (Rs/kWh)")
    ax.set_ylim(5, 9)
    hour_axis(ax)
    ax.legend(loc="lower left")
    save(fig, "fig3_2_model_inputs.png")


def fig5_1(e1, e2):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, tar, title in zip(axes, ("flat", "rules_tod"), ("(a) Flat tariff", "(b) Rules-based ToD tariff")):
        shade_tariff(ax, tar)
        step(ax, e1["baseline"][tar]["load"], color=C_UNSCHED, label="Unscheduled")
        step(ax, e1["milp"][f"S1|{tar}"]["load"], color=C_MILP, label="MILP optimum")
        hyb = e2["cases"][f"S1|{tar}"]["algorithms"]["Hybrid"]
        step(ax, hyb["best_solution"]["load"], color=C_HYB, ls="--", lw=1.4, label="Hybrid (best of 30)")
        ax.set_title(title)
        hour_axis(ax)
    axes[0].set_ylabel("Household load (kW)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Patch(color=LOW_SHADE, label="Low-price hours (-20 %)"),
                Patch(color=HIGH_SHADE, label="Peak hours (+20 %)")]
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig5_1_s1_load.png")


def fig5_2(e1):
    m = e1["milp"]["S1|rules_tod"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.grid(axis="y", visible=False)
    for i, app in enumerate(APPLIANCES):
        y = len(APPLIANCES) - 1 - i
        ax.barh(y, app.beta - app.alpha, left=app.alpha, height=0.7, color="#efefef", edgecolor="#bdbdbd", lw=0.6)
        ax.barh(y + 0.17, app.length, left=app.pref, height=0.28, color=C_UNSCHED)
        ax.barh(y - 0.17, app.length, left=m["starts"][i], height=0.28, color=C_HYB)
    ax.set_yticks(range(len(APPLIANCES)))
    ax.set_yticklabels([a.name for a in reversed(APPLIANCES)])
    hour_axis(ax)
    ax.legend(handles=[Patch(facecolor="#efefef", edgecolor="#bdbdbd", label="Allowed window"),
                       Patch(color=C_UNSCHED, label="Preferred (unscheduled) run"),
                       Patch(color=C_HYB, label="Optimal run, S1 / Rules-based ToD")],
              loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig5_2_appliance_schedule.png")


def fig5_3(e1):
    scen = ("S1", "S2", "S3")
    names = ("S1\nGrid only", "S2\nBattery,\nno wear cost", "S3\nBattery,\nwear cost")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(3)
    width = 0.26
    for j, tar in enumerate(TARIFFS):
        cost = [e1["milp"][f"{s}|{tar}"]["true_cost"] for s in scen]
        peak = [e1["milp"][f"{s}|{tar}"]["peak"] for s in scen]
        axes[0].bar(x + (j - 1) * width, cost, width - 0.03, color=TARIFF_COLORS[tar], label=TARIFF_LABELS[tar])
        axes[1].bar(x + (j - 1) * width, peak, width - 0.03, color=TARIFF_COLORS[tar], label=TARIFF_LABELS[tar])
        axes[0].axhline(e1["baseline"][tar]["cost"], color=TARIFF_COLORS[tar], ls=":", lw=1)
    axes[1].axhline(e1["baseline"]["flat"]["peak"], color=C_UNSCHED, ls=":", lw=1)
    axes[1].text(2.45, e1["baseline"]["flat"]["peak"] + 0.05, "unscheduled peak 3.95 kW",
                 ha="right", va="bottom", fontsize=7, color="#555555")
    axes[0].set_ylim(150, 220)
    axes[0].set_ylabel("True daily cost (Rs/day)")
    axes[0].set_title("(a) Energy + wear cost at the optimum (dotted: unscheduled)")
    axes[1].set_ylabel("Peak grid import (kW)")
    axes[1].set_title("(b) Peak grid import at the optimum")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", ncol=3)
    save(fig, "fig5_3_cost_peak_scenarios.png")


def fig5_4(e1):
    m = e1["milp"]["S3|rules_tod"]
    load = np.array(m["load"])
    pch, pdis = np.array(m["pch"]), np.array(m["pdis"])
    grid_to_load = load - pdis
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), gridspec_kw=dict(height_ratios=[1.5, 1]))
    ax = axes[0]
    shade_tariff(ax, "rules_tod")
    ctr = HOURS + 0.5
    ax.bar(ctr, grid_to_load, 0.8, color=C_GA, label="Grid to load")
    ax.bar(ctr, pdis, 0.8, bottom=grid_to_load, color=C_HYB, label="Battery to load")
    ax.bar(ctr, -pch, 0.8, color="#8fe0cf", label="Grid to battery (charging)")
    step(ax, load, color=C_MILP, lw=1.3, label="Household load")
    step(ax, m["imp"], color=C_AOA, ls="--", lw=1.3, label="Grid import")
    ax.axhline(0, color="#888888", lw=0.6)
    ax.set_ylabel("Power (kW)")
    ax.set_title("(a) Hourly energy balance, MILP optimum, S3 / Rules-based ToD")
    hour_axis(ax)
    ax.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.38))
    ax = axes[1]
    soc = 100 * np.array(m["soc"])
    ax.plot(np.arange(25), soc, color=C_HYB, marker="o", ms=3)
    ax.axhline(10, color="#888888", ls=":", lw=0.8)
    ax.axhline(90, color="#888888", ls=":", lw=0.8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("SOC (%)")
    ax.set_title("(b) Battery state of charge (limits 10-90 %, end >= start)")
    hour_axis(ax)
    fig.tight_layout()
    save(fig, "fig5_4_s3_operation.png")


def fig5_5(e2):
    titles = {"S1": "S1: Grid only, no battery", "S2": "S2: Battery, wear cost ignored",
              "S3": "S3: Battery, wear cost included"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, s in zip(axes, ("S1", "S2", "S3")):
        case = e2["cases"][f"{s}|rules_tod"]
        data = [case["algorithms"][a]["values"] for a in ("GA", "AOA", "Hybrid")]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color=C_MILP, lw=1.2),
                        flierprops=dict(marker="o", ms=3, markerfacecolor="none", markeredgecolor="#777777"))
        for patch, a in zip(bp["boxes"], ("GA", "AOA", "Hybrid")):
            patch.set_facecolor(ALG_COLORS[a])
            patch.set_edgecolor("white")
        ax.axhline(case["milp_F"], color=C_MILP, ls="--", lw=1, label="MILP optimum")
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["GA", "AOA", "Hybrid"])
        ax.set_title(titles[s], fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(f"Objective F ({e2['n_runs']} runs)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig5_5_final_F_boxplots.png")


def fig5_6(e2):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, s, title in zip(axes, ("S1", "S3"), ("(a) S1 grid only", "(b) S3 battery with wear cost")):
        case = e2["cases"][f"{s}|rules_tod"]
        for a in ("GA", "AOA", "Hybrid"):
            d = case["algorithms"][a]
            ax.plot(d["history_evals"], d["history"], color=ALG_COLORS[a], label=a, lw=1.5)
        ax.axhline(case["milp_F"], color=C_MILP, ls="--", lw=1, label="MILP optimum")
        ax.axvline(e2["budget"] / 2, color="#888888", ls=":", lw=1)
        ax.text(e2["budget"] / 2 + 40, 0.98, "hybrid switches GA -> AOA", fontsize=7,
                color="#555555", va="top", transform=ax.get_xaxis_transform())
        ax.set_xlim(0, e2["budget"])
        ax.set_xlabel("Objective-function evaluations")
        ax.set_title(title)
    f1 = e2["cases"]["S1|rules_tod"]["milp_F"]
    f3 = e2["cases"]["S3|rules_tod"]["milp_F"]
    axes[0].set_ylim(f1 - 0.006, f1 + 0.055)
    axes[1].set_ylim(f3 - 0.03, f3 + 0.24)
    axes[0].set_ylabel(f"Mean best-so-far F ({e2['n_runs']} runs)")
    axes[1].legend(loc="center right")
    save(fig, "fig5_6_convergence.png")


def fig5_7(e3):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    budgets = e3["budgets"]
    for ax, s, title in zip(axes, ("S1", "S3"), ("(a) S1 grid only", "(b) S3 battery (24 battery genes)")):
        for a in ("GA", "AOA", "Hybrid"):
            gaps = [e3["budget"][s][a][str(b)]["mean_gap"] for b in budgets]
            ax.plot(budgets, gaps, color=ALG_COLORS[a], marker="o", ms=4, label=a)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets)
        ax.set_xticklabels([f"{b // 1000}k" for b in budgets])
        ax.minorticks_off()
        ax.set_xlabel("Evaluation budget")
        ax.set_title(title)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("Mean optimality gap (%)")
    axes[0].legend(loc="upper right")
    save(fig, "fig5_7_gap_vs_budget.png")


def fig5_8(e8, e1):
    labels = e8["labels"]
    encs = ("direct", "rule", "lp")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(3)
    w = 0.26
    for ax, s, title in zip(axes, ("S2", "S3"), ("(a) Battery, wear cost ignored", "(b) Battery, wear cost included")):
        res = e8["results"][s]["encodings"]
        for j, a in enumerate(("GA", "AOA", "Hybrid")):
            means = [res[e][a]["mean_gap"] for e in encs]
            sds = [res[e][a]["std_gap"] for e in encs]
            ax.bar(x + (j - 1) * w, means, w - 0.03, yerr=sds, color=ALG_COLORS[a], label=a,
                   error_kw=dict(ecolor="#555555", lw=0.8, capsize=2))
        g = e1["greedy"][f"{s}|rules_tod"]["F"]
        gap = 100 * (g - e8["results"][s]["milp_F"]) / e8["results"][s]["milp_F"]
        ax.axhline(gap, color="#6a4ce2", ls="--", lw=1, label="Greedy rule-based scheduler")
        ax.set_xticks(x)
        ax.set_xticklabels([labels[e] for e in encs])
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0].set_ylabel("Gap to MILP optimum (%), mean +- s.d.")
    axes[0].legend(loc="upper right")
    save(fig, "fig5_8_battery_encoding.png")


def fig5_9(e4):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    cmap = plt.get_cmap("Blues")
    for ax, s, title in zip(axes, ("S1", "S3"), ("(a) S1 grid only", "(b) S3 battery with wear cost")):
        pts = e4["tradeoff"][s]
        xr = max(d["peak"] for d in pts) - min(d["peak"] for d in pts)
        yr = max(d["true_cost"] for d in pts) - min(d["true_cost"] for d in pts)
        labelled = []
        for d in pts:
            shade = cmap(0.35 + 0.6 * d["w2"] / 0.8)
            ax.scatter(d["peak"], d["true_cost"], s=30, color=shade, edgecolor="#1f3b63", lw=0.5, zorder=3)
            same = any(abs(d["peak"] - q[0]) < 1e-3 and abs(d["true_cost"] - q[1]) < 0.05 for q in labelled)
            if same:
                continue                                   # repeated optimum: label once
            near = any(abs(d["peak"] - q[0]) < 0.06 * xr and abs(d["true_cost"] - q[1]) < 0.06 * yr
                       for q in labelled)
            ax.annotate(f"{d['w2']:.2f}", (d["peak"], d["true_cost"]),
                        xytext=(-5, -3) if near else (5, 3), ha="right" if near else "left",
                        textcoords="offset points", fontsize=7, color="#555555")
            labelled.append((d["peak"], d["true_cost"]))
        ax.set_xlabel("Peak grid import (kW)")
        ax.set_title(title)
    axes[0].set_ylabel("Daily cost (Rs/day)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.5, 0.0, "Labels give the peak weight w2 (w1 = 0.8 - w2, w3 = 0.2); repeated optima are labelled once.",
             ha="center", fontsize=7, color="#555555")
    save(fig, "fig5_9_cost_peak_tradeoff.png")


def fig5_10(e5):
    s1 = e5["size"]["S1"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for s, color, lab in (("S2", C_S2, "S2 (wear ignored in scheduling)"), ("S3", C_S3, "S3 (wear in objective)")):
        caps = [0.0] + [d["capacity"] for d in e5["size"][s]]
        cost = [s1["true_cost"]] + [d["true_cost"] for d in e5["size"][s]]
        peak = [s1["peak"]] + [d["peak"] for d in e5["size"][s]]
        axes[0].plot(caps, cost, color=color, marker="o", ms=4, label=lab)
        axes[1].plot(caps, peak, color=color, marker="o", ms=4, label=lab)
    axes[0].set_ylabel("Energy + degradation cost (Rs/day)")
    axes[0].set_title("(a) True daily cost vs battery size")
    axes[1].set_ylabel("Peak grid import (kW)")
    axes[1].set_title("(b) Peak import vs battery size")
    for ax in axes:
        ax.set_xlabel("Battery capacity (kWh), power = 0.5C")
        ax.legend(loc="best")
    save(fig, "fig5_10_battery_size.png")


def fig0_overview(e1):
    """One-glance summary for the README: before / after load and the daily cost and peak."""
    base = e1["baseline"]["rules_tod"]
    s1 = e1["milp"]["S1|rules_tod"]
    s3 = e1["milp"]["S3|rules_tod"]
    cases = [("Today", C_UNSCHED, base["cost"], base["peak"]),
             ("Smart plan", C_GA, s1["true_cost"], s1["peak"]),
             ("Plan + battery", C_HYB, s3["true_cost"], s3["peak"])]
    fig = plt.figure(figsize=(11, 3.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.4, 1], hspace=0.7, wspace=0.28)
    ax = fig.add_subplot(gs[:, 0])
    shade_tariff(ax, "rules_tod")
    step(ax, base["load"], color=C_UNSCHED, lw=2.0, label="Today: everything runs when you want it")
    step(ax, s1["load"], color=C_GA, lw=2.0, label="Smart plan: appliances moved to better hours")
    step(ax, s3["imp"], color=C_HYB, lw=2.2, label="Plan + 5 kWh battery: power drawn from the grid")
    ax.text(13, 0.12, "cheap hours (-20 %)", ha="center", fontsize=7.5, color="#7a6420")
    ax.text(20, 0.12, "peak price (+20 %)", ha="center", fontsize=7.5, color="#8a3a3f")
    ax.set_ylim(0, 4.4)
    ax.set_ylabel("Power drawn (kW)")
    ax.set_title("One Delhi household, one day, Time-of-Day tariff", loc="left")
    hour_axis(ax)
    ax.legend(loc="upper left", fontsize=7.5)
    for row, (key, unit, fmt, title) in enumerate((("cost", "Rs/day", "Rs {:.0f}", "Daily cost (incl. battery wear)"),
                                                   ("peak", "kW", "{:.2f} kW", "Highest draw from the grid"))):
        bx = fig.add_subplot(gs[row, 1])
        vals = [c[2] if key == "cost" else c[3] for c in cases]
        bars = bx.barh(range(3), vals, color=[c[1] for c in cases], height=0.62)
        bx.set_yticks(range(3))
        bx.set_yticklabels([c[0] for c in cases], fontsize=8)
        bx.invert_yaxis()
        bx.set_title(title, fontsize=9, loc="left")
        bx.grid(visible=False)
        bx.set_xticks([])
        bx.spines["bottom"].set_visible(False)
        bx.set_xlim(0, max(vals) * 1.35)
        for b_, v in zip(bars, vals):
            bx.text(v, b_.get_y() + b_.get_height() / 2, " " + fmt.format(v), va="center", fontsize=8)
    save(fig, "fig0_overview.png")


def main():
    print("Drawing figures from ./results")
    e1 = load_json("e1_baseline_milp.json") if have("e1_baseline_milp.json") else None
    e2 = load_json("e2_comparison.json") if have("e2_comparison.json") else None
    if e1:
        fig0_overview(e1)
        fig3_2(e1)
        fig5_2(e1)
        fig5_3(e1)
        fig5_4(e1)
    if e1 and e2:
        fig5_1(e1, e2)
    if e2:
        fig5_5(e2)
        fig5_6(e2)
    if have("e3_budget.json"):
        fig5_7(load_json("e3_budget.json"))
    if e1 and have("e8_encoding.json"):
        fig5_8(load_json("e8_encoding.json"), e1)
    if have("e4_weights.json"):
        fig5_9(load_json("e4_weights.json"))
    if have("e5_battery.json"):
        fig5_10(load_json("e5_battery.json"))


if __name__ == "__main__":
    main()
