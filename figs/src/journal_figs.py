"""Figures and tables of the journal version (campaign G, GPU tail, compression, cost-model validation, LLM).
Reads the measurements in data/twometer and data/campaign_C through the analysis scripts there; writes figs/j_*.pdf
and figs/tables/*.tex (and PNG previews into the directory given as argv[1], if any).
Usage (from the repository root): .venv-export/bin/python figs/src/journal_figs.py [preview_dir]
Palette: categorical slots 1-4 of the reference data-viz palette (validated: adjacent CVD dE >= 12.6), always with a
second encoding (marker or line style) and a legend; diverging blue (offload cheaper) / gray / red (local cheaper)."""
import os, sys, json, glob, math, statistics as st, collections
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TW = os.path.join(ROOT, "data", "twometer")
sys.path.insert(0, TW)
import series_summary as S
import cost_model_loco as M

OUT = os.path.join(ROOT, "figs"); TAB = os.path.join(OUT, "tables"); os.makedirs(TAB, exist_ok=True)
PREV = sys.argv[1] if len(sys.argv) > 1 else None
COL, FULL = 3.5, 7.16                                     # IEEE column / page width [in]
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "font.size": 7, "axes.titlesize": 7.5,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444",
                     "axes.labelcolor": "#191919", "text.color": "#191919", "lines.linewidth": 1.4,
                     "axes.spines.top": True, "axes.spines.right": True, "legend.frameon": True,
                     "legend.edgecolor": "#666666", "legend.fancybox": False, "legend.framealpha": 1.0,
                     "patch.linewidth": 0.6})                          # every plot and every legend boxed
SER = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]       # categorical slots, fixed order
MK = ["o", "s", "^", "D"]
GRID = "#e6e6e6"
CL = S.CLIENTS
SHORT = {"cel": "Mini PC", "pi": "Raspberry Pi", "jet": "Jetson", "ai": "AI PC"}   # clients named by device
EDGE = {"rtx4090": "RTX 4090", "a6000": "RTX A6000"}
VIEWN = {"incr": "Incremental", "sys0": "Dedicated"}       # display names: lab hostnames stay out of the paper
BANDS = ["native", "20M", "5M", "1M"]
BLAB = {"native": "1 Gb/s", "20M": "20", "5M": "5", "1M": "1"}
DIV = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#519ced", "#efefef", "#f17a7b", "#a32223"])


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    if PREV: fig.savefig(os.path.join(PREV, name + ".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5); ax.set_axisbelow(True)


# ---------------------------------------------------------------- F1 placement map
WL = [("b1", "r50", "R50"), ("b1", "r152", "R152"), ("b1", "vgg", "VGG19"), ("b4", "mnv3", "MNv3"), ("b4", "effb0", "EffB0"),
      ("b4", "deits", "DeiT-S"), ("b4", "dqn", "DQN"), ("b5", "yolov8n", "YOLOn"), ("b5", "yolov8s", "YOLOs"), ("b6", "seg", "Seg"),
      ("b7", "wt", "Wh-t"), ("b7", "wb", "Wh-b"), ("b8", "q05", "Q0.5B"), ("b8", "q15", "Q1.5B"), ("b9", "vlm", "VLM")]


def fig_placement():
    fig, axs = plt.subplots(2, 1, figsize=(FULL, 3.0), sharex=True)
    rows = [(s, h) for s in M.SERVERS for h in CL]
    for ax, view, title in zip(axs, ["incr", "sys0"], ["Incremental (shared edge)", "Dedicated edge (server idle charged)"]):
        cache = {(s, h, b): S.load(s, h, b, view) for s in M.SERVERS for h in CL for b in {w[0] for w in WL}}
        Z = np.full((len(rows), len(WL) * 4), np.nan)
        for i, (s, h) in enumerate(rows):
            for j, (b, m, _) in enumerate(WL):
                for k, bw in enumerate(BANDS):
                    x = S.best(cache[(s, h, b)], m, bw)
                    if x: Z[i, 4 * j + k] = math.log2(x[1] / x[0])
        im = ax.imshow(np.clip(Z, -8, 8), cmap=DIV, norm=TwoSlopeNorm(0, -8, 8), aspect="auto", interpolation="nearest")
        for j in range(1, len(WL)): ax.axvline(4 * j - 0.5, color="white", lw=1.6)
        ax.axhline(3.5, color="white", lw=2.4)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels(["%s, %s" % (EDGE[s], SHORT[h]) for s, h in rows], fontsize=6)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", pad=3)
    axs[1].set_xticks([4 * j + 1.5 for j in range(len(WL))]); axs[1].set_xticklabels([w[2] for w in WL], fontsize=6.5)
    axs[1].set_xlabel("Workload (each block: 1 Gb/s, 20, 5, 1 Mb/s left to right)")
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.01, ticks=[-8, -4, 0, 4, 8])
    cb.ax.set_yticklabels(["1/256", "1/16", "1", "16", "256"], fontsize=6); cb.outline.set_linewidth(0.6)
    cb.set_label("Best offload / local energy\n(blue: offload cheaper)", fontsize=6.5)
    save(fig, "j_placement_map")


# ---------------------------------------------------------------- F2 energy vs bandwidth (R50, incr)
def fig_band():
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 1.75), sharey=True)
    for ax, h in zip(axs, CL):
        for s, ls, c in [("a6000", "-", SER[0]), ("rtx4090", "--", SER[1])]:
            D = S.load(s, h, "b1", "incr"); y = [S.best(D, "r50", bw)[1] for bw in BANDS]
            ax.plot(range(4), y, ls=ls, color=c, marker="o" if s == "a6000" else "s", ms=3.5, label="Best offload, " + EDGE[s])
        loc = S.best(S.load("a6000", h, "b1", "incr"), "r50", "native")[0]
        ax.axhline(loc, color="#191919", lw=1.0, ls=":", label="Local")
        ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels([BLAB[b] for b in BANDS])
        ax.set_yticks([0.01, 0.1, 1, 10]); ax.set_yticklabels(["0.01", "0.1", "1", "10"]); ax.minorticks_off()
        ax.set_title(SHORT[h], loc="left"); grid(ax); ax.set_xlabel("Uplink [Mb/s]")
    axs[0].set_ylabel("ResNet-50 energy / inference [J]")
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=2.6)
    save(fig, "j_energy_band")


# ---------------------------------------------------------------- F3 GPU tail
def fig_tail():
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for k, srv in enumerate(["a6000", "rtx4090"]):
        pts = []
        for f in glob.glob(os.path.join(TW, "*", "tm_*_%s*_b*.json" % srv)):
            if "_b8" in f or "_b9" in f or "_c1" in f: continue
            d = json.load(open(f)); I = d["idle"]; w0 = I["server_wall_W"]
            for r in d["runs"]:
                if r["placement"] == "local" or r.get("bg", 0) or r.get("fps", "max") != "max" or not r["n"]: continue
                pts.append((r["dt"] / r["n"], r["server_wall_W"] - w0))
        plateau = st.median(p[1] for p in pts if 1 <= p[0] <= 6)
        edges = np.logspace(-1.3, 1.8, 16); xs, ys = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            v = [p[1] / plateau for p in pts if a <= p[0] < b]
            if len(v) >= 5: xs.append(math.sqrt(a * b)); ys.append(st.median(v))
        ax.plot(xs, ys, MK[k], color=SER[k], ms=4, ls="none", label="%s (+%.0f W plateau)" % (EDGE[srv], plateau))
    g = np.logspace(-1.3, 1.8, 200)
    ax.plot(g, np.minimum(1, 16 / g), color="#191919", lw=1.0, ls="--", label="Model min(1, 16 s / gap)")
    ax.set_xscale("log"); ax.set_ylim(0, 1.35); grid(ax, "both")
    ax.set_xlabel("Time between requests [s]"); ax.set_ylabel("Server wall power above idle\n(fraction of plateau)")
    ax.legend(loc="lower left")
    save(fig, "j_gpu_tail")


# ---------------------------------------------------------------- F4 compression
def fig_codec():
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.8), sharey=True)
    for ax, (h, f) in zip(axs, [("cel", "celeron/tm_cel_a6000_c1.json"), ("jet", "jetson/tm_jet_a6000_c1.json")]):
        d = json.load(open(os.path.join(TW, f))); idle = d["idle"]["server_wall_W"]; agg = collections.defaultdict(list)
        for r in d["runs"]:
            if r["placement"] != "local": agg[(r["model"], r["placement"], r["bw"], r["codec"])].append(S.energy(r, idle, "incr"))
        med = {k: st.median(v) for k, v in agg.items()}
        for k, c in enumerate(["fp16", "int8", "int8z"]):
            y = [st.median(med[(m, pl, bw, c)] / med[(m, pl, bw, "fp32")] for (m, pl, b2, cc) in med if b2 == bw and cc == c) for bw in BANDS]
            ax.plot(range(4), y, marker=MK[k], color=SER[k], ms=3.5, label={"fp16": "FP16", "int8": "INT8", "int8z": "INT8+zlib"}[c])
        ax.axhline(1, color="#191919", lw=0.8, ls=":")
        ax.set_xticks(range(4)); ax.set_xticklabels([BLAB[b] for b in BANDS]); ax.set_ylim(0, 1.4)
        ax.set_title(SHORT[h] + ", RTX A6000 edge", loc="left"); grid(ax); ax.set_xlabel("Uplink [Mb/s]")
    axs[0].set_ylabel("Offload energy / FP32\n(median over 6 cuts)")
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", bbox_to_anchor=(0.55, 1.0), ncol=3)
    save(fig, "j_codec")


# ---------------------------------------------------------------- F5 LOCO validation
def fig_loco():
    D = M.dataset()
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 1.85), sharex=True, sharey=True)
    for ax, h in zip(axs, CL):
        train = [c for c in CL if c != h]; P = M.fit(D, train); C = M.calibrate(D, h, P, 2)
        xs, ys, loc = [], [], []
        for key, (t, E, by, W) in D.items():
            if key[1] != h: continue
            xs.append(E); ys.append(M.predict(key, by, C, P)[1]); loc.append(key[3] == "local")
        xs, ys, loc = map(np.array, (xs, ys, loc))
        ax.plot(xs[~loc], ys[~loc], "o", ms=2.2, color=SER[0], alpha=0.55, mec="none", label="Offload")
        ax.plot(xs[loc], ys[loc], "D", ms=3.2, color=SER[1], mec="white", mew=0.4, label="Local")
        g = np.logspace(-3, 4, 10); ax.plot(g, g, color="#191919", lw=0.8)
        ax.fill_between(g, g / 1.25, g * 1.25, color="#efefef", lw=0)
        e = np.abs(ys - xs) / xs
        ax.text(0.04, 0.96, "Held out: %s\nMedian error %.0f %%" % (SHORT[h], 100 * np.median(e)), transform=ax.transAxes, va="top", fontsize=6.3)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-2, 5e3); ax.set_ylim(1e-2, 5e3); grid(ax, "both")
        ax.set_xlabel("Measured [J/inf]")
    axs[0].set_ylabel("Predicted [J/inf]"); axs[3].legend(loc="lower right")
    save(fig, "j_loco")


# ---------------------------------------------------------------- F6 LLM / VLM
def fig_llm():
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.7), sharey=True)
    for ax, (b, m, name) in zip(axs, [("b8", "q05", "Qwen2.5-0.5B"), ("b8", "q15", "Qwen2.5-1.5B"), ("b9", "vlm", "SmolVLM")]):
        x = np.arange(4); w = 0.26
        series = [("Local", "local", "native"), ("Offload, 1 Gb/s", None, "native"), ("Offload, 1 Mb/s", None, "1M")]
        for k, (lab, pl, bw) in enumerate(series):
            y = []
            for h in CL:
                Dd = S.load("a6000", h, b, "incr"); bst = S.best(Dd, m, bw)
                y.append(bst[0] if pl == "local" else bst[1])
            ax.bar(x + (k - 1) * w, y, w, color=SER[k], label=lab, edgecolor="white", lw=0.5, hatch=[None, None, "////"][k], zorder=3)
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([SHORT[h].replace("Raspberry Pi", "Raspberry\nPi") for h in CL]); grid(ax)
        ax.set_yticks([10, 30, 100, 300]); ax.set_yticklabels(["10", "30", "100", "300"]); ax.minorticks_off()
        ax.set_xlim(-0.5, 3.5); ax.set_ylim(8, 800); ax.tick_params(axis="x", length=0)
        ax.set_title(name + ", RTX A6000 edge", loc="left")
    axs[0].set_ylabel("Energy / request [J]")
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "j_llm")


# ---------------------------------------------------------------- F7 edge under load (campaign A)
def fig_load():
    """Energy per inference at the edge (GPU + CPU package sensors) vs served rate, both edges, R50 cut0 and cut6:
    open-loop rate sweeps and closed-loop client sweeps (1-32 clients), with E = P_ready / lambda + e fitted on the
    open-loop sweep (as in data/campaign_4090/compare_edges.txt)."""
    src = {"RTX A6000": os.path.join(ROOT, "data", "campaign_A", "results_A"),
           "RTX 4090": os.path.join(ROOT, "data", "campaign_4090", "results_4090net")}
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.95), sharey=True)
    for ax, cut in zip(axs, ["cut0", "cut6"]):
        for k, (edge, d) in enumerate(src.items()):
            pts = []
            for f in ("rate_r50_%s.json" % cut, "net_r50_%s.json" % cut):
                fp = os.path.join(d, f)
                if not os.path.exists(fp): continue
                for r in json.load(open(fp))["runs"]:
                    J = r["server_J_total"]; E = (J.get("package-0", 0) + J.get("gpu", 0)) / max(r["served"], 1)
                    if r["served"] > 0: pts.append((r["rate_served"], E, f.startswith("rate")))
            lam = np.array([p[0] for p in pts]); E = np.array([p[1] for p in pts]); ol = np.array([p[2] for p in pts])
            Pr, e = np.linalg.lstsq(np.c_[1 / lam[ol], np.ones(ol.sum())], E[ol], rcond=None)[0]   # fit: open-loop sweep
            ax.plot(lam, E, MK[k], color=SER[k], ms=3.2, mec="white", mew=0.4, ls="none",
                    label="%s: %.0f W / $\\lambda$ + %.0f mJ" % (edge, Pr, 1e3 * e) if cut == "cut0" else None)
            g = np.logspace(np.log10(lam.min()), np.log10(lam.max()), 100)
            ax.plot(g, Pr / g + e, color=SER[k], lw=0.9, ls="--")
            if cut == "cut6": ax.text(0.97, 0.93 - 0.09 * k, "%s: %.0f W, %.0f mJ" % (edge, Pr, 1e3 * e),
                                       transform=ax.transAxes, ha="right", fontsize=5.8, color="#191919")
        ax.set_xscale("log"); ax.set_yscale("log"); grid(ax, "both")
        ax.set_title("ResNet-50 " + cut + (" (input)" if cut == "cut0" else " (after GAP)"), loc="left")
        ax.set_xlabel("Served rate $\\lambda$ [req/s]")
    axs[0].set_ylabel("Edge energy / inference [J]\n(GPU + CPU sensors)")
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", bbox_to_anchor=(0.55, 1.0), ncol=1)
    save(fig, "j_edge_load")


# ---------------------------------------------------------------- F8 load-aware policy (trace-driven)
def fig_policy(pop=False):
    """pop=False: the 20-client evaluation of policy_sim.py (first journal draft) -> j_policy.pdf.
    pop=True: the 1000-client evaluation of policy_ext.py (96 scenarios) -> j_policy_pop.pdf, two rows: all the rates on
    logarithmic axes, and a zoom with linear axes on the rates at which offloading starts to pay."""
    keys = ["rtx4090/poisson/mixed", "rtx4090/bursty/mixed", "a6000/poisson/mixed", "a6000/bursty/mixed"]
    if not pop:
        d = json.load(open(os.path.join(TW, "policy_sim.json")))
        pols = [("local", "Always local"), ("client", "Client-only"), ("static", "Load-oblivious"), ("aware", "Load-aware")]
        fig, axs = plt.subplots(1, 4, figsize=(FULL, 1.85), sharey=True)
        for ax, key in zip(axs, keys):
            rows = d[key]; x = [r["rate_total"] for r in rows]
            for k, (p, lab) in enumerate(pols):
                ax.plot(x, [r[p]["J_req"] for r in rows], marker=MK[k], color=SER[k], ms=5.5 if p == "local" else 3.2,
                        lw=3.0 if p == "local" else 1.1, label=lab, ls="--" if p == "static" else "-", zorder=2 if p == "local" else 3)
            ax.plot(x, [r["oracle"]["J_req"] for r in rows], color="#191919", lw=1.0, ls=(0, (1, 1.2)), label="Offline Optimum", zorder=4)
            ax.set_xscale("log"); ax.set_yscale("log"); grid(ax, "both")
            ax.set_yticks([0.1, 1, 10, 100, 1000]); ax.set_yticklabels(["0.1", "1", "10", "100", "1000"]); ax.minorticks_off()
            sv, arr, _ = key.split("/"); ax.set_title("%s, %s Arrivals" % (EDGE[sv], arr.capitalize()), loc="left"); ax.set_xlabel("Aggregate rate [req/s]")
        axs[0].set_ylabel("Energy / request [J]\n(clients + edge, above idle)")
        hd, lb = axs[0].get_legend_handles_labels()
        fig.legend(hd, lb, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5)
        save(fig, "j_policy"); return
    d = collections.defaultdict(list)
    for k, v in json.load(open(os.path.join(TW, "policy_ext.json"))).items():
        cfg, scen, rate = k.split("|")
        if cfg == "base": d[scen].append({"rate_total": float(rate), **v})
    d = {s: sorted(r, key=lambda x: x["rate_total"]) for s, r in d.items()}
    pols = [("local", "Always Local"), ("client", "Client-Only"), ("static", "Load-Oblivious"), ("aware", "Load-Aware")]
    fig, axs = plt.subplots(2, 4, figsize=(FULL, 3.15), sharey="row", gridspec_kw={"hspace": 0.34})
    for j, key in enumerate(keys):
        for i in range(2):
            ax = axs[i, j]; rows = d[key] if i == 0 else [r for r in d[key] if r["rate_total"] >= 5]; x = [r["rate_total"] for r in rows]
            for k, (p, lab) in enumerate(pols):
                ax.plot(x, [r[p]["J_req"] for r in rows], marker=MK[k], color=SER[k], ms=5.5 if p == "local" else 3.2,
                        lw=3.0 if p == "local" else 1.1, label=lab, ls="--" if p == "static" else "-", zorder=2 if p == "local" else 3)
            ax.plot(x, [r["oracle"]["J_req"] for r in rows], color="#191919", lw=1.0, ls=(0, (1, 1.2)), label="Offline Optimum", zorder=4)
            grid(ax, "both")
            if i == 0:
                ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.012, 400)
                ax.set_yticks([0.1, 1, 10, 100, 1000]); ax.set_yticklabels(["0.1", "1", "10", "100", "1000"]); ax.minorticks_off()
                sv, arr, _ = key.split("/"); ax.set_title("%s, %s Arrivals" % (EDGE[sv], arr.capitalize()), loc="left")
            else:
                ax.set_ylim(0, 1.0); ax.set_xlim(0, max(x) * 1.05); ax.set_xlabel("Aggregate Rate [req/s]")
    axs[0, 0].set_ylabel("Energy / Request [J]"); axs[1, 0].set_ylabel("Energy / Request [J]\n(Zoom, Linear Axes)")
    hd, lb = axs[0, 0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=5)
    save(fig, "j_policy_pop")


# ---------------------------------------------------------------- tables
def tab_loco():
    D = M.dataset(); lines = []
    for view, level in (("incr", 1), ("incr", 2), ("sys0", 2)):
        for h in CL:
            train = [c for c in CL if c != h]; P = M.fit(D, train); C = M.calibrate(D, h, P, level)
            cal = {("a6000", h, "r50", "local", "native"), ("a6000", h, "dqn", "local", "native"), ("a6000", h, "r50", "cut0", "native")}
            if level >= 2: cal |= {("a6000", h, mm, "local", "native") for mm in M.PROBE.values()}
            err, cells = [], collections.defaultdict(dict)
            iw = {k: st.median(v) for k, v in M.IDLE_W.items()}
            for key, (t, E, by, W) in D.items():
                if key[1] != h: continue
                tp, Ep = M.predict(key, by, C, P)
                if view == "sys0": E, Ep = E + iw[key[:2]] * t, Ep + iw[key[:2]] * tp
                if key not in cal: err.append(abs(Ep - E) / E)
                for bb in (BANDS if key[3] == "local" else [key[4]]): cells[(key[0], key[2], bb)][key[3]] = (E, Ep)
            dec = []
            for c in cells.values():
                if len(c) < 2 or "local" not in c: continue
                best = min(c, key=lambda k: c[k][0]); pick = min(c, key=lambda k: c[k][1])
                dec.append((pick == best, c[pick][0] / c[best][0] - 1, c["local"][0] / c[best][0] - 1))
            lines.append("%s & %d & %s & %.0f & %.0f & %.0f & %.1f & %.0f & %.0f \\\\" % (
                VIEWN[view], level, SHORT[h], 100 * np.median(err), 100 * np.percentile(err, 90), 100 * np.mean([d[0] for d in dec]),
                100 * np.mean([d[1] for d in dec]), 100 * max(d[1] for d in dec), 100 * np.mean([d[2] for d in dec])))
        lines.append("\\midrule")
    body = "\n".join(lines[:-1])
    open(os.path.join(TAB, "loco.tex"), "w").write(
        "% generated by figs/src/journal_figs.py\n\\begin{tabular}{llcrrrrrr}\n\\toprule\n"
        "View & Cal. & Held-out client & \\multicolumn{2}{c}{Energy error [\\%]} & Right [\\%] & \\multicolumn{2}{c}{Regret [\\%]} & Always local [\\%] \\\\\n"
        " & & & Median & P90 & & Mean & Max & Mean regret \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")


def tab_codec():
    acc = collections.defaultdict(dict)
    for r in json.load(open(os.path.join(ROOT, "data", "campaign_C", "codec_acc.json"))): acc[(r["model"], r["cut"])][r["codec"]] = r
    names = {"r50": "ResNet-50", "vgg": "VGG-19", "deits": "DeiT-S"}
    lines = []
    for (m, cut), c in acc.items():
        if cut.startswith("cut6"): continue
        lines.append("%s & %s & %.0f & %.1f & %.1f & %.1f & %.1f & %+.1f \\\\" % (
            names[m], cut.replace("_", "\\_"), c["fp32"]["bytes"] / 1e3, c["fp32"]["bytes"] / c["fp16"]["bytes"], c["fp32"]["bytes"] / c["int8"]["bytes"],
            c["fp32"]["bytes"] / c["int8z"]["bytes"], 100 * c["int8z"]["agree_fp32"], 100 * (c["int8z"]["top1"] - c["fp32"]["top1"])))
    open(os.path.join(TAB, "codec.tex"), "w").write(
        "% generated by figs/src/journal_figs.py\n\\begin{tabular}{llrrrrrr}\n\\toprule\n"
        "Model & Cut & FP32 [kB] & \\multicolumn{3}{c}{Reduction (FP16, INT8, INT8+zlib)} & Agree [\\%] & $\\Delta$Top-1 [pp] \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_crossover():
    import crossover as X
    lines = []
    for view in ("incr", "sys0"):
        for sv in M.SERVERS:
            for bw in BANDS:
                cells = []
                for h in CL:
                    G, _ = X.crossover(h, sv, bw, view)
                    cells.append("--" if G == float("inf") else "$<$1" if G < 1 else "%.0f" % G)
                lines.append("%s & %s & %s & %s \\\\" % (VIEWN[view] if (sv, bw) == ("rtx4090", "native") else "", EDGE[sv] if bw == "native" else "", BLAB[bw], " & ".join(cells)))
            lines.append("\\addlinespace")
        lines[-1] = "\\midrule"
    lines = lines[:-1]
    slope = " & ".join("%.0f" % (1e3 * X.CAL[h]["P_act"] / X.CAL[h]["R"]) for h in CL)
    open(os.path.join(TAB, "crossover.tex"), "w").write(
        "% generated by figs/src/journal_figs.py (data/twometer/crossover.py)\n\\begin{tabular}{lllrrrr}\n\\toprule\n"
        "View & Edge & Uplink & " + " & ".join(SHORT[h] for h in CL) + " \\\\\n\\midrule\n"
        "\\multicolumn{3}{l}{Client mJ/GFLOP (local)} & " + slope + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    for f in (fig_placement, fig_band, fig_tail, fig_codec, fig_loco, fig_llm, fig_load, fig_policy, tab_loco, tab_codec, tab_crossover):
        f(); print("ok", f.__name__, flush=True)
    fig_policy(pop=True); print("ok fig_policy (1000 clients, Fig. 8 of the paper)", flush=True)
