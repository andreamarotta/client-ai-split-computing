"""Orchestration architecture of the load-aware placement (journal version): placement agents on the clients, the
orchestrator and the inference server on the shared edge. Same visual language as fig_arch.py (Arial, gray nodes, blue
units); every label capitalized. Coordinates in pixels of a 200-dpi canvas, y pointing down.
Usage: .venv-export/bin/python figs/src/fig_orch.py figs/j_orch.pdf"""
import sys
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "mathtext.fontset": "custom",
                     "mathtext.it": "Arial:italic", "mathtext.rm": "Arial"})
W, H = 1000, 524
fig = plt.figure(figsize=(W / 200, H / 200))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
EDGE, NODE, UNIT, CTRL, GREY = "#333333", "#f0f0f0", "#dce8f5", "#fde9d9", "#555555"

def box(x0, y0, x1, y1, fc, r=6, lw=1.0, ec=EDGE):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=%d" % r, fc=fc, ec=ec, lw=lw))
def arrow(x0, y0, x1, y1, lw=1.0, ms=8, ls="-", col="black"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=lw, color=col, mutation_scale=ms,
                shrinkA=0, shrinkB=0, linestyle=ls))
def unit(x0, y0, x1, y1, title, note, fc):
    box(x0, y0, x1, y1, fc, r=3, lw=0.8)
    ax.text((x0 + x1) / 2, y0 + (y1 - y0) * (0.34 if note else 0.5), title, fontsize=7.6, ha="center", va="center")
    if note: ax.text((x0 + x1) / 2, y0 + (y1 - y0) * 0.69, note, fontsize=6.3, color=GREY, ha="center", va="center")

def client(y0, name, note):
    box(14, y0, 356, y0 + 212, NODE, r=10, lw=1.1)
    ax.text(32, y0 + 24, name, fontsize=8.6, fontweight="bold", va="center", ha="left")
    unit(40, y0 + 44, 330, y0 + 110, "Placement Agent", "Energy Profile: $E_{loc,i}$, $E_{cl,off,i}(c)$", CTRL)
    unit(40, y0 + 134, 330, y0 + 196, "Compute Unit", note, UNIT)
    arrow(185, y0 + 110, 185, y0 + 131, lw=0.7, ms=6)

client(10, "Client 1", "CPU / GPU / NPU")
client(302, "Client $n$", "CPU / GPU / NPU")
for k in range(3): ax.plot([185], [240 + 22 * k], marker="o", ms=2.2, color=GREY)

box(644, 10, 986, 514, NODE, r=10, lw=1.1)
ax.text(662, 34, "Edge Node", fontsize=8.6, fontweight="bold", va="center", ha="left")
box(668, 56, 962, 250, CTRL, r=3, lw=0.8)
ax.text(815, 82, "Orchestrator", fontsize=7.8, ha="center", va="center")
ax.text(815, 124, r"Savings Rate  $R=\frac{1}{\tau_w}\sum s_i$", fontsize=7.2, ha="center", va="center")
ax.text(815, 174, r"Offloading Enabled", fontsize=7.2, ha="center", va="center")
ax.text(815, 208, r"While  $R>\Delta P_s$", fontsize=7.2, ha="center", va="center")
box(668, 316, 962, 484, UNIT, r=3, lw=0.8)
ax.text(815, 344, "Inference Server", fontsize=7.8, ha="center", va="center")
ax.text(815, 394, r"Tail $T_{c_i^*}$ on the GPU", fontsize=7.2, ha="center", va="center")
ax.text(815, 444, r"Hold Power $\Delta P_s$ for $\tau_{tail}$", fontsize=7.2, ha="center", va="center")

# control plane (dashed): profile registration and request notifications, placement decisions
for ya, yo in ((72, 104), (364, 190)):
    arrow(330, ya, 668, yo, lw=0.8, ms=7, ls=(0, (4, 3)), col="#b0501c")
    arrow(668, yo + 26, 330, ya + 26, lw=0.8, ms=7, ls=(0, (4, 3)), col="#b0501c")
ax.text(500, 58, "Profile, Requests", fontsize=6.8, color="#b0501c", ha="center", va="center")
ax.text(500, 146, "Placement", fontsize=6.8, color="#b0501c", ha="center", va="center")
# data plane (solid): offloaded tensors
arrow(330, 175, 668, 372, lw=1.2, ms=9)
arrow(330, 467, 668, 430, lw=1.2, ms=9)
ax.text(500, 478, "Layer-$c_i^*$ Tensor", fontsize=6.8, ha="center", va="center")
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "j_orch.pdf")
