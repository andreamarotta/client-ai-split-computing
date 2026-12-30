"""Fig. 1 of the journal version (output figs/j_arch.pdf): reference architecture, capitalized labels.
Same width as the conference figure (396 pt), slightly taller (94 pt), so that every label keeps a margin from the
boxes, the arrows and the other labels. Coordinates are in pixels of a 200-dpi canvas, y pointing down."""
import sys
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "Arial", "font.weight": "normal", "pdf.fonttype": 42, "mathtext.fontset": "custom",
                     "mathtext.it": "Arial:italic", "mathtext.rm": "Arial"})
W, H = 1100, 262
NW = 424                                                    # width of a node
fig = plt.figure(figsize=(W / 200, H / 200))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
EDGE, NODE, UNIT, METER, GREY = "#333333", "#f0f0f0", "#dce8f5", "#c4c4c4", "#555555"

def box(x0, y0, x1, y1, fc, r=6, lw=1.0, ec=EDGE):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=%d" % r,
                                fc=fc, ec=ec, lw=lw))
def arrow(x0, y0, x1, y1, lw=0.9, ms=7):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=lw, color="black",
                mutation_scale=ms, shrinkA=0, shrinkB=0))

def node(x0, title, acc_note, labels, brace_label):
    x1 = x0 + NW
    box(x0, 6, x1, H - 6, NODE, r=10, lw=1.1)
    ax.text(x0 + 18, 30, title, fontsize=9, fontweight="bold", va="center", ha="left")
    cpu = (x0 + 26, x0 + 136); acc = (x0 + 192, x0 + 404)
    box(cpu[0], 50, cpu[1], 108, UNIT, r=3, lw=0.8); ax.text(sum(cpu) / 2, 79, "CPU", fontsize=8, ha="center", va="center")
    box(acc[0], 50, acc[1], 108, UNIT, r=3, lw=0.8)
    ax.text(sum(acc) / 2, 68, "Accelerator", fontsize=8, ha="center", va="center")
    ax.text(sum(acc) / 2, 91, acc_note, fontsize=6.5, color=GREY, ha="center", va="center")   # note inside the box
    xs = [x0 + 44, x0 + 118, x0 + 192, x0 + 266]
    yq = 146                                                                # top of the layer squares
    for i, x in enumerate(xs):
        ax.add_patch(Rectangle((x, yq), 26, 26, fc="white", ec="black", lw=0.9))
        if i: arrow(xs[i - 1] + 26, yq + 13, x, yq + 13)
    ax.text(xs[0] + 13, yq - 17, labels[0], fontsize=7.5, ha="center", va="center")
    ax.text(xs[3] + 13, yq - 17, labels[1], fontsize=7.5, ha="center", va="center")
    arrow(xs[2] + 13, 112, xs[2] + 13, yq - 4, lw=0.7, ms=5)     # unit executing the layers
    bx0, bx1 = xs[0], xs[3] + 26                                            # bracket under the layers
    ax.plot([bx0, bx0, bx1, bx1], [yq + 32, yq + 38, yq + 38, yq + 32], color="black", lw=0.8)
    ax.plot([(bx0 + bx1) / 2] * 2, [yq + 38, yq + 43], color="black", lw=0.8)
    ax.text((bx0 + bx1) / 2, yq + 66, brace_label, fontsize=8, ha="center", va="center")
    mx0 = x1 - 14 - 118; box(mx0, H - 6 - 12 - 30, mx0 + 118, H - 6 - 12, METER, r=2, lw=0.6, ec="#888888")
    ax.text(mx0 + 59, H - 6 - 12 - 15, "Energy Meter", fontsize=6.5, ha="center", va="center")

xc, xe = 16, W - 16 - NW
node(xc, "Client Node", "(NPU / GPU / None)", ("1", "$c$"), "Head $H_c$")
node(xe, "Edge Node", "(Discrete GPU)", ("$c$+1", "$L$"), "Tail $T_c$")
ym = 131
arrow(xc + NW + 6, ym, xe - 6, ym, lw=1.4, ms=11)
ax.text((xc + NW + xe) / 2, ym - 27, "Layer-$c$ Tensor", fontsize=8, ha="center", va="center")
ax.text((xc + NW + xe) / 2, ym + 24, "Network Link", fontsize=7, color=GREY, ha="center", va="center")
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "arch.pdf")
