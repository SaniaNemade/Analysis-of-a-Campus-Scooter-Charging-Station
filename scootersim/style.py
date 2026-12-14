import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, PURPLE, GREY, RED = "#2a6fdb", "#e07b39", "#2f9e6e", "#7b5cc4", "#7a7a7a", "#c8453b"
POLICY_COLORS = {"No limit": GREY, "3 h limit": PURPLE, "2 h limit": BLUE, "1.5 h limit": GREEN}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 100,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})
