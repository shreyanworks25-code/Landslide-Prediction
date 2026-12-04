"""Generate the three 300-DPI IEEE paper figures from benchmark CSVs.

Run from the root of your cloned Landslide-Prediction repository:
    python generate_paper_figures.py

Reads:
    results/paper_repeated_cv_all12.csv
    results/paper_loro_summary_all12.csv
    results/paper_loro_per_region_all12.csv

Writes:
    figures/fig1_workflow.png
    figures/fig2_cv_vs_loro.png
    figures/fig3_per_region_diagnostics.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

RES_DIR = "results"
OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

cv_df = pd.read_csv(os.path.join(RES_DIR, "paper_repeated_cv_all12.csv"))
lsum = pd.read_csv(os.path.join(RES_DIR, "paper_loro_summary_all12.csv"))
ldet = pd.read_csv(os.path.join(RES_DIR, "paper_loro_per_region_all12.csv"))

SHORT_MAP = {
    "Slope-Only RF (avg_slope,max_slope,std_slope)": "Slope-Only RF (3 feat.)",
    "HistGradientBoosting": "HistGradientBoost",
    "Logistic Regression": "Logistic Reg.",
    "MLP Neural Net": "MLP Neural Net",
    "Majority Baseline": "Majority Baseline",
}


def clean_name(name: str) -> str:
    return SHORT_MAP.get(name, name)


def make_fig1_workflow() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.35), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc="#F4F7FB", ec="#1E3A5F", tc="#1E3A5F"):
        box = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top",
                fontsize=8.5, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center",
                fontsize=7.3, color="#1F2937", linespacing=1.28)

    def arrow(x1, y1, x2, y2, color="#1E3A5F"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",
                            color=color, lw=1.3),
        )

    draw_box(0.1, 0.55, 2.05, 2.1, "1. Sen12Landslides",
             "5 S2 Shards (6 Regions)\n2,500 Patches (128x128)\n10 m | 15 Timestamps\n52%–60% Pos. Balance",
             fc="#EEF2FF", ec="#1D4ED8", tc="#1E3A8A")
    draw_box(2.55, 0.55, 2.25, 2.1, "2. Patch Features",
             "18 Predictors (no cloud):\n• 6 DEM Topo (t=14)\n• 6 Spectral (15-step)\n• 3 SCL + 3 Red-Edge\n+ 3-Feat. Slope Baseline",
             fc="#F0FDFA", ec="#0F766E", tc="#115E59")
    draw_box(5.20, 1.78, 2.20, 1.25, "3A. 5x5 Repeated CV",
             "Inside-fold Scaling\n12 Classifiers + 2 Base\nIn-Distribution Bound",
             fc="#F8FAFC", ec="#475569", tc="#1E293B")
    draw_box(5.20, 0.18, 2.20, 1.25, "3B. 6-Region LORO",
             "Hold Out 1 Region/Fold\nMacro & Patch-Pooled\nTrue Geographic Shift",
             fc="#FEF2F2", ec="#B91C1C", tc="#991B1B")
    draw_box(7.80, 0.55, 2.10, 2.1, "4. Transfer Audit",
             "BAcc, MCC & ROC-AUC\nPaired Diff. vs Slope-RF\nPer-Region Pred+ Rate:\nThreshold vs. Ranking",
             fc="#FFFBEB", ec="#B45309", tc="#92400E")

    arrow(2.23, 1.60, 2.47, 1.60)
    arrow(4.88, 1.95, 5.12, 2.35, color="#475569")
    arrow(4.88, 1.25, 5.12, 0.85, color="#B91C1C")
    arrow(7.48, 2.35, 7.72, 1.90, color="#475569")
    arrow(7.48, 0.85, 7.72, 1.30, color="#B91C1C")

    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(OUT_DIR, "fig1_workflow.png"), bbox_inches="tight")
    plt.close()


def make_fig2_cv_vs_loro() -> None:
    cv_local = cv_df.copy()
    cv_local["CV_BAcc_Mean"] = cv_local["CV_BAcc"].str.split("±").str[0].astype(float)
    merged = pd.merge(cv_local[["Model", "CV_BAcc_Mean"]], lsum, on="Model")
    merged["Label"] = merged["Model"].map(clean_name)
    merged = merged.sort_values("LORO_BAcc_Mean", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(6.8, 4.35), dpi=300)
    y_pos = np.arange(len(merged))

    slope_loro = merged.loc[merged["Label"] == "Slope-Only RF (3 feat.)", "LORO_BAcc_Mean"].values[0]
    ax.axvline(slope_loro, color="#0F766E", linestyle="--", linewidth=1.15, alpha=0.8, zorder=1)
    ax.text(slope_loro, len(merged) - 0.15, f"Slope-Only LORO ({slope_loro:.3f})",
            color="#0F766E", fontsize=7.8, fontweight="bold", ha="center", va="bottom")

    for i, row in merged.iterrows():
        ax.plot([row["LORO_BAcc_Mean"], row["CV_BAcc_Mean"]], [i, i],
                color="#94A3B8", linewidth=1.8, zorder=2)

    ax.errorbar(merged["LORO_BAcc_Mean"], y_pos, xerr=merged["LORO_BAcc_Std"],
                fmt="o", color="#DC2626", ecolor="#FCA5A5", elinewidth=1.4, capsize=2.5,
                markersize=5.8, label="6-Region LORO (Mean ± Std)", zorder=4)
    ax.scatter(merged["CV_BAcc_Mean"], y_pos, color="#1D4ED8", s=40, marker="s",
               label="5×5 Repeated Stratified CV", zorder=5)

    ax.text(0.895, len(merged) - 0.15, "Δ BAcc", ha="center", va="bottom",
            fontsize=8, fontweight="bold", color="#334155")
    for i, row in merged.iterrows():
        drop = row["LORO_BAcc_Mean"] - row["CV_BAcc_Mean"]
        lbl_txt = f"{drop:+.2f}" if row["Label"] != "Majority Baseline" else "0.00"
        ax.text(0.895, i, lbl_txt, va="center", ha="center", fontsize=7.8,
                color="#991B1B" if drop <= -0.15 else "#334155")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(merged["Label"])
    for lbl in ax.get_yticklabels():
        if "Slope-Only" in lbl.get_text():
            lbl.set_color("#0F766E")
            lbl.set_fontweight("bold")

    ax.set_xlim(0.45, 0.935)
    ax.set_ylim(-0.7, len(merged) + 0.35)
    ax.set_xlabel("Balanced Accuracy")
    ax.set_title("In-Distribution 5×5 CV vs. Out-of-Region 6-Fold LORO Drop", pad=24, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.095), ncol=2, frameon=False, fontsize=8.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_cv_vs_loro.png"), bbox_inches="tight")
    plt.close()


def make_fig3_per_region() -> None:
    keep_models = [
        "Naive Bayes", "AdaBoost", "Logistic Regression", "SVM (RBF)",
        "Slope-Only RF (avg_slope,max_slope,std_slope)",
        "HistGradientBoosting", "XGBoost", "Random Forest",
        "Gradient Boosting", "Extra Trees", "MLP Neural Net",
    ]
    reg_order = ["chimanimani", "dominicamaria", "hiroshima", "italy", "itogon", "kyrgyzstan1"]
    reg_labels = ["Chim.", "Dom.", "Hiro.", "Italy", "Itog.", "Kyrg."]

    sub = ldet[ldet["Model"].isin(keep_models)].copy()
    piv_bacc = sub.pivot(index="Model", columns="Region", values="bacc").loc[keep_models, reg_order]
    piv_pred = sub.pivot(index="Model", columns="Region", values="pred_pos_rate").loc[keep_models, ["dominicamaria", "itogon"]]
    row_labels = [clean_name(m) for m in keep_models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 4.15), gridspec_kw={"width_ratios": [1.35, 1.0]}, dpi=300)

    im = ax1.imshow(piv_bacc.values, cmap="RdYlGn", vmin=0.48, vmax=0.95, aspect="auto")
    ax1.set_xticks(np.arange(len(reg_labels)))
    ax1.set_xticklabels(reg_labels, fontsize=8.2)
    ax1.set_yticks(np.arange(len(row_labels)))
    ax1.set_yticklabels(row_labels, fontsize=8.2)
    ax1.set_title("(a) Per-Region LORO Balanced Accuracy", fontsize=9.4, fontweight="bold", pad=16)
    for i in range(piv_bacc.shape[0]):
        for j in range(piv_bacc.shape[1]):
            val = piv_bacc.values[i, j]
            txt_col = "white" if (val < 0.56 or val > 0.87) else "#111827"
            ax1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color=txt_col, fontweight="medium")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)

    y_idx = np.arange(len(row_labels))
    bar_h = 0.36
    ax2.barh(y_idx - bar_h / 2, piv_pred["dominicamaria"].values * 100, height=bar_h,
             color="#2563EB", label="Dominica (True 58.4%)")
    ax2.barh(y_idx + bar_h / 2, piv_pred["itogon"].values * 100, height=bar_h,
             color="#DC2626", alpha=0.85, label="Itogon (True 56.1%)")
    ax2.axvline(58.4, color="#1D4ED8", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.axvline(56.1, color="#991B1B", linestyle=":", linewidth=1.0, alpha=0.8)
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Predicted Positive Rate (%)")
    ax2.set_title("(b) Default 0.5 Threshold Shift", fontsize=9.4, fontweight="bold", pad=16)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.07), ncol=2, frameon=False, fontsize=7.3, columnspacing=0.9)

    plt.tight_layout(w_pad=1.0)
    plt.savefig(os.path.join(OUT_DIR, "fig3_per_region_diagnostics.png"), bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_fig1_workflow()
    make_fig2_cv_vs_loro()
    make_fig3_per_region()
    print("Saved fig1_workflow.png, fig2_cv_vs_loro.png, and fig3_per_region_diagnostics.png in figures/")