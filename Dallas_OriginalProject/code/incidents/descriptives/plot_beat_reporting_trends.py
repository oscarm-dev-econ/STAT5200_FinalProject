# This script makes paper-ready descriptive figures from the beat-quarter panel.
# It uses unique incidentnum counts from the final panel, not raw rows.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mtick
import os

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
figures_folder = os.path.join(spt_root, "figures", "panel_descriptives")

panel_file = os.path.join(data_folder, "dallas_police_incidents_beat_quarter_panel.csv")

os.makedirs(figures_folder, exist_ok=True)

pep_start = pd.to_datetime("2015-07-01")
trump_start = pd.to_datetime("2017-01-01")

panel = pd.read_csv(panel_file, low_memory=False)
panel["quarter_date"] = pd.to_datetime(panel["quarter_date"], errors="coerce")

single_outcomes = ["All", "Serious", "Violent", "Property", "Low-level", "Non-criminal"]
main_outcomes = ["Serious", "Violent", "Property", "Low-level"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10.5,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.titlesize": 14,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "0.15",
    "xtick.color": "0.15",
    "ytick.color": "0.15",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

line_colors = {"Hispanic": "#2F5D7C", "Non-Hispanic": "#9B3A42"}
line_markers = {"Hispanic": "o", "Non-Hispanic": "^"}
line_styles = {"Hispanic": "-", "Non-Hispanic": "-"}

def clean_file_name(x):
    return x.lower().replace(" ", "_").replace("-", "_")

def save_figure(fig, name):
    png_file = os.path.join(figures_folder, name + ".png")
    pdf_file = os.path.join(figures_folder, name + ".pdf")
    fig.savefig(png_file, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_file, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", png_file)
    print("Saved:", pdf_file)

def quarter_label_from_date(x):
    p = pd.Period(x, freq="Q")
    return str(p).lower()

def clean_axis(ax, boxed=True):
    ax.grid(axis="y", color="0.88", linewidth=0.7)
    ax.grid(axis="x", visible=False)

    if boxed:
        for spine in ["top", "right", "left", "bottom"]:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color("0.25")
            ax.spines[spine].set_linewidth(0.85)
    else:
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

        ax.spines["left"].set_color("0.25")
        ax.spines["bottom"].set_color("0.25")

    ax.tick_params(axis="both", length=3.5, width=0.8, color="0.15")

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

def add_policy_lines(ax):
    ax.axvline(pep_start, color="0.35", linestyle=(0, (5, 3)), linewidth=1.0, zorder=1)
    ax.axvline(trump_start, color="0.35", linestyle=(0, (2, 2)), linewidth=1.0, zorder=1)

def add_policy_labels(ax):
    y_top = ax.get_ylim()[1]
    y_bottom = ax.get_ylim()[0]
    y_pos = y_top - 0.035 * (y_top - y_bottom)

    ax.text(pep_start, y_pos, "PEP\n2015q3", ha="right", va="top", fontsize=9, color="0.25")
    ax.text(trump_start, y_pos, "Trump / SC\n2017q1", ha="left", va="top", fontsize=9, color="0.25")

def set_y_padding(ax, values, start_at_zero=True):
    values = pd.Series(values).dropna()

    if len(values) == 0:
        return

    y_min = values.min()
    y_max = values.max()

    if y_min == y_max:
        pad = 1 if y_max == 0 else abs(y_max) * 0.10
    else:
        pad = (y_max - y_min) * 0.12

    if start_at_zero:
        ax.set_ylim(bottom=0, top=y_max + pad)
    else:
        ax.set_ylim(bottom=y_min - pad, top=y_max + pad)

def get_total_counts(outcome):
    temp = panel[panel["outcome_group"] == outcome].copy()
    temp = temp.groupby(["quarter_date", "eth_group"], as_index=False).agg(value=("incident_count", "sum"))
    temp = temp.sort_values(["eth_group", "quarter_date"])
    return temp

def get_mean_log_counts(outcome):
    temp = panel[panel["outcome_group"] == outcome].copy()
    temp = temp.groupby(["quarter_date", "eth_group"], as_index=False).agg(value=("log_incident_count", "mean"))
    temp = temp.sort_values(["eth_group", "quarter_date"])
    return temp

def format_legend_below(ax):
    legend = ax.legend(
        frameon=True,
        fancybox=False,
        edgecolor="0.25",
        facecolor="white",
        framealpha=1,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        handlelength=2.8,
        columnspacing=2.0,
        borderpad=0.55
    )

    legend.get_frame().set_linewidth(0.8)

def plot_two_group_line(ax, temp, ylabel, title, y_format="comma", start_at_zero=True, show_event_labels=True, show_legend=True, boxed=True):
    all_values = []

    for eth in ["Hispanic", "Non-Hispanic"]:
        eth_temp = temp[temp["eth_group"] == eth].copy()
        eth_temp = eth_temp.sort_values("quarter_date")

        if len(eth_temp) == 0:
            continue

        all_values.extend(eth_temp["value"].tolist())

        ax.plot(
            eth_temp["quarter_date"],
            eth_temp["value"],
            color=line_colors[eth],
            linestyle=line_styles[eth],
            marker=line_markers[eth],
            markersize=4.4,
            linewidth=1.45,
            markerfacecolor=line_colors[eth],
            markeredgecolor=line_colors[eth],
            markeredgewidth=0.75,
            label=eth,
            zorder=3
        )

    clean_axis(ax, boxed=boxed)
    set_y_padding(ax, all_values, start_at_zero=start_at_zero)
    add_policy_lines(ax)

    if show_event_labels:
        add_policy_labels(ax)

    if y_format == "comma":
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, pos: f"{x:,.0f}"))

    if y_format == "decimal":
        ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))

    ax.set_title(title, pad=10)
    ax.set_xlabel("Quarter")
    ax.set_ylabel(ylabel)

    if show_legend:
        format_legend_below(ax)

def save_total_count_figure(outcome):
    temp = get_total_counts(outcome)

    fig, ax = plt.subplots(figsize=(6.6, 4.9))

    plot_two_group_line(
        ax,
        temp,
        ylabel="Number of incident reports",
        title=outcome + " Incident Reports, by Ethnicity",
        y_format="comma",
        start_at_zero=True,
        show_event_labels=True,
        show_legend=True,
        boxed=True
    )

    fig.subplots_adjust(top=0.88, bottom=0.27, left=0.13, right=0.97)
    save_figure(fig, "total_counts_" + clean_file_name(outcome) + "_by_ethnicity")

def save_mean_log_figure(outcome):
    temp = get_mean_log_counts(outcome)

    fig, ax = plt.subplots(figsize=(6.6, 4.9))

    plot_two_group_line(
        ax,
        temp,
        ylabel="Mean log(1 + reports)",
        title="Mean Beat-Level Log " + outcome + " Reports, by Ethnicity",
        y_format="decimal",
        start_at_zero=False,
        show_event_labels=True,
        show_legend=True,
        boxed=True
    )

    fig.subplots_adjust(top=0.88, bottom=0.27, left=0.13, right=0.97)
    save_figure(fig, "mean_log_" + clean_file_name(outcome) + "_by_ethnicity")

def save_share_hispanic_figure(outcome):
    temp = panel[panel["outcome_group"] == outcome].copy()
    temp = temp.groupby(["quarter_date", "eth_group"], as_index=False).agg(incident_count=("incident_count", "sum"))

    wide = temp.pivot_table(index="quarter_date", columns="eth_group", values="incident_count", aggfunc="sum", fill_value=0).reset_index()

    if "Hispanic" not in wide.columns:
        wide["Hispanic"] = 0

    if "Non-Hispanic" not in wide.columns:
        wide["Non-Hispanic"] = 0

    wide["total"] = wide["Hispanic"] + wide["Non-Hispanic"]
    wide["share_hispanic"] = np.where(wide["total"] > 0, wide["Hispanic"] / wide["total"], np.nan)
    wide = wide.sort_values("quarter_date")

    fig, ax = plt.subplots(figsize=(6.6, 4.6))

    ax.plot(
        wide["quarter_date"],
        wide["share_hispanic"],
        color=line_colors["Hispanic"],
        linestyle="-",
        marker="o",
        markersize=4.5,
        linewidth=1.45,
        markerfacecolor=line_colors["Hispanic"],
        markeredgecolor=line_colors["Hispanic"],
        zorder=3
    )

    clean_axis(ax, boxed=True)

    share_values = wide["share_hispanic"].dropna()

    if len(share_values) > 0:
        y_min = max(0, share_values.min() - 0.025)
        y_max = min(1, share_values.max() + 0.025)
        ax.set_ylim(y_min, y_max)

    add_policy_lines(ax)
    add_policy_labels(ax)

    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_title("Hispanic Share of " + outcome + " Incident Reports", pad=10)
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Hispanic share")

    fig.subplots_adjust(top=0.88, bottom=0.16, left=0.13, right=0.97)
    save_figure(fig, "share_hispanic_" + clean_file_name(outcome))

def save_indexed_serious_figure():
    serious = get_total_counts("Serious")
    indexed_rows = []

    for eth in ["Hispanic", "Non-Hispanic"]:
        temp = serious[serious["eth_group"] == eth].copy()
        temp = temp.sort_values("quarter_date")

        if len(temp) == 0:
            continue

        base = temp["value"].iloc[0]
        temp["value"] = np.where(base > 0, 100 * temp["value"] / base, np.nan)
        indexed_rows.append(temp)

    indexed = pd.concat(indexed_rows, ignore_index=True)

    fig, ax = plt.subplots(figsize=(6.6, 4.9))

    plot_two_group_line(
        ax,
        indexed,
        ylabel="Index, 2014q3 = 100",
        title="Indexed Serious Incident Reports, by Ethnicity",
        y_format="comma",
        start_at_zero=False,
        show_event_labels=True,
        show_legend=True,
        boxed=True
    )

    fig.subplots_adjust(top=0.88, bottom=0.27, left=0.13, right=0.97)
    save_figure(fig, "indexed_serious_reports_by_ethnicity")

def save_four_panel_counts():
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0), sharex=True)
    axes = axes.flatten()

    handles = None
    labels = None

    for i, outcome in enumerate(main_outcomes):
        ax = axes[i]
        temp = get_total_counts(outcome)

        plot_two_group_line(
            ax,
            temp,
            ylabel="Reports",
            title=outcome,
            y_format="comma",
            start_at_zero=True,
            show_event_labels=False,
            show_legend=False,
            boxed=True
        )

        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    fig.suptitle("Quarterly Incident Reports, by Ethnicity and Offense Type", y=0.985, fontsize=14)

    if handles is not None:
        legend = fig.legend(
            handles,
            labels,
            frameon=True,
            fancybox=False,
            edgecolor="0.25",
            facecolor="white",
            framealpha=1,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=2,
            handlelength=2.8,
            columnspacing=2.0,
            borderpad=0.55
        )
        legend.get_frame().set_linewidth(0.8)

    fig.text(
        0.5,
        0.035,
        "Dashed vertical line: PEP begins in 2015q3. Dotted vertical line: Trump/Secure Communities reinstatement begins in 2017q1.",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="0.25"
    )

    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.08, right=0.98, hspace=0.42, wspace=0.25)
    save_figure(fig, "main_four_panel_total_counts")

def save_four_panel_mean_logs():
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0), sharex=True)
    axes = axes.flatten()

    handles = None
    labels = None

    for i, outcome in enumerate(main_outcomes):
        ax = axes[i]
        temp = get_mean_log_counts(outcome)

        plot_two_group_line(
            ax,
            temp,
            ylabel="Mean log(1 + reports)",
            title=outcome,
            y_format="decimal",
            start_at_zero=False,
            show_event_labels=False,
            show_legend=False,
            boxed=True
        )

        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    fig.suptitle("Mean Beat-Level Log Incident Reports, by Ethnicity and Offense Type", y=0.985, fontsize=14)

    if handles is not None:
        legend = fig.legend(
            handles,
            labels,
            frameon=True,
            fancybox=False,
            edgecolor="0.25",
            facecolor="white",
            framealpha=1,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=2,
            handlelength=2.8,
            columnspacing=2.0,
            borderpad=0.55
        )
        legend.get_frame().set_linewidth(0.8)

    fig.text(
        0.5,
        0.035,
        "Dashed vertical line: PEP begins in 2015q3. Dotted vertical line: Trump/Secure Communities reinstatement begins in 2017q1.",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="0.25"
    )

    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.08, right=0.98, hspace=0.42, wspace=0.25)
    save_figure(fig, "main_four_panel_mean_log_counts")

def print_sparse_outcomes():
    totals = panel.groupby("outcome_group", as_index=False).agg(total_count=("incident_count", "sum"))
    totals = totals.sort_values("total_count")

    print()
    print("Outcome totals in panel:")
    print(totals)
    print()
    print("Note: All other and Unclassified are omitted from the main paper figures because they are sparse or uninformative.")

for outcome in single_outcomes:
    save_total_count_figure(outcome)
    save_mean_log_figure(outcome)
    save_share_hispanic_figure(outcome)

save_indexed_serious_figure()
save_four_panel_counts()
save_four_panel_mean_logs()
print_sparse_outcomes()

print()
print("Done.")
print("figures saved in:")
print(figures_folder)