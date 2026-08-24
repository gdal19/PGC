from __future__ import annotations

import os
import matplotlib.pyplot as plt
import pandas as pd


def generate_plots() -> None:
    """Loads results/results.csv and creates comparison bar charts for all metrics.

    Generates two plots per metric:
      1. Aggregated (mean score across all datasets per technique)
      2. Dataset breakdown (side-by-side comparison for each dataset)
    """
    # 1. Locate and load results.csv
    base_dir = "/content/drive/MyDrive/PGC II"
    csv_path = os.path.join(base_dir, "results", "results.csv")

    if not os.path.exists(csv_path):
        print(f"Error: Results file not found at '{csv_path}'.")
        print("Please run 'python3 evaluation/run_evaluation.py' first to generate results.")
        return

    # Load dataframe
    df = pd.read_csv(csv_path)

    # 2. Set up plots output directory
    plots_dir = os.path.join(base_dir, "results", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Defined metrics to plot and their display titles
    metrics = {
        "rouge1": "ROUGE-1 F1-Score",
        "rouge2": "ROUGE-2 F1-Score",
        "rougeL": "ROUGE-L F1-Score",
        "bertscore_f1": "BERTScore F1-Score",
        "bleu": "BLEU Score",
    }

    # Consistent premium color palette for each technique
    tech_colors = {
        "BART": "#4A90E2",      # Vibrant Blue
        "Pegasus": "#50E3C2",   # Teal
        "T5": "#F5A623",        # Warm Amber
        "LexRank": "#E2849C",   # Muted Rose
        "TextRank": "#9B59B6",  # Amethyst Purple
    }

    # Extract available techniques
    techniques = df["technique"].unique()
    # Fallback colors if we encounter an unexpected technique
    default_colors = ["#7f7f7f", "#bcbd22", "#17becf", "#1f77b4", "#ff7f0e"]
    colors_list = [tech_colors.get(t, default_colors[i % len(default_colors)]) for i, t in enumerate(techniques)]

    # 3. Generate graphs for each metric
    for metric_col, metric_label in metrics.items():
        if metric_col not in df.columns:
            print(f"Warning: Metric '{metric_col}' not found in the results. Skipping.")
            continue

        # --- Graph 1: Aggregated Performance (Mean score across datasets) ---
        plt.figure(figsize=(9, 6))
        
        # Calculate mean scores grouped by technique
        agg_df = df.groupby("technique")[metric_col].mean().reset_index()
        # Sort techniques for consistent presentation or best performance ordering
        agg_df = agg_df.sort_values(by=metric_col, ascending=False)

        bars = plt.bar(
            agg_df["technique"],
            agg_df[metric_col],
            color=[tech_colors.get(t, "#7f7f7f") for t in agg_df["technique"]],
            edgecolor="none",
            width=0.6,
        )

        # Style the plot
        plt.title(f"Aggregated {metric_label}\n(Mean Performance Across All Datasets)", fontsize=14, pad=15, fontweight="bold")
        plt.xlabel("Summarization Technique", fontsize=11, labelpad=10)
        plt.ylabel(metric_label, fontsize=11, labelpad=10)
        plt.grid(axis="y", linestyle="--", alpha=0.3)
        plt.gca().set_axisbelow(True)  # Draw gridlines behind bars

        # Add values on top of bars
        for bar in bars:
            height = bar.get_height()
            plt.annotate(
                f"{height:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="semibold",
            )

        # Remove top and right spines for a modern, clean look
        for spine in ["top", "right"]:
            plt.gca().spines[spine].set_visible(False)

        plt.tight_layout()
        agg_plot_path = os.path.join(plots_dir, f"aggregated_{metric_col}.png")
        plt.savefig(agg_plot_path, dpi=300)
        plt.close()

        # --- Graph 2: Dataset Breakdown (Side-by-side grouped bar chart) ---
        plt.figure(figsize=(10, 6))

        # Pivot data to have datasets as rows, techniques as columns
        pivot_df = df.pivot(index="dataset", columns="technique", values=metric_col)
        
        # Plot grouped bar chart
        ax = pivot_df.plot(
            kind="bar",
            figsize=(10, 6),
            color=[tech_colors.get(col, "#7f7f7f") for col in pivot_df.columns],
            width=0.75,
            edgecolor="none"
        )

        # Style the plot
        plt.title(f"{metric_label} Comparison by Dataset & Technique", fontsize=14, pad=15, fontweight="bold")
        plt.xlabel("Dataset", fontsize=11, labelpad=10)
        plt.ylabel(metric_label, fontsize=11, labelpad=10)
        plt.xticks(rotation=0)  # Keep dataset names horizontal
        plt.grid(axis="y", linestyle="--", alpha=0.3)
        plt.gca().set_axisbelow(True)

        # Add values on top of grouped bars
        for container in ax.containers:
            labels = [f"{v.get_height():.4f}" if v.get_height() > 0 else "" for v in container]
            ax.bar_label(container, labels=labels, padding=3, fontsize=8)

        # Place legend nicely outside or in an empty corner
        plt.legend(title="Techniques", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, facecolor="white", edgecolor="none")
        
        for spine in ["top", "right"]:
            plt.gca().spines[spine].set_visible(False)

        plt.tight_layout()
        breakdown_plot_path = os.path.join(plots_dir, f"dataset_breakdown_{metric_col}.png")
        plt.savefig(breakdown_plot_path, dpi=300)
        plt.close()

        print(f"Generated plots for {metric_label}:")
        print(f"  - Aggregated: {os.path.relpath(agg_plot_path, base_dir)}")
        print(f"  - Breakdown:  {os.path.relpath(breakdown_plot_path, base_dir)}")

    print(f"\nAll plots successfully saved to: {os.path.relpath(plots_dir, base_dir)}/")


if __name__ == "__main__":
    generate_plots()
