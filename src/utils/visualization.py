"""
Shared plotting helpers for consistent dark-themed visuals across notebooks.
"""

from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PALETTE = {
    "primary": "#E50914",
    "secondary": "#B81D24",
    "accent": "#F5C518",
    "background": "#141414",
    "surface": "#1F1F1F",
    "text": "#FFFFFF",
    "muted": "#808080",
}

PLOT_STYLE = {
    "figure.facecolor": PALETTE["background"],
    "axes.facecolor": PALETTE["surface"],
    "axes.edgecolor": PALETTE["muted"],
    "axes.labelcolor": PALETTE["text"],
    "text.color": PALETTE["text"],
    "xtick.color": PALETTE["text"],
    "ytick.color": PALETTE["text"],
    "grid.color": "#333333",
    "grid.alpha": 0.3,
    "font.family": "sans-serif",
    "font.size": 11,
}


def apply_style() -> None:
    """Apply the project's dark theme to matplotlib."""
    plt.rcParams.update(PLOT_STYLE)
    sns.set_palette([PALETTE["primary"], PALETTE["accent"], "#4ECDC4", "#45B7D1", "#96CEB4"])


def plot_bar_chart(
    data: pd.Series,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    color: str = PALETTE["primary"],
    figsize: Tuple[int, int] = (12, 6),
    horizontal: bool = False,
) -> plt.Figure:
    """Create a styled bar chart from a pandas Series."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)

    if horizontal:
        ax.barh(data.index.astype(str), data.values, color=color)
        ax.set_xlabel(ylabel)
        ax.set_ylabel(xlabel)
        ax.invert_yaxis()
    else:
        ax.bar(data.index.astype(str), data.values, color=color)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        plt.xticks(rotation=45, ha="right")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    fig.tight_layout()
    return fig


def plot_distribution(
    data: pd.Series,
    title: str,
    xlabel: str = "",
    ylabel: str = "Frequency",
    bins: int = 20,
    color: str = PALETTE["primary"],
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """Create a histogram with KDE overlay."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.histplot(data, bins=bins, kde=True, ax=ax, color=color)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    return fig


def plot_time_series(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    color: str = PALETTE["primary"],
    figsize: Tuple[int, int] = (14, 5),
) -> plt.Figure:
    """Create a line chart for temporal data."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(data[x], data[y], color=color, linewidth=1.2, alpha=0.8)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    return fig


def plot_heatmap(
    data: pd.DataFrame,
    title: str,
    figsize: Tuple[int, int] = (12, 10),
    cmap: str = "YlOrRd",
    fmt: str = ".1f",
) -> plt.Figure:
    """Create an annotated heatmap."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(data, annot=True, fmt=fmt, cmap=cmap, ax=ax, linewidths=0.5)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    fig.tight_layout()
    return fig


def plot_wordcloud(
    text: str,
    title: str = "Word Cloud",
    figsize: Tuple[int, int] = (12, 6),
) -> plt.Figure:
    """Generate a word cloud from text."""
    from wordcloud import WordCloud

    apply_style()
    wc = WordCloud(
        width=1200,
        height=600,
        background_color=PALETTE["background"],
        colormap="Reds",
        max_words=150,
    ).generate(text)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15, color=PALETTE["text"])
    fig.tight_layout()
    return fig
