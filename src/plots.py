from __future__ import annotations

from typing import Dict, Optional

import plotly.graph_objects as go
from plotly.colors import qualitative


def plot_radar(model_to_headline: Dict[str, Dict[str, Optional[float]]], title: str) -> go.Figure:
    metrics = ["roc_auc", "pr_auc", "f1", "precision", "recall"]
    labels = ["ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"]

    fig = go.Figure()
    colors = qualitative.Plotly
    for i, (model_name, h) in enumerate(model_to_headline.items()):
        vals = []
        for m in metrics:
            v = h.get(m)
            vals.append(0.0 if v is None else float(v))

        c = colors[i % len(colors)]
        # Add a transparent fill so overlapping models remain distinguishable
        fig.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=labels + [labels[0]],
                fill="toself",
                name=model_name,
                line=dict(color=c, width=2),
                opacity=0.35,
            )
        )

    fig.update_layout(
        title=title,
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=70, b=90),
        height=760,
    )
    return fig



def plot_metric_bars(model_to_headline: Dict[str, Dict[str, Optional[float]]], metric: str, title: str) -> go.Figure:
    x = list(model_to_headline.keys())
    y = [model_to_headline[m].get(metric) for m in x]
    y = [0.0 if v is None else float(v) for v in y]
    fig = go.Figure(go.Bar(x=x, y=y))
    fig.update_layout(title=title, yaxis_title=metric, xaxis_title="Model", height=420, margin=dict(l=30, r=30, t=60, b=60))
    return fig
