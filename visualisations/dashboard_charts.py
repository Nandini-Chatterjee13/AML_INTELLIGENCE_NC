"""Reusable Plotly chart helpers for AML dashboard reports."""

import pandas as pd
import plotly.express as px


def bar_chart(data, x, y, title, color=None):
    """Return a Plotly bar chart after checking required columns."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    missing = [column for column in (x, y) if column not in data.columns]
    if missing:
        raise ValueError(f"Missing chart columns: {missing}")
    figure = px.bar(data, x=x, y=y, color=color, title=title)
    figure.update_layout(template="plotly_white")
    return figure


def line_chart(data, x, y, title, color=None):
    """Return a Plotly line chart after checking required columns."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    missing = [column for column in (x, y) if column not in data.columns]
    if missing:
        raise ValueError(f"Missing chart columns: {missing}")
    figure = px.line(data, x=x, y=y, color=color, title=title, markers=True)
    figure.update_layout(template="plotly_white")
    return figure
