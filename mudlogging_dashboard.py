import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyarrow.parquet as pq
import streamlit as st

# Paths
DATA_DIR = Path(__file__).parent / "data"

# Max points per trace (performance guard)
MAX_POINTS = 20_000

# Chart definitions (WITSML mnemonics)
CHARTS = [
    {
        "params": ["TQA", "RPM"],
        "colors": ["#E74C3C", "#3498DB"],
        "title": "Torque & RPM",
    },
    {
        "params": ["ROP", "HKLD", "SWOB"],
        "colors": ["#2ECC71", "#E67E22", "#9B59B6"],
        "title": "ROP & Hook Load & WOB",
    },
    {
        "params": ["TFLO", "SPPA"],
        "colors": ["#1ABC9C", "#E91E63"],
        "title": "Mud Flow & Pressure",
    },
    {
        "params": ["GS_GASA", "GS_G_C1", "GS_G_C2", "GS_G_C3"],
        "colors": ["#F44336", "#FF9800", "#4CAF50", "#2196F3"],
        "title": "Gas Analysis",
    },
    {
        "params": ["GTEMP", "BDTI", "ECD_P"],
        "colors": ["#673AB7", "#00BCD4", "#795548"],
        "title": "Temp & Time & ECD",
    },
]

st.set_page_config(layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
        .block-container { padding-top: 4.5rem; padding-bottom: 0; }
        .well-header {
            text-align: center;
            color: #1E3A5F;
            font-size: 1.4rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .well-subheader {
            text-align: center;
            color: #555;
            font-size: 0.85rem;
            margin-bottom: 1.2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Column selection (only what charts need)
# Metadata columns for sections/filtering/tooltip
_META_COLS = ["TIME", "_section_in", "DEPT"]   # DEPT for hover depth

# Chart data columns from CHARTS
_CHART_COLS = list(dict.fromkeys(col for chart in CHARTS for col in chart["params"]))

# All needed columns, deduplicated
_NEEDED_COLS = list(dict.fromkeys(_META_COLS + _CHART_COLS))


def _parquet_columns(path: Path) -> set[str]:
    """Return the set of column names in a Parquet file without loading data."""
    return set(pq.read_schema(path).names)



# Cached data loading
@st.cache_data(show_spinner="Loading catalog …")
def load_catalog() -> dict:
    path = DATA_DIR / "catalog.json"
    if not path.exists():
        return {"sections": []}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner="Loading well data …")
def load_sections(well: str, sections: tuple) -> pd.DataFrame:
    """
    Load and merge Parquet for a well/sections, reading only needed columns.
    `sections` must be a tuple (for cache key).
    """
    frames = []
    for sec in sections:
        key = f"{well}_{str(sec).replace('.', '_')}in"
        path = DATA_DIR / f"{key}.parquet"
        if not path.exists():
            st.warning(f"Parquet not found: {path.name}")
            continue

        # Column pruning: only request columns that exist in this file
        available = _parquet_columns(path)
        cols = [c for c in _NEEDED_COLS if c in available]

        frames.append(pd.read_parquet(path, columns=cols))

    if not frames:
        return pd.DataFrame()

    merged = pd.concat(frames, ignore_index=True, sort=False)
    merged.replace(-999.25, np.nan, inplace=True)

    if "TIME" in merged.columns:
        merged.sort_values("TIME", inplace=True)
        merged.reset_index(drop=True, inplace=True)

    # Cast chart data to float32 (saves RAM vs float64)
    for col in _CHART_COLS:
        if col not in merged.columns:
            continue
        if merged[col].dtype == object:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").astype("float32")
        elif pd.api.types.is_float_dtype(merged[col]):
            merged[col] = merged[col].astype("float32")

    if "_section_in" in merged.columns:
        merged["_section_in"] = merged["_section_in"].astype("float32")

    return merged


def get_display_mode(zoom_percent: float) -> tuple:
    """
    Determine chart display mode based on zoom percentage.
    < 20 %   → lines only
    20–60 %  → lines + markers
    ≥ 60 %   → markers only
    """
    if zoom_percent < 20:
        return "lines", 0
    elif zoom_percent < 60:
        return "lines+markers", 3
    else:
        return "markers", 4


def _downsample(
    x_series: pd.Series, y_series: pd.Series, n_max: int = MAX_POINTS
) -> tuple[pd.Series, pd.Series]:
    """Uniform downsampling so Plotly stays responsive."""
    n = len(x_series)
    if n <= n_max:
        return x_series, y_series
    step = max(1, n // n_max)
    idx = x_series.index[::step]
    return x_series.loc[idx], y_series.loc[idx]


def _presample(df: pd.DataFrame, zoom_percent: float) -> pd.DataFrame:
    """
    Downsample once to a display-friendly size shared by all charts.
    Target rows:
      zoom = 0 %  (full view)  → ~35,000 rows
      zoom = 100% (max zoom)   → ~200,000 rows
    """
    n = len(df)
    if n == 0:
        return df
    target = int(35_000 + (zoom_percent / 100.0) * 165_000)
    if n <= target:
        return df
    step = max(1, n // target)
    return df.iloc[::step].reset_index(drop=True)


def _section_boundaries(
    fig: go.Figure,
    section_ranges: list[dict],
    t_min_view: pd.Timestamp,
    t_max_view: pd.Timestamp,
) -> None:
    total_ns = float((t_max_view - t_min_view).value)
    if total_ns <= 0:
        return

    def _to_paper(t: pd.Timestamp) -> float:
        frac = float((t - t_min_view).value) / total_ns
        return 1.0 - max(0.0, min(1.0, frac))

    for i, sr in enumerate(section_ranges):
        if i > 0:
            y_line = _to_paper(sr["t_min"])
            if 0.01 < y_line < 0.99:
                fig.add_shape(
                    type="line",
                    x0=0, x1=1, xref="paper",
                    y0=y_line, y1=y_line, yref="paper",
                    line=dict(dash="dash", color="rgba(70,70,70,0.4)", width=1.5),
                )

        t_lo = max(sr["t_min"], t_min_view)
        t_hi = min(sr["t_max"], t_max_view)
        if t_lo >= t_hi:
            continue
        mid = t_lo + (t_hi - t_lo) / 2
        y_mid = max(0.02, min(0.98, _to_paper(mid)))

        fig.add_annotation(
            xref="paper", x=0.02,
            yref="paper", y=y_mid,
            text=sr["label"],
            textangle=-90,
            showarrow=False,
            font=dict(size=9, color="#333", family="Arial Bold"),
            bgcolor="rgba(255,255,255,0.70)",
            borderpad=2,
            xanchor="center",
            yanchor="middle",
        )


def create_chart(
    df: pd.DataFrame,
    time_col: str,
    param_cols: list,
    colors: list,
    title: str,
    zoom_percent: float = 0,
    section_ranges: list | None = None,
    t_min_view: pd.Timestamp | None = None,
    t_max_view: pd.Timestamp | None = None,
) -> go.Figure:
    """Build a vertical time-series chart with shared time axis."""
    fig = go.Figure()
    mode, marker_size = get_display_mode(zoom_percent)

    has_depth = "DEPT" in df.columns

    for col, color in zip(param_cols, colors):
        if col not in df.columns:
            continue
        valid = df[col].notna()
        x_data = df.loc[valid, col]
        y_data = df.loc[valid, time_col]
        if x_data.empty:
            continue

        x_plot, y_plot = _downsample(x_data, y_data)

        if has_depth:
            depth_vals = df.loc[valid, "DEPT"].loc[x_plot.index]
            hover_tpl = (
                f"<b>{col.strip()}</b><br>"
                "%{x:.2f}<br>"
                "Depth: %{customdata:.1f} m<br>"
                "%{y|%Y-%m-%d %H:%M}<extra></extra>"
            )
        else:
            depth_vals = None
            hover_tpl = (
                f"<b>{col.strip()}</b><br>"
                "%{x:.2f}<br>"
                "%{y|%Y-%m-%d %H:%M}<extra></extra>"
            )

        trace_cfg: dict = dict(
            x=x_plot,
            y=y_plot,
            mode=mode,
            name=col.strip(),
            line=dict(color=color, width=1.5),
            hovertemplate=hover_tpl,
        )
        if depth_vals is not None:
            trace_cfg["customdata"] = depth_vals.values
        if marker_size > 0:
            trace_cfg["marker"] = dict(size=marker_size, color=color)

        fig.add_trace(go.Scatter(**trace_cfg))

    if t_min_view is None and not df.empty and time_col in df.columns:
        t_min_view = df[time_col].min()
    if t_max_view is None and not df.empty and time_col in df.columns:
        t_max_view = df[time_col].max()

    if section_ranges and t_min_view is not None and t_max_view is not None:
        _section_boundaries(fig, section_ranges, t_min_view, t_max_view)

    y_range = None
    if t_min_view is not None and t_max_view is not None:
        fmt = "%Y-%m-%d %H:%M:%S"
        y_range = [t_max_view.strftime(fmt), t_min_view.strftime(fmt)]

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=13, color="#1E3A5F", family="Arial"),
            x=0.5, xanchor="center",
            y=0.98, yanchor="top",
            automargin=True,
        ),
        xaxis=dict(
            side="top",
            showgrid=True,
            gridcolor="rgba(128,128,128,0.2)",
        ),
        yaxis=dict(
            title=dict(text="Time", font=dict(size=10)),
            range=y_range,
            autorange=False if y_range else "reversed",
            showgrid=True,
            gridcolor="rgba(128,128,128,0.2)",
        ),
        legend=dict(
            orientation="h",
            yanchor="top", y=-0.04,
            xanchor="center", x=0.5,
            font=dict(size=8),
        ),
        height=750,
        margin=dict(l=50, r=10, t=65, b=55),
        hovermode="closest",
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    return fig


# ---------------------------------------------------------------------------
# Section range computation
# ---------------------------------------------------------------------------


def compute_section_ranges(df: pd.DataFrame, selected_sections: list) -> list[dict]:
    """
    Compute actual TIME min/max per section from the loaded DataFrame.
    Returns list sorted by drilling order (17.5 → 12.25 → 8.5).
    """
    if "_section_in" not in df.columns or "TIME" not in df.columns:
        return []

    ranges = []
    for sec in sorted(selected_sections, key=float):  # ascending size = drilling order reversed
        mask = df["_section_in"] == float(sec)
        grp = df.loc[mask, "TIME"].dropna()
        if grp.empty:
            continue
        ranges.append(
            {
                "label": f'{sec}"',
                "t_min": grp.min(),
                "t_max": grp.max(),
            }
        )

    # Sort by actual time (earlier section = larger hole = drilled first)
    ranges.sort(key=lambda r: r["t_min"])
    return ranges


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------


def main():
    # ── Load catalog ────────────────────────────────────────────────────────
    catalog = load_catalog()
    if not catalog["sections"]:
        st.error(
            f"`data/catalog.json` not found or empty.  "
            f"Run **witsml_to_parquet.py** first to generate the Parquet files."
        )
        st.stop()

    # Build well → sections mapping from catalog
    sections_by_well: dict[str, list[str]] = {}
    for entry in catalog["sections"]:
        w = entry["well"]
        s = str(entry["section_in"])
        sections_by_well.setdefault(w, []).append(s)

    available_wells = sorted(sections_by_well.keys())

    # ── Sidebar ─────────────────────────────────────────────────────────────
    with st.sidebar:
        st.subheader("Well")
        selected_well = st.selectbox(
            "Select Well",
            options=available_wells,
            index=0,
        )

        available_sections = sorted(
            sections_by_well.get(selected_well, []), key=float
        )

        st.subheader("Section")
        selected_sections = st.multiselect(
            "Select Section(s)",
            options=available_sections,
            default=available_sections,
            format_func=lambda s: f'{s}"',
        )

    if not selected_sections:
        st.warning("Please select at least one section from the sidebar.")
        st.stop()

    # ── Load data ────────────────────────────────────────────────────────────
    df = load_sections(selected_well, tuple(sorted(selected_sections, key=float)))

    if df.empty:
        st.error("No data loaded. Check that Parquet files exist in `data/`.")
        st.stop()

    # ── Time filter (sidebar, after data loaded) ─────────────────────────────
    zoom_percent = 0.0
    with st.sidebar:
        st.subheader("Time Filter")
        t_min_all = df["TIME"].min().to_pydatetime()
        t_max_all = df["TIME"].max().to_pydatetime()

        time_range = st.slider(
            "Select Time Range",
            min_value=t_min_all,
            max_value=t_max_all,
            value=(t_min_all, t_max_all),
            format="YYYY-MM-DD",
        )

        total_sec = (t_max_all - t_min_all).total_seconds()
        sel_sec = (time_range[1] - time_range[0]).total_seconds()
        if total_sec > 0:
            zoom_percent = 100.0 - (sel_sec / total_sec * 100.0)

        st.metric("Records", f"{len(df):,}")
        st.metric("Zoom", f"{zoom_percent:.0f}%")

    # Apply time filter
    df = df[
        (df["TIME"] >= pd.Timestamp(time_range[0]))
        & (df["TIME"] <= pd.Timestamp(time_range[1]))
    ]

    # ── Section boundaries (computed on full filtered data for accuracy) ────
    section_ranges = compute_section_ranges(df, selected_sections)

    # Full visible time range shared across all charts
    t_min_view = df["TIME"].min() if not df.empty else None
    t_max_view = df["TIME"].max() if not df.empty else None

    # ── Pre-sample for display (one pass, shared by all 5 charts) ───────────
    # This is the biggest performance win: charts receive a small, aligned
    # DataFrame instead of millions of rows.
    df_display = _presample(df, zoom_percent)

    # ── Page header ──────────────────────────────────────────────────────────
    sections_label = "  ·  ".join(
        f'{s}"' for s in sorted(selected_sections, key=float)
    )
    st.markdown(
        f'<div class="well-header">Well {selected_well}</div>'
        f'<div class="well-subheader">Mud Logging Dashboard &nbsp;|&nbsp; '
        f'Sections: {sections_label}</div>',
        unsafe_allow_html=True,
    )

    # ── Charts ───────────────────────────────────────────────────────────────
    cols = st.columns(len(CHARTS))
    for col_ui, chart in zip(cols, CHARTS):
        with col_ui:
            fig = create_chart(
                df_display,
                time_col="TIME",
                param_cols=chart["params"],
                colors=chart["colors"],
                title=chart["title"],
                zoom_percent=zoom_percent,
                section_ranges=section_ranges,
                t_min_view=t_min_view,
                t_max_view=t_max_view,
            )
            st.plotly_chart(fig, use_container_width=True, key=f"chart_{chart['title']}")


if __name__ == "__main__":
    main()


"""
This file has 5 columns!
"""