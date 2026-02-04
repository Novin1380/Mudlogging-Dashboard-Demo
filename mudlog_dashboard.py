import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np

st.set_page_config(
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 0rem;
    }
    h3 {
        text-align: center;
        color: #1E3A5F;
        margin-top: 5rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


def load_data() -> pd.DataFrame:
    """Load mud logging data from Excel file."""
    try:
        df = pd.read_excel("out/MUD_LOG_1_MAIN.xlsx", engine='openpyxl')
    except FileNotFoundError:
        df = pd.read_excel("MUD_LOG_1_MAIN.xlsx", engine='openpyxl')
    
    # Replace -999.25 (null) with NaN
    df = df.replace(-999.25, np.nan)
    return df


def get_display_mode(zoom_percent: float) -> tuple:
    """
    Determine chart display mode based on zoom percentage.
    
    Args:
        zoom_percent: 0-100, where 0 = no zoom (full range), 100 = max zoom
    
    Returns:
        tuple: (mode, marker_size) for plotly scatter
        - zoom < 20%: lines only
        - 20% <= zoom < 60%: lines + markers
        - zoom >= 60%: markers only
    """
    if zoom_percent < 20:
        return 'lines', 0
    elif zoom_percent < 60:
        return 'lines+markers', 3
    else:
        return 'markers', 4


def create_chart(
    df: pd.DataFrame,
    depth_col: str,
    param_cols: list,
    colors: list,
    title: str,
    zoom_percent: float = 0
) -> go.Figure:
    """
    Create a vertical line chart with depth on Y-axis (inverted).
    Display mode changes based on zoom level.
    """
    fig = go.Figure()
    
    # Get display mode based on zoom
    mode, marker_size = get_display_mode(zoom_percent)
    
    for col, color in zip(param_cols, colors):
        if col in df.columns:
            valid_mask = df[col].notna()
            x_data = df.loc[valid_mask, col]
            y_data = df.loc[valid_mask, depth_col]
            
            # Configure trace based on mode
            trace_config = dict(
                x=x_data,
                y=y_data,
                mode=mode,
                name=col.strip(),
                line=dict(color=color, width=1.5),
                hovertemplate=f'<b>{col.strip()}</b><br>' +
                              'Value: %{x:.2f}<br>' +
                              'Depth: %{y:.1f} m<extra></extra>'
            )
            
            # Add marker config if needed
            if marker_size > 0:
                trace_config['marker'] = dict(size=marker_size, color=color)
            
            fig.add_trace(go.Scatter(**trace_config))
    
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=13, color='#1E3A5F', family='Arial'),
            x=0.5,
            xanchor='center',
            y=0.98,
            yanchor='top',
            automargin = True,
        ),
        xaxis=dict(
            # title=dict(text='Value', font=dict(size=10)),
            side='top',
            showgrid=True,
            gridcolor='rgba(128, 128, 128, 0.2)'
        ),
        yaxis=dict(
            title=dict(text='Depth (m)', font=dict(size=10)),
            autorange='reversed',
            showgrid=True,
            gridcolor='rgba(128, 128, 128, 0.2)'
        ),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.05,
            xanchor='center',
            x=0.5,
            font=dict(size=8), 
        ),
        height=750,
        margin=dict(l=50, r=10, t=100, b=20),
        hovermode='closest',
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    
    return fig


def main():
    """Main function - dashboard with depth filter only."""
    
    st.markdown("### Mud Logging Dashboard")
    
    ## Load data from excel file (MUD_LOG_1_MAIN.xlsx)
    try:
        df = load_data()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()
    
    ## Sidebar Section Definition
    zoom_percent = 0  # Default: no zoom
    
    with st.sidebar:
        st.subheader("Depth Filter")
        
        if 'DEPT' in df.columns:
            min_depth = float(df['DEPT'].min())
            max_depth = float(df['DEPT'].max())
            total_range = max_depth - min_depth
            
            depth_range = st.slider(
                "Select Depth Range (m)",
                min_value=min_depth,
                max_value=max_depth,
                value=(min_depth, max_depth),
                step=1.0
            )
            
            # Calculate zoom percentage
            selected_range = depth_range[1] - depth_range[0]
            if total_range > 0:
                zoom_percent = 100 - (selected_range / total_range * 100)
            
            df = df[(df['DEPT'] >= depth_range[0]) & (df['DEPT'] <= depth_range[1])]
            
            st.metric("Records", f"{len(df):,}")
            st.metric("Zoom", f"{zoom_percent:.0f}%")
    
    ## Chart configurations & parameters
    charts = [
        {
            'params': ['TQA ', 'RPMB'],
            'colors': ['#E74C3C', '#3498DB'],
            'title': 'Torque & RPM'
        },
        {
            'params': ['ROPA', 'HKLA', 'WOBA'],
            'colors': ['#2ECC71', '#E67E22', '#9B59B6'],
            'title': 'ROP & Hook Load & WOB'
        },
        {
            'params': ['MFIA', 'MFOA'],
            'colors': ['#1ABC9C', '#E91E63'],
            'title': 'Mud Flow In/Out'
        },
        {
            'params': ['GASX', 'MTHA', 'ETHA', 'PRPA'],
            'colors': ['#F44336', '#FF9800', '#4CAF50', '#2196F3'],
            'title': 'Gas Analysis'
        },
        {
            'params': ['SPPA', 'MTIA', 'BDTI'],
            'colors': ['#673AB7', '#00BCD4', '#795548'],
            'title': 'Pressure & Temp & Time'
        }
    ]
    
    # Create 5 columns in the page (Due to we have only 5 main charts in the image that Ms. Nipour sent)
    cols = st.columns(5)
    
    for i, (col, chart) in enumerate(zip(cols, charts)):
        with col:
            fig = create_chart(
                df, 'DEPT',
                chart['params'],
                chart['colors'],
                chart['title'],
                zoom_percent
            )
            st.plotly_chart(fig, use_container_width=True, key=f'chart{i}')


if __name__ == "__main__":
    main()


# First of all install the required libraries
# pip install -r requirements.txt 
# Then run the project "streamlit run mudlog_dashboard.py"