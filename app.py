import streamlit as st
import numpy as np
import time
import pandas as pd
import plotly.graph_objects as go
import os
import joblib

# Must be the very first Streamlit command
st.set_page_config(page_title="BCI Neural Telemetry", layout="wide")

# Custom CSS for Light Theme & Sleek UI
st.markdown("""
<style>
    /* Force Light Theme Backgrounds */
    .stApp {
        background-color: #F8F9FA !important;
        color: #1E293B !important;
    }
    
    /* Clean up headers */
    h1, h2, h3 {
        color: #0F172A !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sleek Control Status Panels */
    .status-panel {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        text-align: center;
        margin-top: 15px;
    }
    
    .status-left { color: #E11D48; font-size:32px; font-weight: 800; letter-spacing: 2px;}
    .status-right { color: #059669; font-size:32px; font-weight: 800; letter-spacing: 2px;}
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)

st.title("Brain-Computer Interface: Neural Telemetry")
st.subheader("High-Precision Motor Imagery Navigation System")

st.sidebar.header("SYSTEM CONTROLS")
st.sidebar.markdown("---")
run_sim = st.sidebar.checkbox("ENGAGE NEURAL ENGINE", value=False)
speed = st.sidebar.slider("Playback Rate (Hz)", 5, 100, 20)
if os.path.exists("confusion_matrix.png"):
    st.sidebar.image("confusion_matrix.png", use_container_width=True)

@st.cache_resource
def load_system():
    try:
        model = joblib.load("wheelchair_model.pkl")
        data = np.load("test_data.npz")
        return model, data["signals"], data["labels"]
    except Exception as e:
        return None, None, None

model, X_test, y_test = load_system()

if model is None:
    st.error("System Offline. Model parameters not found.")
    st.stop()

col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown("### NEURAL STREAM: SENSOR C3")
    st.caption("Left Hemisphere - Monitored for Right Body Intentions")
    eeg_chart_left = st.empty()
    
    st.markdown("### NEURAL STREAM: SENSOR C4")
    st.caption("Right Hemisphere - Monitored for Left Body Intentions")
    eeg_chart_right = st.empty()

with col2:
    st.markdown("### NAVIGATION TELEMETRY")
    st.caption("Real-Time Spatial Vector Tracking")
    wheelchair_hud_placeholder = st.empty()
    
    st.markdown("### DECODED INTENTION DISPLAY")
    prediction_dir = st.empty()
    confidence_bar = st.empty()

st.markdown("---")

if run_sim:
    current_trial = 0
    time_step = 0
    chunk_size = 25
    x_pos = 0 # Starting X position
    y_pos = 0 # Starting Y position (Forward tracking)
    x_trail = [] # Track entire journey history
    y_trail = []
    global_iter = 0

    # Custom Plotly Light Theme Layout
    layout_config = lambda title, color: go.Layout(
        template="plotly_white", plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        margin=dict(l=10, r=10, t=10, b=10), height=180, title=title,
        font=dict(color="#1E293B"),
        xaxis=dict(range=[0, min(500, X_test.shape[2]) if len(X_test.shape) == 3 else X_test.shape[1]], showgrid=False, visible=False),
        yaxis=dict(showgrid=True, zeroline=True, gridcolor='#E2E8F0', zerolinecolor='#94A3B8'),
    )

    while current_trial < len(X_test):
        full_sample = X_test[current_trial]
        end_step = min(time_step + chunk_size, full_sample.shape[0])
        simulated_input = full_sample.copy()
        simulated_input[end_step:] = 0 
        
        simulated_input_batch = np.expand_dims(simulated_input, axis=0)
        prediction_prob = model.predict_proba(simulated_input_batch)[0][1] # Probability of "Right" (1)
        
        # Threshold at 0.5
        is_left = prediction_prob < 0.5
        confidence = (1 - prediction_prob) * 100 if is_left else prediction_prob * 100
        
        # 1. Update Raw Brainwave Charts
        c3_signal = full_sample[:end_step, 7] # roughly C3
        c4_signal = full_sample[:end_step, 11] # roughly C4
        
        # Calculate features (Energy/Variance) the AI actually uses to decide
        c3_energy = np.var(c3_signal) if len(c3_signal) > 0 else 0
        c4_energy = np.var(c4_signal) if len(c4_signal) > 0 else 0
        
        # Add live intention markers directly onto the EEG wave!
        marker_color = "#E11D48" if is_left else "#059669"
        marker_text = "[ INTENT: LEFT ]" if is_left else "[ INTENT: RIGHT ]"
        
        annotation = dict(
            x=end_step, y=0, xref="x", yref="y",
            text=marker_text, showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2,
            arrowcolor=marker_color, ax=0, ay=-40,
            font=dict(size=14, color="white", family="Inter"),
            bgcolor=marker_color, bordercolor=marker_color, borderwidth=1, borderpad=4
        )
        
        global_iter += 1

        fig_c3 = go.Figure(data=go.Scatter(y=c3_signal, mode='lines', line=dict(color='#0284C7', width=2.5)))
        fig_c3.update_layout(layout_config("", "#0284C7"))
        fig_c3.add_annotation(annotation)
        eeg_chart_left.plotly_chart(fig_c3, use_container_width=True, key=f"left_c3_{global_iter}")
        
        fig_c4 = go.Figure(data=go.Scatter(y=c4_signal, mode='lines', line=dict(color='#DB2777', width=2.5)))
        fig_c4.update_layout(layout_config("", "#DB2777"))
        fig_c4.add_annotation(annotation)
        eeg_chart_right.plotly_chart(fig_c4, use_container_width=True, key=f"right_c4_{global_iter}")
        
        # 2. Update Wheelchair Physics
        if is_left:
            x_pos -= 15  # MASSIVE vector shift left
            html_status = '<div class="status-panel"><div class="status-left">[ VECTOR: LEFT ]</div><p>Actuating Leftward Rotation</p></div>'
        else:
            x_pos += 15  # MASSIVE vector shift right
            html_status = '<div class="status-panel"><div class="status-right">[ VECTOR: RIGHT ]</div><p>Actuating Rightward Rotation</p></div>'
            
        y_pos += 5 # Wheelchair drives continuously forward
        
        # Trace continuous path for Movement History visualization
        x_trail.append(x_pos)
        y_trail.append(y_pos)
        
        # Clean, modern dot tracing the continuous wheelchair path
        fig_map = go.Figure()
        
        # The history trail line
        fig_map.add_trace(go.Scatter(x=x_trail, y=y_trail, mode='lines', line=dict(color='#94A3B8', width=3, dash='dot')))
        
        # The main entity (the spatial node)
        fig_map.add_trace(go.Scatter(x=[x_pos], y=[y_pos], mode='markers',
                                     marker=dict(size=40, color='#0F172A', symbol='circle',
                                                line=dict(color='#3B82F6', width=5))))
                                                
        fig_map.update_layout(
            template="plotly_white", height=300, margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", showlegend=False,
            xaxis=dict(range=[x_pos - 100, x_pos + 100], showgrid=True, zeroline=True, gridcolor='#F1F5F9', zerolinecolor='#94A3B8'),
            yaxis=dict(range=[max(-10, y_pos - 150), y_pos + 50], showgrid=True, gridcolor='#F1F5F9', visible=False)
        )
        wheelchair_hud_placeholder.plotly_chart(fig_map, use_container_width=True, key=f"hud_map_{global_iter}")
        
        # Draw the textual status panel and confidence bar
        prediction_dir.markdown(html_status, unsafe_allow_html=True)
        confidence_bar.progress(int(confidence), text=f"AI Confidence: {confidence:.1f}%")
        
        # Advance clock and seamlessly connect trials
        time_step += chunk_size
        if time_step >= full_sample.shape[0]:
            time_step = 0
            current_trial += 1
            
            # Form an Infinite Playback Loop so it never stops during your presentation!
            if current_trial >= len(X_test):
                current_trial = 0

            # We explicitly NEVER reset x_pos, y_pos, or the trails 
            # to maintain exactly 1 continuous journey line across all tests!
            time.sleep(0.5)
        else:
            time.sleep(1 / speed)
