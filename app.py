import streamlit as st
import sys
import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
from datetime import datetime

# Load environment variables
load_dotenv()
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import re
import hashlib

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from agents import AGENT_ARCHETYPES, get_default_archetypes
from simulation import GroupDiscussionSimulation
from config import settings
from data.generate_tn_dataset import generate_tn_dataset
from utils.tts import generate_speech

# --- Page Configuration ---
st.set_page_config(
    page_title="Policy Impact Simulator",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Theme & Styling ---
def apply_custom_styles():
    st.markdown("""
        <style>
        /* Main background and font */
        .stApp {
            background: linear-gradient(135deg, #0a0a0f 0%, #1a1a24 100%);
            color: #f8fafc;
            font-family: 'Inter', sans-serif;
        }
        
        /* Glassmorphism containers */
        .glass-card {
            background: rgba(30, 30, 40, 0.4);
            backdrop-filter: blur(20px);
            border-radius: 20px;
            padding: 25px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            margin-bottom: 25px;
            box-shadow: 0 10px 40px 0 rgba(0, 0, 0, 0.4);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        .glass-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 15px 50px 0 rgba(139, 92, 246, 0.15);
        }
        
        /* Custom Stepper */
        .stepper-box {
            text-align: center;
            padding: 15px 10px;
            border-bottom: 3px solid rgba(255,255,255,0.05);
            transition: all 0.5s ease;
            font-size: 0.95em;
            color: #64748b;
        }
        .stepper-active {
            border-bottom: 3px solid #8b5cf6;
            color: #f8fafc;
            font-weight: 600;
            background: linear-gradient(90deg, transparent, rgba(139, 92, 246, 0.1), transparent);
        }

        /* Metric styling */
        [data-testid="stMetricValue"] {
            color: #ec4899 !important;
            font-family: 'Courier New', monospace;
            font-weight: bold;
        }
        
        /* Tabs Customization */
        .stTabs [data-baseweb="tab-list"] {
            gap: 15px;
            background-color: transparent;
            padding-bottom: 5px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 45px;
            background-color: rgba(255,255,255,0.03);
            border-radius: 25px;
            color: #94a3b8;
            padding: 0 25px;
            border: 1px solid transparent;
            transition: all 0.3s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            background-color: rgba(255,255,255,0.08);
            color: #f8fafc;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(139,92,246,0.15), rgba(236,72,153,0.15)) !important;
            color: #f8fafc !important;
            border: 1px solid rgba(139,92,246,0.5) !important;
            box-shadow: 0 0 20px rgba(139, 92, 246, 0.2);
        }
        </style>
    """, unsafe_allow_html=True)

# --- Core Logic Functions (Preserved) ---
def initialize_session_state():
    if "simulation_results" not in st.session_state:
        st.session_state.simulation_results = None
    if "simulation_run" not in st.session_state:
        st.session_state.simulation_run = False
    if "policy_text" not in st.session_state:
        st.session_state.policy_text = ""
    if "main_policy_input" not in st.session_state:
        st.session_state.main_policy_input = ""
    if "current_phase" not in st.session_state:
        st.session_state.current_phase = 1
    if "tn_dataset" not in st.session_state:
        st.session_state.tn_dataset = None
    if "thanjavur_sentiment" not in st.session_state:
        st.session_state.thanjavur_sentiment = None
    if "selected_agent_names" not in st.session_state:
        st.session_state.selected_agent_names = [AGENT_ARCHETYPES[i].name for i in range(5)]
    if "num_rounds" not in st.session_state:
        st.session_state.num_rounds = 2
    if "depth_slider" not in st.session_state:
        st.session_state.depth_slider = 2
    if "playing_audio_id" not in st.session_state:
        st.session_state.playing_audio_id = None
    if "playing_audio_agent" not in st.session_state:
        st.session_state.playing_audio_agent = None
    if "playing_audio_bytes" not in st.session_state:
        st.session_state.playing_audio_bytes = None

def escape_html(text):
    return (text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#x27;")
            .replace("\n", "<br>"))

# --- Data generation & map utilities ---

# `generate_tn_dataset` is imported from `data.generate_tn_dataset` module.

def get_thanjavur_farmer_from_dataset(df):
    if df is None or df.empty:
        return None
    # choose a sample for Farmer from Thanjavur
    subset = df[(df['District'] == 'Thanjavur') & (df['Occupation'] == 'Farmer')]
    if subset.empty:
        return None
    row = subset.sample(1).iloc[0]
    return row


def render_tn_map(df=None, highlight_district=None, sentiment=None):
    # Abstract shape visualization for Tamil Nadu map
    coords = {
        'Chennai': (13.0827, 80.2707), 'Vellore': (12.9165, 79.1325),
        'Salem': (11.6643, 78.1460), 'Erode': (11.3410, 77.7172),
        'Coimbatore': (11.0168, 76.9558), 'Trichy': (10.7905, 78.7047),
        'Thanjavur': (10.7870, 79.1378), 'Namakkal': (11.2239, 78.1655),
        'Madurai': (9.9252, 78.1198), 'Kanyakumari': (8.0883, 77.5385)
    }

    districts = list(coords.keys())
    lats = [coords[d][0] for d in districts]
    lons = [coords[d][1] for d in districts]

    # Calculate district sentiments and concerns
    district_sentiments = {}
    district_concerns = {}
    if df is not None and not df.empty:
        if 'District' in df.columns and 'Prior_Sentiment_Index' in df.columns:
            grouped = df.groupby('District')['Prior_Sentiment_Index'].mean()
            for d in districts:
                district_sentiments[d] = grouped.get(d, 0)
        else:
            for d in districts:
                district_sentiments[d] = 0
                
        if 'District' in df.columns and 'Primary_Concern' in df.columns:
            for d in districts:
                sub = df[df['District'] == d]
                if not sub.empty:
                    district_concerns[d] = sub['Primary_Concern'].mode()[0]
                else:
                    district_concerns[d] = "General Development"
        else:
            for d in districts:
                district_concerns[d] = "General Development"
    else:
        for d in districts:
            district_sentiments[d] = 0
            district_concerns[d] = "General Development"

    colors = []
    sizes = []
    glow_colors = []
    
    for d in districts:
        val = district_sentiments.get(d, 0)
        if d == highlight_district and sentiment:
            if sentiment == 'support':
                color = '#10b981'  # Emerald Green
            elif sentiment == 'anger':
                color = '#ef4444'  # Rose Red
            else:
                color = '#f59e0b'  # Amber
            size = 35
        else:
            if val > 0.1:
                color = '#10b981' # Support
            elif val < -0.1:
                color = '#ef4444' # Anger
            else:
                color = 'rgba(255, 255, 255, 0.4)' # Neutral
            size = 20

        colors.append(color)
        sizes.append(size)
        glow_colors.append(color)

    fig = go.Figure()

    hover_text_list = []
    for d in districts:
        c_val = district_sentiments.get(d, 0)
        status = "Strong Support" if c_val > 0.1 else ("Strong Opposition" if c_val < -0.1 else "Neutral / Mixed")
        concern = district_concerns.get(d, "General")
        base = f"<b>{d}</b><br>Status: {status}<br>Top Concern: {concern}"
        if d == highlight_district:
            base += "<br><i>(Highlighted Focus Area)</i>"
        hover_text_list.append(base)

    fig.add_trace(go.Scatter(
        x=lons,
        y=lats,
        mode='markers+text',
        marker=dict(
            size=sizes,
            color=colors,
            line=dict(width=2, color=glow_colors),
        ),
        text=districts,
        textposition="top center",
        textfont=dict(color='rgba(255,255,255,0.7)', size=11, family="Arial"),
        hoverinfo='text',
        hovertext=hover_text_list,
        showlegend=False
    ))

    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin={"r":10,"t":10,"l":10,"b":10},
        height=500,
        hoverlabel=dict(bgcolor="rgba(20,20,30,0.9)", font_color="white", bordercolor="#00e5ff")
    )

    st.plotly_chart(fig, use_container_width=True)

# --- New UI Components ---
def render_council_header(selected_agents, active_agent_name=None):
    """Visualizes the 'Council' of agents at the top."""
    st.markdown("### 🤝 The Decision Council")
    cols = st.columns(len(selected_agents))
    agent_emojis = ["🧪", "🏢", "⚖️", "💰", "🏥", "🔧", "💻", "🌲"]
    
    for i, agent in enumerate(selected_agents):
        is_active = agent.name == active_agent_name
        border = "2px solid #8b5cf6" if is_active else "1px solid rgba(255,255,255,0.1)"
        opacity = "1.0" if is_active else "0.6"
        
        with cols[i]:
            st.markdown(f"""
                <div style="text-align: center; padding: 10px; border-radius: 12px; border: {border}; opacity: {opacity}; background: rgba(255,255,255,0.05);">
                    <div style="font-size: 24px;">{agent_emojis[i % len(agent_emojis)]}</div>
                    <div style="font-size: 0.7em; font-weight: bold; color: white;">{agent.name.split()[-1]}</div>
                </div>
            """, unsafe_allow_html=True)
    
    # Close the gap between council cards and the tabs below
    st.markdown("<div style='margin-bottom: -1.5rem;'></div>", unsafe_allow_html=True)

def render_premium_chat(msg, agent_colors, agent_emojis_map):
    """Modern chat bubble with avatars and timestamps."""
    name = msg.get("agent_name", "Unknown")
    archetype = msg.get("archetype", "Unknown")
    content = escape_html(msg.get("content", ""))
    msg_type = msg.get("msg_type", "statement")
    time_str = msg.get("timestamp", "")
    
    if time_str:
        try:
            time_obj = datetime.fromisoformat(time_str)
            time_display = time_obj.strftime("%H:%M")
        except:
            time_display = "Now"
    else:
        time_display = "Now"
        
    color = agent_colors.get(name, "#8b5cf6")
    emoji = agent_emojis_map.get(name, "👤")
    
    type_icons = {"question": "❓", "challenge": "⚡", "opinion_change": "🔄", "agreement": "✅", "opening": "📌", "closing": "📋", "local_testimony": "🌾"}
    icon = type_icons.get(msg_type, "💬")

    # Audio generation button and bubble in same row
    # Use a stable hash (hashlib) instead of Python's hash() which varies across reruns
    raw_id = msg.get("message_id")
    if raw_id is None:
        raw_id = hashlib.md5(msg.get("content", "").encode("utf-8")).hexdigest()
    msg_id = str(raw_id)
    col_bubble, col_audio = st.columns([0.9, 0.1])
    
    with col_bubble:
        st.markdown(f"""
            <div style="display: flex; gap: 15px; margin-bottom: 25px; align-items: flex-start;">
                <div style="background: linear-gradient(135deg, {color}, #475569); min-width: 45px; height: 45px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 22px; box-shadow: 0 4px 15px rgba(0,0,0,0.3); border: 2px solid rgba(255,255,255,0.1);">
                    {emoji}
                </div>
                <div style="flex-grow: 1; background: rgba(30, 30, 40, 0.6); backdrop-filter: blur(10px); border-radius: 0 20px 20px 20px; padding: 18px 24px; border: 1px solid rgba(255,255,255,0.05); border-left: 4px solid {color}; box-shadow: 0 4px 15px rgba(0,0,0,0.1);">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                        <div>
                            <span style="font-weight: 700; color: #f8fafc; font-size: 0.95em;">{name}</span>
                            <span style="color: {color}; font-size: 0.8em; margin-left: 8px; font-weight: 500;">{icon} {archetype}</span>
                        </div>
                        <span style="color: #64748b; font-size: 0.75em;">{time_display}</span>
                    </div>
                    <div style="font-size: 0.95em; line-height: 1.6; color: #e2e8f0;">
                        {content}
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    with col_audio:
        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
        is_playing = st.session_state.get("playing_audio_id") == msg_id
        button_label = "⏹️" if is_playing else "🎙️"
        
        # We use a container to render the audio element immediately on click
        audio_placeholder = st.empty()
        
        if st.button(button_label, key=f"audio_{msg_id}", help="Listen to this message"):
            if is_playing:
                # Stop playing
                st.session_state.playing_audio_id = None
                st.session_state.playing_audio_bytes = None
                st.session_state.playing_audio_agent = None
                st.rerun()
            else:
                # Start playing
                try:
                    with st.spinner("Generating audio..."):
                        original_content = msg.get("content", "")
                        # st.write(f"DEBUG: Generating audio for {name} using {archetype}")
                        audio_bytes = generate_speech(
                            original_content,
                            archetype,
                            name
                        )
                        st.session_state.playing_audio_id = msg_id
                        st.session_state.playing_audio_bytes = audio_bytes
                        st.session_state.playing_audio_agent = name
                        
                        # st.write(f"DEBUG: Received {len(audio_bytes)} bytes")
                        
                        # Render the audio player directly (do NOT st.rerun here — 
                        # it would destroy the page before audio can play)
                        with audio_placeholder:
                            st.audio(audio_bytes, format="audio/wav", autoplay=True)
                except Exception as e:
                    st.error(f"TTS Error: {str(e)}")
                    # st.exception(e)

# --- Main Application Execution ---
def main():
    apply_custom_styles()
    initialize_session_state()

    st.title("🏛️ TN Policy Impact Dashboard")
    
    # Pre-calculate selected_agents from session state to ensure stability
    selected_agents = [ag for ag in AGENT_ARCHETYPES if ag.name in st.session_state.selected_agent_names]

    # Audio Player (Sticky at top when active)
    if st.session_state.get("playing_audio_bytes"):
        with st.container():
            st.markdown(f"""
                <div style="background: rgba(139, 92, 246, 0.1); border-radius: 15px; padding: 15px; border: 1px solid rgba(139, 92, 246, 0.3); margin-bottom: 20px; display: flex; align-items: center; justify-content: space-between;">
                    <div style="display: flex; align-items: center; gap: 10px;">
                        <span style="font-size: 20px;">🔊</span>
                        <span style="color: #f8fafc; font-weight: 600;">Now Playing: {st.session_state.playing_audio_agent}</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)
            col1, col2 = st.columns([0.85, 0.15])
            with col1:
                st.audio(st.session_state.playing_audio_bytes, format="audio/wav", autoplay=True)
            with col2:
                if st.button("Stop ⏹️", use_container_width=True):
                    st.session_state.playing_audio_id = None
                    st.session_state.playing_audio_bytes = None
                    st.session_state.playing_audio_agent = None
                    st.rerun()

    # 1. Dynamic Phase Stepper (4 phases)
    phase_labels = [
        "1. Regional Calibration",
        "2. Agent Initialization",
        "3. Deliberation",
        "4. Synthesis & Roadmap"
    ]
    current_phase = st.session_state.current_phase
    step_cols = st.columns(4)
    for i, label in enumerate(phase_labels):
        active_class = "stepper-active" if (i + 1) <= current_phase else ""
        step_cols[i].markdown(f'<div class="stepper-box {active_class}">{label}</div>', unsafe_allow_html=True)

    phase_descriptions = {
        1: "Regional calibration engages with the Tamil Nadu synthetic dataset and loading regional context.",
        2: "Agent initialization assigns personas, archetypes, and prepares deliberation narratives.",
        3: "Deliberation initiates the multi-agent discussion loop.",
        4: "Synthesis & Roadmap: Producing final consensus and actionable implementation guidance with regional mapping."
    }
    st.info(phase_descriptions.get(current_phase, "Ready to begin."))

    # 2. Sidebar (Config + TN dataset calibration)
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Status Check
        gemini_key = os.getenv("GEMINI_API_KEY") or settings.gemini_api_key
        if not gemini_key:
            st.error("🔑 GEMINI_API_KEY Missing in .env")
            st.caption("TTS (Audio) features are disabled.")

        llm_provider = st.selectbox("LLM Intelligence", ["groq", "ollama", "gemini"], 
                                     index=["groq", "ollama", "gemini"].index(settings.llm_provider))

        st.markdown("---")
        st.subheader("TN Data Synthesis")
        if st.button("Generate TN Dataset (2,000 samples)"):
            df = generate_tn_dataset(2000)
            st.session_state.tn_dataset = df
            st.session_state.current_phase = 1
            st.success("✅ Synthetic TN dataset generated and saved to tn_policy_simulation_data.csv")

        if st.session_state.tn_dataset is not None:
            st.write("**Sample rows:**")
            st.dataframe(st.session_state.tn_dataset.sample(5), height=220)

        st.markdown("---")
        st.subheader("Select Stakeholders")
        
        # Initialize selected_agent_names if empty
        if not st.session_state.selected_agent_names:
            st.session_state.selected_agent_names = [AGENT_ARCHETYPES[i].name for i in range(5)]
            
        current_selection = []
        for archetype in AGENT_ARCHETYPES:
            is_selected = archetype.name in st.session_state.selected_agent_names
            if st.checkbox(f"{archetype.name}", value=is_selected, key=f"sidebar_{archetype.name}"):
                current_selection.append(archetype.name)
        
        # Update session state if it changed without rerun (let next interaction handle it)
        st.session_state.selected_agent_names = current_selection
        # Re-sync the local selected_agents variable
        selected_agents = [ag for ag in AGENT_ARCHETYPES if ag.name in current_selection]

        st.session_state.num_rounds = st.slider("Discussion Depth", 1, 5, key="depth_slider")
        num_rounds = st.session_state.num_rounds
        st.caption("Higher depth allows for more cross-agent challenging.")

    # 3. Main Content Area
    st.header("📝 Policy Proposal")
    
    # Example Expandable
    with st.expander("📋 View Example Policies"):
        example_policies = {
            "🌿 Carbon Tax": "Implement a carbon tax of $50 per ton of CO2 emissions on all major industries. Revenue collected will fund renewable energy subsidies and green infrastructure projects across Tamil Nadu, with special incentives for rural solar adoption.",
            "💰 Universal Basic Income": "Provide a universal basic income of ₹3,000 per month to all adults below the poverty line in Tamil Nadu. The program will be funded through a combination of state revenue reallocation and central government welfare scheme consolidation.",
            "🌾 Agricultural Subsidy Reform": "Restructure agricultural subsidies to replace blanket fertilizer subsidies with direct benefit transfers to farmers. Introduce crop insurance mandates and incentivize organic farming through premium pricing support in Thanjavur and delta districts.",
            "🏥 Rural Healthcare Expansion": "Establish 500 new primary health centers across underserved rural districts in Tamil Nadu. Deploy telemedicine infrastructure and train 10,000 community health workers with a focus on maternal care and chronic disease management.",
            "💻 Digital Literacy Mission": "Launch a statewide digital literacy program targeting 5 million citizens in rural Tamil Nadu. Provide subsidized tablets, free internet access at village panchayats, and vocational training in IT skills for youth aged 18-35.",
            "🏗️ Smart City Infrastructure": "Invest ₹15,000 crore in upgrading urban infrastructure across Chennai, Coimbatore, and Madurai. Focus on intelligent traffic management, waste processing plants, affordable housing, and public EV charging networks.",
        }
        
        policy_items = list(example_policies.items())
        # Display in rows of 3
        for row_start in range(0, len(policy_items), 3):
            row_items = policy_items[row_start:row_start + 3]
            cols = st.columns(len(row_items))
            for col, (title, text) in zip(cols, row_items):
                with col:
                    if st.button(title, key=f"ex_{title}", use_container_width=True):
                        st.session_state.policy_text = text
                        st.session_state.main_policy_input = text
                        st.rerun()

    policy_text = st.text_area("", height=130, placeholder="Enter policy text here...", key="main_policy_input")
    st.session_state.policy_text = policy_text

    agent_colors = {
        "Dr. Sarah Chen": "#4CAF50", "Marcus Johnson": "#2196F3", 
        "Rev. Maria Rodriguez": "#FF9800", "James Wright": "#9C27B0",
        "Dr. Aisha Patel": "#F44336", "Tom Anderson": "#00BCD4", 
        "Dr. Emily Zhang": "#FF5722", "Chief Robert Blackfeather": "#795548",
        "Global Trend Analyst": "#eab308"
    }
    emojis = ["🧪", "🏢", "⚖️", "💰", "🏥", "🔧", "💻", "🌲", "🌍"]
    agent_emojis_map = {}
    from agents.archetypes import AGENT_ARCHETYPES as ALL_ARCHETYPES
    for i, ag in enumerate(ALL_ARCHETYPES):
        agent_emojis_map[ag.name] = emojis[i % len(emojis)]
    agent_emojis_map["Farmer from Thanjavur"] = "🌾"

    # 4. Results Section (Moved before Start button logic to persist on reruns)
    if st.session_state.simulation_run and st.session_state.simulation_results:
        st.session_state.current_phase = 4
        res_data = st.session_state.simulation_results
        res = res_data["results"]

        render_council_header(selected_agents)

        tab1, tab2, tab3, tab4, tab5 = st.tabs(["🗨️ Discussion", "🗺️ Synthesis & Roadmap", "🎯 Final Conclusion", "📋 Agent Minds", "📊 Analytics"])

        with tab1:
            st.caption("Final transcript of the agent deliberation rounds.")

            # Feature: Filter by Agent
            agent_names = ["All Agents"] + list(res["agent_minds"].keys())
            if "Farmer from Thanjavur" in [m.get("agent_name") for m in res["messages"]] and "Farmer from Thanjavur" not in agent_names:
                agent_names.append("Farmer from Thanjavur")

            col1, col2 = st.columns([1, 2])
            with col1:
                selected_filter = st.selectbox("🔍 Filter by Agent", agent_names, index=0)

            for msg in res["messages"]:
                if selected_filter == "All Agents" or msg.get("agent_name") == selected_filter:
                    render_premium_chat(msg, agent_colors, agent_emojis_map)

        with tab2:
            st.markdown("### 🗺️ Implementation Roadmap")
            # Roadmap presentation using flow structure
            roadmap_html = f"""
            <div style="display: flex; flex-direction: column; gap: 15px; margin-bottom: 30px;">
                <div class="glass-card" style="border-left: 5px solid #00e5ff; margin-bottom: 0; padding: 20px;">
                    <h4 style="margin:0; color:#00e5ff;">Phase 1: Immediate Implementation (0-6 Months)</h4>
                    <p style="margin:5px 0 0 0;">Target highly supportive and critical regions (e.g., {'Thanjavur' if st.session_state.thanjavur_sentiment == 'support' else 'Primary Stakeholder Zones'}).</p>
                </div>
                <div style="font-size: 24px; text-align: center; color: rgba(255,255,255,0.3); margin: -10px 0;">⬇️</div>
                <div class="glass-card" style="border-left: 5px solid #f39c12; margin-bottom: 0; padding: 20px;">
                    <h4 style="margin:0; color:#f39c12;">Phase 2: Evaluation & Phased Rollout (6-12 Months)</h4>
                    <p style="margin:5px 0 0 0;">Deploy policy in neutral or mixed-sentiment areas while running feedback loops.</p>
                </div>
                <div style="font-size: 24px; text-align: center; color: rgba(255,255,255,0.3); margin: -10px 0;">⬇️</div>
                <div class="glass-card" style="border-left: 5px solid #ff3366; margin-bottom: 0; padding: 20px;">
                    <h4 style="margin:0; color:#ff3366;">Phase 3: Targeted Refinement (12+ Months)</h4>
                    <p style="margin:5px 0 0 0;">Address friction in opposing areas (e.g., {'Thanjavur' if st.session_state.thanjavur_sentiment == 'anger' else 'Skeptical Districts'}) via customized adaptations.</p>
                </div>
            </div>
            """
            st.markdown(roadmap_html, unsafe_allow_html=True)

            st.markdown("### 🌐 Regional Map Visualization")
            highlight = 'Thanjavur' if st.session_state.thanjavur_sentiment else None
            render_tn_map(df=st.session_state.tn_dataset, highlight_district=highlight, sentiment=st.session_state.thanjavur_sentiment)

            # Simple Agreement Bar Chart
            if st.session_state.tn_dataset is not None:
                st.markdown("<br>### 📊 Regional Agreement vs Disagreement", unsafe_allow_html=True)
                df_map = st.session_state.tn_dataset

                def classify_sent(x):
                    if x > 0.1: return 'Support'
                    if x < -0.1: return 'Oppose'
                    return 'Neutral'

                if 'Prior_Sentiment_Index' in df_map.columns:
                    sent_df = df_map.copy()
                    sent_df['Agreement'] = sent_df['Prior_Sentiment_Index'].apply(classify_sent)
                    counts = sent_df.groupby(['District', 'Agreement']).size().reset_index(name='Count')
                    color_map = {'Support': '#10b981', 'Oppose': '#ef4444', 'Neutral': '#f59e0b'}
                    fig_bar = px.bar(
                        counts, x="District", y="Count", color="Agreement", 
                        barmode="group", template="plotly_dark", color_discrete_map=color_map,
                        title="Demographic Pulse by Region"
                    )
                    fig_bar.update_layout(
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)"
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)

        with tab3:
            # Final Conclusion Block
            if str(st.session_state.thanjavur_sentiment) == 'support':
                verdict_icon, verdict_color, verdict_text = "✅", "#10b981", "POLICY SUITS THE REGION"
                reason = "The underlying regional infrastructure and sentiment strongly favor this policy's implementation."
            elif str(st.session_state.thanjavur_sentiment) == 'anger':
                verdict_icon, verdict_color, verdict_text = "⚠️", "#ef4444", "POLICY DOES NOT SUIT"
                reason = "Key regional stakeholders project significant friction; substantial revisions are required."
            else:
                verdict_icon, verdict_color, verdict_text = "⚖️", "#f59e0b", "NEUTRAL/MIXED RECEPTION"
                reason = "The policy shows average suitability, requiring targeted pilots before wide deployment."

            st.markdown(f"""
                <div class="glass-card" style="text-align: center; padding: 40px 20px;">
                    <h3 style="color: {verdict_color}; margin-top: 0; font-size: 1.8em;">{verdict_icon} {verdict_text}</h3>
                    <p style="color: rgba(255,255,255,0.8); font-size: 1.2em; margin-bottom: 0;">{reason}</p>
                </div>
            """, unsafe_allow_html=True)

            # Detailed Consensus Analysis with TTS button in top-right
            consensus_text = res['group_conclusion']
            consensus_id = hashlib.md5(consensus_text.encode("utf-8")).hexdigest()
            
            col_consensus, col_consensus_audio = st.columns([0.93, 0.07])
            
            with col_consensus:
                st.markdown(f"""
                    <div style='background: rgba(255,255,255,0.02); color: white; padding: 30px; border-radius: 15px; border: 1px solid rgba(255,255,255,0.1); margin-top: 20px; margin-bottom: 20px;'>
                        <h4 style='margin-top:0; color:#8b5cf6;'>Detailed Consensus Analysis</h4>
                        {re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', consensus_text).replace(chr(10), '<br>')}
                    </div>
                """, unsafe_allow_html=True)
            
            with col_consensus_audio:
                st.markdown("<div style='margin-top: 25px;'></div>", unsafe_allow_html=True)
                is_consensus_playing = st.session_state.get("playing_audio_id") == consensus_id
                consensus_btn_label = "⏹️" if is_consensus_playing else "🎙️"
                
                consensus_audio_placeholder = st.empty()
                
                if st.button(consensus_btn_label, key=f"audio_consensus_{consensus_id}", help="Listen to consensus analysis"):
                    if is_consensus_playing:
                        st.session_state.playing_audio_id = None
                        st.session_state.playing_audio_bytes = None
                        st.session_state.playing_audio_agent = None
                        st.rerun()
                    else:
                        try:
                            with st.spinner("Generating audio..."):
                                audio_bytes = generate_speech(
                                    consensus_text,
                                    "Global Strategy & Trend Analyst",
                                    "Consensus Analysis"
                                )
                                st.session_state.playing_audio_id = consensus_id
                                st.session_state.playing_audio_bytes = audio_bytes
                                st.session_state.playing_audio_agent = "Consensus Analysis"
                                
                                with consensus_audio_placeholder:
                                    st.audio(audio_bytes, format="audio/wav", autoplay=True)
                        except Exception as e:
                            st.error(f"TTS Error: {str(e)}")

            # Feature: Download Report
            report_content = f"# Policy Impact Simulator: Consensus Report\n\n## Conclusion\n{res['group_conclusion']}\n\n## Deliberation Log\n"
            for m in res['messages']:
                report_content += f"\n[{m.get('timestamp', 'Now')}] {m.get('agent_name')} ({m.get('archetype')}): {m.get('content')}"

            st.download_button(
                label="📥 Download Complete Report",
                data=report_content,
                file_name="policy_consensus_report.md",
                mime="text/markdown",
                use_container_width=True
            )

        with tab4:
            for name, mind in res["agent_minds"].items():
                with st.expander(f"**{name}**"):
                    # --- Opening Stance with mic ---
                    opening_text = mind.get('initial_stance', "No record.")
                    opening_id = hashlib.md5(f"opening_{name}_{opening_text}".encode("utf-8")).hexdigest()
                    
                    col_a, col_a_mic = st.columns([0.93, 0.07])
                    with col_a:
                        st.markdown("**Opening Stance**")
                        st.info(opening_text)
                    with col_a_mic:
                        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
                        is_opening_playing = st.session_state.get("playing_audio_id") == opening_id
                        opening_btn = "⏹️" if is_opening_playing else "🎙️"
                        opening_audio_ph = st.empty()
                        if st.button(opening_btn, key=f"audio_opening_{opening_id}", help=f"Listen to {name}'s opening stance"):
                            if is_opening_playing:
                                st.session_state.playing_audio_id = None
                                st.session_state.playing_audio_bytes = None
                                st.session_state.playing_audio_agent = None
                                st.rerun()
                            else:
                                try:
                                    with st.spinner("Generating audio..."):
                                        archetype = next((ag.archetype for ag in selected_agents if ag.name == name), "Unknown")
                                        audio_bytes = generate_speech(opening_text, archetype, name)
                                        st.session_state.playing_audio_id = opening_id
                                        st.session_state.playing_audio_bytes = audio_bytes
                                        st.session_state.playing_audio_agent = f"{name} (Opening)"
                                        with opening_audio_ph:
                                            st.audio(audio_bytes, format="audio/wav", autoplay=True)
                                except Exception as e:
                                    st.error(f"TTS Error: {str(e)}")

                    # --- Final Position with mic ---
                    final_text = mind.get('final_position', "No record.")
                    final_id = hashlib.md5(f"final_{name}_{final_text}".encode("utf-8")).hexdigest()
                    
                    col_b, col_b_mic = st.columns([0.93, 0.07])
                    with col_b:
                        st.markdown("**Final Position**")
                        st.success(final_text)
                    with col_b_mic:
                        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
                        is_final_playing = st.session_state.get("playing_audio_id") == final_id
                        final_btn = "⏹️" if is_final_playing else "🎙️"
                        final_audio_ph = st.empty()
                        if st.button(final_btn, key=f"audio_final_{final_id}", help=f"Listen to {name}'s final position"):
                            if is_final_playing:
                                st.session_state.playing_audio_id = None
                                st.session_state.playing_audio_bytes = None
                                st.session_state.playing_audio_agent = None
                                st.rerun()
                            else:
                                try:
                                    with st.spinner("Generating audio..."):
                                        archetype = next((ag.archetype for ag in selected_agents if ag.name == name), "Unknown")
                                        audio_bytes = generate_speech(final_text, archetype, name)
                                        st.session_state.playing_audio_id = final_id
                                        st.session_state.playing_audio_bytes = audio_bytes
                                        st.session_state.playing_audio_agent = f"{name} (Final)"
                                        with final_audio_ph:
                                            st.audio(audio_bytes, format="audio/wav", autoplay=True)
                                except Exception as e:
                                    st.error(f"TTS Error: {str(e)}")

        with tab5:
            stats = res.get("discussion_stats", {})
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Messages", stats.get("total_messages", 0))
            c2.metric("Questions", stats.get("questions_asked", 0))
            c3.metric("Opinion Shifts", stats.get("opinion_changes", 0))
            c4.metric("Participants", len(selected_agents))

            # Simple Chart Example
            type_df = pd.DataFrame([{"Type": k.title(), "Count": v} for k, v in stats.get("message_types", {}).items()])
            if not type_df.empty:
                fig = px.bar(type_df, x="Type", y="Count", template="plotly_dark", color_discrete_sequence=["#8b5cf6"])
                st.plotly_chart(fig, use_container_width=True)

        # Option to reset/new simulation
        if st.button("🔄 Start New Simulation"):
            st.session_state.simulation_run = False
            st.session_state.simulation_results = None
            st.session_state.current_phase = 1
            st.session_state.playing_audio_id = None
            st.session_state.playing_audio_bytes = None
            st.session_state.playing_audio_agent = None
            st.rerun()

    # Show Start Simulation button ONLY if no simulation is currently running
    num_selected = len(selected_agents)
    can_start = policy_text and (5 <= num_selected <= 8)
    
    if not st.session_state.simulation_run:
        if st.button("▶️ Start Simulation", type="primary", disabled=not can_start):
            st.session_state.current_phase = 2
            
            st.info("🎙️ Live Deliberation Broadcast is Active...")
            live_chat_container = st.container()
            
            def handle_new_message(msg_dict):
                with live_chat_container:
                    render_premium_chat(msg_dict, agent_colors, agent_emojis_map)
                    
            try:
                sim = GroupDiscussionSimulation(selected_agents, ui_callback=handle_new_message)
                
                # --- RAG DATASET INJECTION ---
                rag_context = ""
                if st.session_state.tn_dataset is not None:
                    df_run = st.session_state.tn_dataset
                    sup = len(df_run[df_run['Prior_Sentiment_Index'] > 0.1])
                    opp = len(df_run[df_run['Prior_Sentiment_Index'] < -0.1])
                    neu = len(df_run) - sup - opp
                    if 'Primary_Concern' in df_run.columns:
                        top_concerns = df_run['Primary_Concern'].value_counts().head(3).to_dict()
                    else:
                        top_concerns = "General Development"
                    rag_context = f"\n\n=== GROUND TRUTH DATASET CONTEXT (RAG) ===\nOut of {len(df_run)} surveyed citizens in the state:\n- {sup} Support the policy\n- {opp} Oppose the policy\n- {neu} are Neutral\nTop 3 Regional Concerns: {top_concerns}\n\nCRITICAL: Please EXPLICITLY refer to these exact statistical facts in your discussion to justify your arguments!\n=========================================="
                
                results = sim.run_discussion((policy_text or "") + rag_context, duration_rounds=num_rounds)

                # Append a farmer from Thanjavur message when data exists
                if st.session_state.tn_dataset is not None:
                    farm_sample = get_thanjavur_farmer_from_dataset(st.session_state.tn_dataset)
                    if farm_sample is not None:
                        prior_score = farm_sample['Prior_Sentiment_Index']
                        if prior_score >= 0.2:
                            sentiment = 'support'
                            tone = 'Supportive'
                        elif prior_score <= -0.2:
                            sentiment = 'anger'
                            tone = 'Angry'
                        else:
                            sentiment = 'neutral'
                            tone = 'Neutral'

                        st.session_state.thanjavur_sentiment = sentiment

                        thanjavur_msg = {
                            "agent_name": "Farmer from Thanjavur",
                            "archetype": "Local Farmer",
                            "content": f"{tone} voice: I am a farmer in Thanjavur. My top concern is water for rice fields and fair pricing. Policy effects on irrigation and market access are crucial.",
                            "msg_type": "local_testimony",
                            "round": num_rounds + 1,
                            "timestamp": datetime.now().isoformat()
                        }
                        if all(m.get('agent_name') != 'Farmer from Thanjavur' for m in results['messages']):
                            results['messages'].append(thanjavur_msg)
                            handle_new_message(thanjavur_msg)

                st.session_state.simulation_results = {"results": results, "simulation": sim, "policy": policy_text, "timestamp": datetime.now()}
                st.session_state.simulation_run = True
                st.session_state.current_phase = 3
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
        elif not can_start:
            if not policy_text:
                st.warning("👈 Please enter a policy proposal above.")
            if not (5 <= num_selected <= 8):
                st.warning(f"👈 Please select between 5 and 8 stakeholders in the sidebar (Current: {num_selected}).")
if __name__ == "__main__":
    main()