"""
Smart Triage System - Streamlit UI
AI-powered triage: risk level, department recommendation, priority queue, explainable insights.
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta
import json
import time

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# --- Import from src ---
from src.config import FEATURE_DISPLAY_NAMES, RISK_LEVELS, SYMPTOM_OPTIONS, HISTORY_OPTIONS
from src.preprocessing import load_data, preprocess_inference, load_preprocessor
from src.model import train_model, load_model, predict_risk, get_feature_importance
from src.explainer import get_shap_explainer, explain_prediction, get_patient_explanation
from src.department_mapping import recommend_department
from src.db import (
    init_db, add_patient, get_patients_for_doctor, get_all_patients_queue, 
    update_patient_status, authenticate_with_password, get_doctor_by_risk_and_experience,
    get_patient_history_for_doctor, authenticate, register_patient, get_all_doctors
)
from src.ehr_extractor import extract_and_parse_ehr

# Risk level -> priority (higher = seen first)
RISK_PRIORITY = {"High": 3, "Medium": 2, "Low": 1}

# --- Utility Functions ---

def build_patient_dict(age, gender, heart_rate, systolic_bp, diastolic_bp, temperature, spo2, symptoms, history):
    """Build feature dict for model (all columns expected by preprocessor)."""
    all_symptoms = {s: 1 if s in symptoms else 0 for s in SYMPTOM_OPTIONS}
    all_history = {h: 1 if h in history else 0 for h in HISTORY_OPTIONS}
    return {
        "age": age,
        "gender": 1 if gender == "Male" else 0,
        "heart_rate": heart_rate,
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "temperature": temperature,
        "spo2": spo2,
        **all_history,
        **all_symptoms,
    }

def risk_color(risk):
    if risk == "High":
        return "#dc3545"
    if risk == "Medium":
        return "#fd7e14"
    return "#28a745"

def get_sorted_queue(patients):
    """Sort queue by: 1. Status (Waiting > Seen), 2. Risk (High > Low), 3. Time (Newest > Oldest)."""
    return sorted(patients, key=lambda p: (
        1 if p.get('status', 'waiting') != 'seen' else 0,
        RISK_PRIORITY.get(p["risk_level"], 0),
        p["priority_timestamp"]
    ), reverse=True)

# --- Views ---

def public_dashboard():
    """Public dashboard showing patient queue visualizations."""
    # Header with login button
    col1, col2 = st.columns([4, 1])
    with col1:
        st.markdown('<h1 class="main-header">🏥 Hospital Command Center</h1>', unsafe_allow_html=True)
        st.markdown('<p style="color: #64748b !important; margin-top: -15px;">Live Triage & Patient Flow Monitoring</p>', unsafe_allow_html=True)
    with col2:
        if st.button("🔐 Staff Login", use_container_width=True, type="primary"):
            st.query_params["page"] = "login"
            st.rerun()
    
    # Fetch all patients
    patients = get_all_patients_queue()
    
    if not patients:
        st.info("No patients in the queue currently.")
        return
    
    # Convert to DataFrame for easier analysis
    df = pd.DataFrame(patients)
    
    # --- Sidebar Filters ---
    with st.sidebar:
        st.markdown("### 🔍 Filters")
        all_depts = sorted(df['department'].unique().tolist())
        selected_depts = st.multiselect("Filter by Department", options=all_depts, default=all_depts)
        
        st.divider()
        st.caption("Auto-refreshing every 30s")
        if st.button("🔄 Refresh Now"):
            st.rerun()

    # Apply filters
    if selected_depts:
        df = df[df['department'].isin(selected_depts)]
    
    if df.empty:
        st.warning("No patients match the selected filters.")
        return

    # --- Risk Summary KPIs ---
    st.markdown("### 📊 System Overview")
    
    total_patients = len(df)
    high_risk = len(df[df['risk_level'] == 'High'])
    medium_risk = len(df[df['risk_level'] == 'Medium'])
    low_risk = len(df[df['risk_level'] == 'Low'])

    def create_kpi_card(label, value, color, icon):
        fig = go.Figure(go.Indicator(
            mode = "number",
            value = value,
            title = {"text": f"<span style='font-size:1em; color:gray'>{icon} {label}</span>"},
            number = {'font': {'color': color, 'size': 50}},
        ))
        fig.update_layout(height=150, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="#ffffff")
        return fig

    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    with kpi_col1:
        with st.container(border=True):
            st.plotly_chart(create_kpi_card("Total Patients", total_patients, "#0f172a", "👥"), use_container_width=True)
    with kpi_col2:
        with st.container(border=True):
            st.plotly_chart(create_kpi_card("High Risk", high_risk, "#dc3545", "🔴"), use_container_width=True)
    with kpi_col3:
        with st.container(border=True):
            st.plotly_chart(create_kpi_card("Medium Risk", medium_risk, "#fd7e14", "🟡"), use_container_width=True)
    with kpi_col4:
        with st.container(border=True):
            st.plotly_chart(create_kpi_card("Low Risk", low_risk, "#28a745", "🟢"), use_container_width=True)
    
    st.markdown("---")
    
    # --- Visualizations ---
    viz_col1, viz_col2 = st.columns(2)
    
    # Risk Level Distribution (Donut Chart)
    with viz_col1:
        with st.container(border=True):
            st.markdown("#### 🎯 Risk Distribution")
            risk_counts = df['risk_level'].value_counts()
            fig_risk = px.pie(
                values=risk_counts.values,
                names=risk_counts.index,
                color=risk_counts.index,
                color_discrete_map={'High': '#dc3545', 'Medium': '#fd7e14', 'Low': '#28a745'},
                hole=0.6
            )
            fig_risk.update_traces(textposition='outside', textinfo='percent+label')
            fig_risk.update_layout(
                showlegend=False,
                margin=dict(t=0, b=0, l=0, r=0),
                height=300,
                annotations=[dict(text=f'Total<br>{total_patients}', x=0.5, y=0.5, font_size=20, showarrow=False)]
            )
            st.plotly_chart(fig_risk, use_container_width=True)
    
    # Status Overview (Bar Chart)
    with viz_col2:
        with st.container(border=True):
            st.markdown("#### 🔄 Care Status")
            status_counts = df['status'].value_counts().rename(index={'waiting': 'Waiting', 'seen': 'Being Seen'})
            fig_status = px.bar(
                x=status_counts.values,
                y=status_counts.index,
                orientation='h',
                labels={'x': 'Patient Count', 'y': ''},
                color=status_counts.index,
                color_discrete_map={'Waiting': '#3b82f6', 'Being Seen': '#8b5cf6'}
            )
            fig_status.update_layout(
                showlegend=False,
                margin=dict(t=10, b=10, l=10, r=10),
                height=300,
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=False)
            )
            st.plotly_chart(fig_status, use_container_width=True)
    
    viz_col3, viz_col4 = st.columns([3, 2])

    # Department Insights
    with viz_col3:
        with st.container(border=True):
            st.markdown("#### 🏥 Load by Department")
            dept_risk = df.groupby(['department', 'risk_level']).size().reset_index(name='count')
            fig_dept = px.bar(
                dept_risk,
                x='department',
                y='count',
                color='risk_level',
                barmode='stack',
                labels={'count': 'Patient Count', 'department': 'Department'},
                color_discrete_map={'High': '#dc3545', 'Medium': '#fd7e14', 'Low': '#28a745'}
            )
            fig_dept.update_layout(
                margin=dict(t=10, b=10, l=10, r=10),
                height=350,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_dept, use_container_width=True)
    
    # Timeline Chart
    with viz_col4:
        with st.container(border=True):
            st.markdown("#### 📈 Arrival Velocity")
            df['timestamp'] = pd.to_datetime(df['priority_timestamp'])
            df_sorted = df.sort_values('timestamp')
            df_sorted['cumulative'] = range(1, len(df_sorted) + 1)
            
            fig_timeline = px.area(
                df_sorted,
                x='timestamp',
                y='cumulative',
                labels={'timestamp': 'Time', 'cumulative': 'Total Patients'},
                template="plotly_white"
            )
            fig_timeline.update_traces(line_color='#3b82f6', fillcolor='rgba(59, 130, 246, 0.2)')
            fig_timeline.update_layout(
                margin=dict(t=10, b=10, l=10, r=10),
                height=350,
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=False)
            )
            st.plotly_chart(fig_timeline, use_container_width=True)

def login_page():
    st.markdown('<p class="main-header">🏥 Healthcare Login</p>', unsafe_allow_html=True)
    
    # Tabs for Login and Registration
    tab_login, tab_register = st.tabs(["Login", "Create Patient Account"])
    
    with tab_login:
        role = st.radio("I am a:", ["Patient", "Doctor"], horizontal=True)
        
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submitted = st.form_submit_button("Login", type="primary")
            
            if submitted:
                user = authenticate_with_password(username, password)
                if user:
                    # Check role matches
                    if (role == "Patient" and user['role'] == 'patient') or (role == "Doctor" and user['role'] == 'doctor'):
                        st.session_state['user'] = user
                        st.success(f"Welcome, {user['full_name']}!")
                        # Clear login query param
                        if "page" in st.query_params:
                            del st.query_params["page"]
                        time.sleep(0.5)
                        st.rerun()
                    else:
                        st.error(f"Invalid credentials for {role} role.")
                else:
                    st.error("Invalid username or password.")
        
        if role == "Doctor":
            st.caption("Demo Doctor Credentials: doctor1/demo, doctor2/demo, doctor3/demo")
    
    with tab_register:
        patient_registration()

def patient_registration():
    """Patient account registration form."""
    st.markdown("#### Create Your Patient Account")
    
    with st.form("registration_form"):
        full_name = st.text_input("Full Name", placeholder="John Doe")
        email = st.text_input("Email", placeholder="john.doe@email.com")
        username = st.text_input("Username", placeholder="Choose a username")
        password = st.text_input("Password", type="password", placeholder="Choose a password")
        password_confirm = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
        
        submitted = st.form_submit_button("Create Account", type="primary")
        
        if submitted:
            if not all([full_name, email, username, password]):
                st.error("Please fill in all fields.")
            elif password != password_confirm:
                st.error("Passwords do not match.")
            elif len(password) < 4:
                st.error("Password must be at least 4 characters.")
            else:
                success = register_patient(username, full_name, email, password)
                if success:
                    st.success(f"Account created successfully! Please login with username: {username}")
                    time.sleep(2)
                    st.rerun()
                else:
                    st.error("Username already exists. Please choose a different username.")

def patient_view(user):
    st.markdown(f'<p class="main-header">🏥 Self-Triage - Welcome {user["full_name"]}</p>', unsafe_allow_html=True)
    
    st.info("👋 Please provide your current symptoms and vitals. Upload your medical history document (EHR/EMR) if available.")
    
    with st.form("triage_form"):
        st.markdown("#### 👤 Demographics")
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age", min_value=1, max_value=120, value=30)
        with c2:
            gender = st.selectbox("Gender", ["Male", "Female"])
        
        st.markdown("#### 🩺 Vitals & Clinical Signs")
        vc1, vc2, vc3 = st.columns(3)
        with vc1:
            heart_rate = st.number_input("Heart Rate (bpm)", 75)
            spo2 = st.number_input("SpO2 (%)", 98)
        with vc2:
            systolic = st.number_input("Systolic BP", 120)
            diastolic = st.number_input("Diastolic BP", 80)
        with vc3:
            temp = st.number_input("Temp (°C)", 36.8, step=0.1)

        st.markdown("#### 📝 Symptoms")
        symptoms = st.multiselect("Current Symptoms", options=SYMPTOM_OPTIONS, format_func=lambda x: FEATURE_DISPLAY_NAMES.get(x, x).replace("_", " ").title())
        
        st.markdown("#### 🏥 Pre-Existing Conditions")
        manual_history = st.multiselect(
            "Select any pre-existing medical conditions",
            options=HISTORY_OPTIONS,
            format_func=lambda x: FEATURE_DISPLAY_NAMES.get(x, x).replace("_", " ").title(),
            help="Select conditions you have been diagnosed with. This will be combined with any conditions extracted from your EHR document."
        )
        
        st.markdown("#### 📄 Medical History Document (Optional)")
        uploaded_file = st.file_uploader("Upload your medical history document (PDF)", type=["pdf"], help="We'll automatically extract additional medical conditions from your document")

        submitted = st.form_submit_button("Submit Triage", type="primary")

    if submitted:
        # 1. Start with manually selected conditions
        history = list(manual_history)  # Convert to list
        extracted_history = []
        file_path = None
        
        # 2. Extract additional conditions from uploaded file
        if uploaded_file is not None:
            # Save file
            upload_dir = Path(__file__).parent / "data" / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            
            safe_name = f"{int(time.time())}_{user['username']}.pdf"
            save_path = upload_dir / safe_name
            
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            file_path = str(save_path)
            
            # Extract medical history from PDF
            with st.spinner("Extracting medical history from document..."):
                extracted_history, error_msg = extract_and_parse_ehr(file_path)
                
                if extracted_history:
                    st.success(f"✅ Extracted {len(extracted_history)} medical conditions from your document")
                    # Merge with manual history (avoid duplicates)
                    for condition in extracted_history:
                        if condition not in history:
                            history.append(condition)
                elif error_msg:
                    if "extraction library not available" in error_msg:
                        st.error(f"❌ System Error: {error_msg}")
                        st.info("Please notify the administrator to install dependencies.")
                    else:
                        st.warning(f"⚠️ Extraction Error: {error_msg}")
                else:
                    st.warning("⚠️ No medical conditions identified in the document keywords.")
        
        # Display combined history
        if manual_history:
            st.info(f"📋 Manual conditions: {', '.join([FEATURE_DISPLAY_NAMES.get(c, c) for c in manual_history])}")
        if extracted_history:
            st.info(f"📄 Extracted conditions: {', '.join([FEATURE_DISPLAY_NAMES.get(c, c) for c in extracted_history])}")
        
        # 3. Run ML Model
        try:
            model, preprocessor = load_model()
        except FileNotFoundError:
            st.error("Model not trained yet. Please contact support.")
            st.stop()
        
        p_dict = build_patient_dict(age, gender, heart_rate, systolic, diastolic, temp, spo2, symptoms, history)
        risk, probs = predict_risk(model, preprocessor, p_dict)
        dept, reason = recommend_department(risk, symptoms, history)
        
        # 3. Auto-assign doctor based on risk and experience
        assigned_doctor = get_doctor_by_risk_and_experience(risk, dept)
        
        if not assigned_doctor:
            st.error(f"No available doctor in {dept} department. Please contact reception.")
            st.stop()
        
        # 4. Get explainability
        explanation = get_patient_explanation(model, p_dict, risk, probs, preprocessor=preprocessor)
        
        # 5. Save to DB
        patient_data = {
            'id': f"P-{user['username']}-{int(time.time())}",
            'name': user['full_name'],
            'age': age,
            'gender': gender,
            'symptoms': ",".join(symptoms),
            'risk_level': risk,
            'department': dept,
            'assigned_doctor_id': assigned_doctor['username'],
            'priority_timestamp': datetime.now().isoformat(),
            'triage_data': json.dumps({
                'probs': probs,
                'reason': reason,
                'features': p_dict,
                'medical_history_file': file_path,
                'extracted_history': history
            })
        }
        add_patient(patient_data)
        
        # 6. Display Results with Explainability
        st.success("✅ Triage Complete!")
        st.markdown("---")
        
        # Risk Level Display
        col1, col2 = st.columns([1, 2])
        with col1:
            risk_color_map = {'High': '#dc3545', 'Medium': '#fd7e14', 'Low': '#28a745'}
            st.markdown(f"""
                <div style="background:{risk_color_map[risk]}; color:white; padding:20px; border-radius:10px; text-align:center;">
                    <h2 style="margin:0; color:white;">Risk Level: {risk}</h2>
                    <p style="margin:5px 0 0 0; font-size:1.2rem; color:white;">Confidence: {explanation['confidence']:.1f}%</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                **👨‍⚕️ Assigned Doctor:** {assigned_doctor['full_name']}  
                **🏥 Department:** {assigned_doctor['department']}  
                **⭐ Experience Level:** {assigned_doctor['experience_level']}/5  
                **📋 Recommendation:** {reason}
            """)
        
        # Explainability Section
        st.markdown("### 🔍 Contributing Factors")
        st.caption("These factors influenced your risk assessment:")
        
        for i, (feature_name, feature_val, impact_desc, impact_pct) in enumerate(explanation['contributing_factors'], 1):
            st.markdown(f"""
                **{i}. {feature_name}**  
                - Value: `{feature_val}`  
                - Impact: {impact_desc} ({impact_pct:.1f}% contribution)
            """)
        
        st.markdown("---")
        st.info(f"🎯 You have been added to the priority queue. Your position will be determined by your risk level and arrival time.")
        
        # Option to logout
        if st.button("Complete & Logout"):
            del st.session_state['user']
            st.rerun()

def doctor_view(user):
    st.markdown(f'<p class="main-header">🩺 Doctor Dashboard - {user["full_name"]}</p>', unsafe_allow_html=True)
    
    # Auto-refresh loop placeholder (manual button + simulated reactive)
    if st.button("Refresh Dashboard"):
        st.rerun()

    # Create tabs
    tab1, tab2 = st.tabs(["🚀 Active Queue", "📋 Patient History"])
    
    with tab1:
        # Retrieve My Patients
        my_patients = get_patients_for_doctor(user['username'])
        
        # --- New Assignment Badge Logic ---
        now = datetime.now()
        recent_new_count = 0
        for p in my_patients:
            added_time = datetime.fromisoformat(p['priority_timestamp'])
            if (now - added_time) < timedelta(minutes=5):
                recent_new_count += 1
                
        col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
        col_kpi1.metric("My Patients Waiting", len(my_patients))
        col_kpi2.metric("New (last 5 min)", recent_new_count, delta=recent_new_count if recent_new_count > 0 else None)
        
        st.markdown("### My Patient Queue")
        
        if not my_patients:
            st.info("No patients assigned to you at the moment.")
        else:
            sorted_p = get_sorted_queue(my_patients)
            
            for p in sorted_p:
                risk_c = risk_color(p['risk_level'])
                
                # Identify if new
                added_time = datetime.fromisoformat(p['priority_timestamp'])
                is_new = (now - added_time) < timedelta(minutes=5)
                badge_label = "🆕 (NEW)" if is_new else ""
                
                with st.expander(f"{'🔴' if p['risk_level'] == 'High' else '🟡' if p['risk_level'] == 'Medium' else '🟢'} {p['name']} ({p['age']}y) {badge_label}"):
                    if is_new:
                         st.markdown(f'<span class="risk-badge" style="background:#dbeafe; color:#1e40af; font-size:0.8rem;">NEW ASSIGNMENT</span>', unsafe_allow_html=True)
                    c1, c2 = st.columns([2, 1])
                    with c1:
                        st.markdown(f"**Symptoms:** {p['symptoms']}")
                        if p['triage_data']:
                            try:
                                t_data = json.loads(p['triage_data'])
                                st.info(f"**Triage Note:** {t_data.get('reason', 'No specific notes.')}")
                                
                                # Check for PDF
                                pdf_path = t_data.get('medical_history_file')
                                if pdf_path and Path(pdf_path).exists():
                                    with open(pdf_path, "rb") as f:
                                        st.download_button(
                                            label="📄 Download Medical History (PDF)",
                                            data=f,
                                            file_name=Path(pdf_path).name,
                                            mime="application/pdf",
                                            key=f"dl_{p['id']}"
                                        )

                                # Confidence
                                probs = t_data.get('probs', {})
                                conf = probs.get(p['risk_level'], 0) * 100
                                st.progress(conf/100, text=f"Model Confidence: {conf:.1f}%")
                            except Exception as e:
                                st.error(f"Error parse triage data: {e}")
                                pass
                        st.caption(f"Arrived at: {p['priority_timestamp'].replace('T', ' ')}")
                        
                    with c2:
                        if st.button("Mark as Seen", key=f"seen_{p['id']}"):
                            update_patient_status(p['id'], 'seen')
                            st.success("Patient processed.")
                            time.sleep(1)
                            st.rerun()
                        if st.button("Discharge", key=f"dis_{p['id']}"):
                            update_patient_status(p['id'], 'discharged')
                            st.success("Patient discharged.")
                            time.sleep(1)
                            st.rerun()

    with tab2:
        st.markdown("### Complete Patient History")
        history = get_patient_history_for_doctor(user['username'])
        
        if not history:
            st.info("No historical records found.")
        else:
            # Table-like display for history
            for p in history:
                status_color = "#28a745" if p['status'] == 'discharged' else "#fd7e14" if p['status'] == 'seen' else "#dc3545"
                
                with st.container(border=True):
                    hc1, hc2, hc3 = st.columns([2, 1, 1])
                    with hc1:
                        st.markdown(f"**{p['name']}** ({p['age']}y, {p['gender']})")
                        st.caption(f"📅 {p['priority_timestamp'].replace('T', ' ')}")
                    with hc2:
                        st.markdown(f"Risk: **{p['risk_level']}**")
                        st.markdown(f"Dept: {p['department']}")
                    with hc3:
                        st.markdown(f'<span style="color:{status_color}; font-weight:bold;">{p["status"].upper()}</span>', unsafe_allow_html=True)
                    
                    with st.expander("View Triage Details"):
                        st.markdown(f"**Symptoms:** {p['symptoms']}")
                        if p['triage_data']:
                            try:
                                t_data = json.loads(p['triage_data'])
                                st.markdown(f"**Clinical Reason:** {t_data.get('reason', 'N/A')}")
                                
                                ext_hist = t_data.get('extracted_history', [])
                                if ext_hist:
                                    st.markdown(f"**Medical History:** {', '.join(ext_hist)}")
                                    
                                # Download button for PDF if it exists
                                pdf_path = t_data.get('medical_history_file')
                                if pdf_path and Path(pdf_path).exists():
                                    with open(pdf_path, "rb") as f:
                                        st.download_button(
                                            label="📄 View EHR (PDF)",
                                            data=f,
                                            file_name=f"history_{p['id']}.pdf",
                                            mime="application/pdf",
                                            key=f"hist_dl_{p['id']}"
                                        )
                            except:
                                st.caption("No additional triage data available.")

def main():
    st.set_page_config(page_title="Smart Triage & Coordination", page_icon="🏥", layout="wide")
    
    # Init DB
    init_db()
    
    # CSS Injection
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
        
        html, body, [data-testid="stAppViewContainer"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp { 
            background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%); 
        }
        
        .main-header { 
            font-size: 2.2rem; 
            font-weight: 700; 
            color: #0f172a !important; 
            margin-bottom: 8px; 
            letter-spacing: -0.025em;
        }

        /* Ensure all markdown headings are visible on light background */
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stMarkdown h5, .stMarkdown h6 {
            color: #0f172a !important;
        }

        /* Streamlit Header Elements (Deploy & Settings) */
        header[data-testid="stHeader"] button, 
        header[data-testid="stHeader"] svg,
        header[data-testid="stHeader"] span,
        header[data-testid="stHeader"] p {
            color: #ffffff !important;
            fill: #ffffff !important;
        }

        /* Streamlit Menu/Dropdown - Premium Dark Style */
        div[data-baseweb="popover"] *,
        div[data-baseweb="menu"] *,
        div[role="listbox"] * {
            color: #ffffff !important;
        }

        div[data-baseweb="menu"] li:hover,
        div[role="listbox"] li:hover {
            background-color: #334155 !important;
        }

        /* Multiselect options and selected tags font color */
        .stMultiSelect div[data-baseweb="select"] span,
        .stMultiSelect div[data-baseweb="tag"] span {
            color: #ffffff !important;
        }
        
        /* General Text Visibility on Light Background */
        p, span, li, [data-testid="stCaptionContainer"] {
            color: #1e293b !important;
        }

        /* Modern Card Styling */
        div[data-testid="stVerticalBlock"] > div[style*="border: 1px solid"] {
            background-color: white;
            border: 1px solid #e2e8f0 !important;
            border-radius: 12px !important;
            padding: 20px !important;
            box-shadow: 0 1px 3px 0 rgb(0 0 0 / 0.1), 0 1px 2px -1px rgb(0 0 0 / 0.1) !important;
        }

        .queue-row { 
            background: white; 
            padding: 15px; 
            border-radius: 12px; 
            margin-bottom: 12px; 
            box-shadow: 0 1px 3px rgba(0,0,0,0.05); 
            display: flex; 
            justify-content: space-between; 
            align-items: center; 
            border: 1px solid #f1f5f9;
        }
        
        .risk-badge { 
            padding: 6px 12px; 
            border-radius: 20px; 
            font-weight: 600; 
            font-size: 0.85rem;
        }
        
        /* Typography Improvements */
        [data-testid="stWidgetLabel"] p { 
            color: #475569 !important; 
            font-weight: 600 !important; 
            font-size: 0.95rem !important;
            margin-bottom: 8px !important;
        }

        /* Metric Styling */
        [data-testid="stMetricValue"] { 
            font-weight: 700 !important;
            color: #0f172a !important; 
        }
        
        /* Sidebar Styling - Targeted overrides */
        [data-testid="stSidebar"] {
            background-color: #0f172a !important;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] div {
            color: #f8fafc !important;
        }
        
        /* Button Styling Overrides */
        .stButton > button {
            border-radius: 8px !important;
            font-weight: 600 !important;
            transition: all 0.2s !important;
        }
        
        /* Ensure all button text is white for visibility */
        .stButton > button p, 
        .stButton > button span,
        .stButton > button div,
        .stDownloadButton > button p,
        .stDownloadButton > button span,
        .stDownloadButton > button div {
            color: #ffffff !important;
        }

        /* File Uploader Visibility Fixes */
        [data-testid="stFileUploader"] {
            background-color: white !important;
            border: 1px dashed #e2e8f0 !important;
            border-radius: 8px !important;
            padding: 10px !important;
        }
        [data-testid="stFileUploader"] section {
            background-color: #f8fafc !important;
            border-radius: 8px !important;
        }
        [data-testid="stFileUploader"] p, 
        [data-testid="stFileUploader"] span, 
        [data-testid="stFileUploader"] div,
        [data-testid="stFileUploader"] small {
            color: #1e293b !important;
        }
        [data-testid="stFileUploader"] button {
            border: 1px solid #cbd5e1 !important;
            background-color: white !important;
        }
        [data-testid="stFileUploader"] button * {
            color: #1e293b !important;
        }

        /* Help Tooltip Icon Visibility (The "tiny box") */
        [data-testid="stTooltipIcon"] svg {
            fill: #1e293b !important;
            color: #1e293b !important;
        }
        div[data-testid="stTooltipContent"] {
            background-color: #0f172a !important;
            color: white !important;
        }

        /* Hover effects */
        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1) !important;
        }
    </style>
    """, unsafe_allow_html=True)


    
    # Routing Logic
    if 'user' in st.session_state:
        # User is logged in - show role-based view
        user = st.session_state['user']
        
        # Sidebar Info
        with st.sidebar:
            st.image("https://img.icons8.com/color/96/medical-doctor.png", width=64)
            st.markdown(f"**{user['full_name']}**")
            # Show department only for doctors
            if user['role'] == 'doctor':
                st.markdown(f'<p style="color: #ffffff !important; font-weight: 700; font-size: 0.85rem; margin-bottom: 0;">{user["role"].capitalize()} • {user.get("department", "N/A")}</p>', unsafe_allow_html=True)
            else:
                st.markdown(f'<p style="color: #ffffff !important; font-weight: 700; font-size: 0.85rem; margin-bottom: 0;">{user["role"].capitalize()}</p>', unsafe_allow_html=True)
            
            if st.button("Log Out"):
                del st.session_state['user']
                # Clear query params on logout
                if "page" in st.query_params:
                    del st.query_params["page"]
                st.rerun()
                
            st.divider()
            # Model training actions (hidden for regular nurses unless requested, but kept for demo)
            if user['role'] == 'nurse': # Only nurse or admin manages model
                if st.checkbox("Show Model Controls"):
                     st.info("Model controls (generate data, train, etc) would go here.")
                     # ... (Keep original logic if needed, omitted for brevity as focus is heavily on workflow now)

        # Main Routing
        if user['role'] == 'patient':
            patient_view(user)
        elif user['role'] == 'doctor':
            doctor_view(user)
        else:
            st.error("Unknown role.")
    
    elif st.query_params.get("page") == "login":
        # Explicit login page request
        login_page()
    
    else:
        # Default - public dashboard
        public_dashboard()

if __name__ == "__main__":
    main()
