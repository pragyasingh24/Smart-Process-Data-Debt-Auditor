import streamlit as st
import pandas as pd
import numpy as np
from difflib import SequenceMatcher
import plotly.express as px
import plotly.graph_objects as go

# 1. Page Configuration for a Premium, Cinematic Dark Theme
st.set_page_config(
    page_title="Smart Process & Data Debt Auditor Engine",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Advanced CSS Injector for Enterprise Dark-Mode Look
st.markdown("""
    <style>
    /* Dark canvas backgrounds */
    .stApp { background-color: #030712; color: #f3f4f6; }
    [data-testid="stSidebar"] { background-color: #0b1329; border-right: 1px solid #1e293b; }
    
    /* Main titles */
    .main-header { font-size:36px; font-weight:800; color:#38bdf8; margin-bottom:2px; font-family:'Inter',sans-serif; }
    .sub-header { font-size:16px; color:#9ca3af; margin-bottom:25px; font-style: italic; }
    
    /* Premium Data Cards */
    .metric-box { 
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%); 
        padding: 24px; 
        border-radius: 12px; 
        border: 1px solid #312e81;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.5);
    }
    .metric-box-rejection { 
        background: linear-gradient(135deg, #0f172a 0%, #111827 100%); 
        padding: 24px; 
        border-radius: 12px; 
        border: 1px solid #374151;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.5);
    }
    
    /* Custom High-Impact Alert Banner to match Slide 4 */
    .verdict-banner {
        background-color: #78350f;
        color: #fef3c7;
        padding: 16px;
        border-left: 6px solid #f59e0b;
        border-radius: 8px;
        margin: 20px 0;
        font-weight: 500;
    }
    
    /* Cleaner text utility */
    .label-text { font-size:12px; color:#9ca3af; letter-spacing: 1px; font-weight:600; text-transform: uppercase;}
    .value-text-red { font-size:36px; font-weight:800; color:#ef4444; margin-top:5px; }
    .value-text-amber { font-size:36px; font-weight:800; color:#f59e0b; margin-top:5px; }
    .value-text-emerald { font-size:36px; font-weight:800; color:#10b981; margin-top:5px; }
    </style>
""", unsafe_allow_html=True)

# Application Header Row
st.markdown('<div class="main-header">Smart Process & Data Debt Auditor Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Strategy Framework Implementation: "There is no AI without process intelligence."</div>', unsafe_allow_html=True)

# Sidebar Pipeline Controls
st.sidebar.markdown("<h2 style='color:#38bdf8; font-size:18px; margin-bottom:10px;'>Data Ingestion Control</h2>", unsafe_allow_html=True)
uploaded_file = st.sidebar.file_uploader("Upload Legacy Accounts Payable Log (CSV)", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.markdown("<h3 style='color:#9ca3af; font-size:12px;'>ENGINE SPECS</h3>", unsafe_allow_html=True)
st.sidebar.caption("• String Match Constraints: ≥ 0.88 Similarity\n• Compliance Protocol: ISO Date Parsing Standard\n• Downstream Guardrail Architecture: Activated")

if uploaded_file is not None:
    # --- DATA COMPUTATION CORE ---
    df = pd.read_csv(uploaded_file)
    work_df = df.copy()
    
    # Cast target categories safely
    for col in ['Invoice_ID', 'Supplier_ID', 'Supplier_Name', 'Invoice_Date', 'Tax_Code', 'PO_Number', 'Payment_Status', 'Internal_Processing_Notes']:
        if col in work_df.columns:
            work_df[col] = work_df[col].astype(str).str.strip()
            
    # Standardize Dates
    work_df['Invoice_Date_Parsed'] = pd.to_datetime(work_df['Invoice_Date'], errors='coerce')
    work_df['Invoice_Date_Clean'] = work_df['Invoice_Date_Parsed'].dt.strftime('%Y-%m-%d')
    
    # Data Debt Layer - Fuzzy Match Logic
    work_df['Vendor_Key'] = work_df['Supplier_Name'].str.lower().str.replace(r'[^a-z0-9]+', '', regex=True)
    work_df['Date_Key'] = work_df['Invoice_Date_Clean']
    work_df['Invoice_Amount'] = pd.to_numeric(work_df['Invoice_Amount'], errors='coerce').fillna(0)
    work_df['Invoice_ID_Norm'] = work_df['Invoice_ID'].str.upper()
    
    exact_dup_mask = work_df.duplicated(subset=['Invoice_ID_Norm'], keep=False)
    near_dup_flags = []
    
    for idx, row in work_df.iterrows():
        same_group = work_df[
            (work_df['Vendor_Key'] == row['Vendor_Key']) & 
            (work_df['Date_Key'] == row['Date_Key']) & 
            (work_df['Invoice_Date_Clean'].notna())
        ]
        suspicious = False
        if len(same_group) > 1:
            for jdx, other in same_group.iterrows():
                if idx == jdx:
                    continue
                amt_diff = abs(row['Invoice_Amount'] - other['Invoice_Amount'])
                id_sim = SequenceMatcher(None, str(row['Invoice_ID_Norm']), str(other['Invoice_ID_Norm'])).ratio()
                max_amt = max(row['Invoice_Amount'], other['Invoice_Amount'])
                
                if max_amt > 0 and amt_diff > 0 and amt_diff <= max_amt * 0.05:
                    suspicious = True
                if id_sim >= 0.88 and amt_diff > 0:
                    suspicious = True
        near_dup_flags.append(suspicious)
        
    work_df['Near_Duplicate_Flag'] = near_dup_flags
    work_df['Exact_Duplicate_Flag'] = exact_dup_mask
    work_df['Duplicate_Risk_Flag'] = work_df['Exact_Duplicate_Flag'] | work_df['Near_Duplicate_Flag']
    
    risk_df = work_df[work_df['Duplicate_Risk_Flag'] == True]
    total_leakage = risk_df['Invoice_Amount'].sum()
    
    # Process Debt Text-Mining Handler
    def categorize_note(text):
        t = str(text).lower()
        if any(k in t for k in ['slack', 'whatsapp', 'chased','phone call with vendor','called vendor','disputed']):
            return 'Manual Communication / Approval Chasing'
        if any(k in t for k in ['ocr', 'unreadable', 'pdf', 'scan', 'image', 'conversion', 're-keyed']):
            return 'System / OCR Conversion Errors'
        if any(k in t for k in ['w-9', 'w9', 'tax form', 'compliance', 'missing tax', 'vendor form','doc']):
            return 'Compliance Gaps / Missing Documentation'
        if any(k in t for k in ['on leave', 'manager', 'director', 'vp', 'pending approval', 'escalation', 'cfo','leave','approval from vp','hold']):
            return 'Hierarchical Approval Delays'
        if t == '' or t == 'nan' or 'standard processing' in t or 'no issues' in t or 'on time' in t:
            return 'Standard Processing (No Debt)'
        return 'Other Process Friction'
        
    work_df['Bottleneck_Category'] = work_df['Internal_Processing_Notes'].apply(categorize_note)
    
    # Guardrail Logic
    critical_missing = (
        (work_df['Supplier_ID'].isna()) | (work_df['Supplier_ID'] == 'nan') | (work_df['Supplier_ID'] == '') |
        (work_df['Tax_Code'].isna()) | (work_df['Tax_Code'] == 'nan') | (work_df['Tax_Code'] == '')
    )
    rejection_count = work_df[critical_missing].shape[0]
    total_count = work_df.shape[0]
    rejection_percentage = (rejection_count / total_count) * 100 if total_count > 0 else 0
    
    # Isolated Manual Process Percentage calculation
    bottleneck_df = work_df[work_df['Bottleneck_Category'] != 'Standard Processing (No Debt)']
    manual_comm_count = work_df[work_df['Bottleneck_Category'] == 'Manual Communication / Approval Chasing'].shape[0]
    total_bottlenecks = bottleneck_df.shape[0]
    manual_comm_percentage = (manual_comm_count / total_bottlenecks) * 100 if total_bottlenecks > 0 else 0

    # --- THREE TABS WORKSPACE APPLICATION DISPLAY ---
    tab_dash, tab_visuals, tab_queues = st.tabs([
        "📊 Executive Insights View", 
        "🔍 Visual Evidence Analytics", 
        "🛡️ Compliance Guardrail Ingestion Logs"
    ])
    
    # --- TAB 1: EXECUTIVE INSIGHTS VIEW ---
    with tab_dash:
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="label-text">⚠️ Capital Leakage Exposed</div>
                <div class="value-text-red">${total_leakage:,.0f}</div>
                <div style='font-size:12px; color:#ef4444; margin-top:5px;'>{risk_df.shape[0]} high-risk duplicate entries isolated</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="label-text">⏳ Manual Processing Friction</div>
                <div class="value-text-amber">{manual_comm_percentage:.0f}%</div>
                <div style='font-size:12px; color:#f59e0b; margin-top:5px;'>Chasing internal stakeholders out-of-system</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col3:
            st.markdown(f"""
            <div class="metric-box-rejection" style="border-left: 5px solid #10b981;">
                <div class="label-text">🛑 Ingestion Rejection Rate</div>
                <div class="value-text-emerald">{rejection_percentage:.0f}%</div>
                <div style='font-size:12px; color:#10b981; margin-top:5px;'>Rows routed automatically to Rejection Queue</div>
            </div>
            """, unsafe_allow_html=True)
            
        # The Verdict Warning Banner matching your slides
        st.markdown(f"""
        <div class="verdict-banner">
            ⚠️ <strong>The Verdict:</strong> Deploying enterprise AI before utilizing this automated auditor engine would 
            result in a staggering <strong>{rejection_percentage:.0f}% transaction failure rate</strong> — the data pipeline is currently 
            unstable and unhygienic for unguided AI agents.
        </div>
        """, unsafe_allow_html=True)
        
        # High-level system overview text block
        st.info("💡 **Operational Recommendation Summary:** Deploy immediate database constraints on Layer 1 to block the duplicate leakage, and implement automated workflow triggers on Layer 2 to recover the lost cycle hours spent chasing approvals over messaging networks.")

    # --- TAB 2: VISUAL EVIDENCE ANALYTICS ---
    with tab_visuals:
        st.markdown("<br>", unsafe_allow_html=True)
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.markdown("<h3 style='font-size:18px; color:#38bdf8;'>Financial Exposure by High-Risk Vendor</h3>", unsafe_allow_html=True)
            vendor_risk = risk_df.groupby('Supplier_Name')['Invoice_Amount'].sum().reset_index()
            vendor_risk = vendor_risk.sort_values(by='Invoice_Amount', ascending=True)
            
            fig_vendor = px.bar(
                vendor_risk, 
                x='Invoice_Amount', 
                y='Supplier_Name', 
                orientation='h',
                labels={'Invoice_Amount': 'Leaked Value ($)', 'Supplier_Name': 'Vendor Vendor'},
                color_discrete_sequence=['#3b82f6']
            )
            fig_vendor.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#9ca3af',
                margin=dict(l=10, r=10, t=10, b=10), 
                height=380
            )
            fig_vendor.update_xaxes(showgrid=True, gridcolor='#1e293b')
            st.plotly_chart(fig_vendor, use_container_width=True)
            
        with chart_col2:
            st.markdown("<h3 style='font-size:18px; color:#38bdf8;'>Process Friction Share (Root-Cause Breakdown)</h3>", unsafe_allow_html=True)
            bottleneck_counts = work_df['Bottleneck_Category'].value_counts().reset_index()
            bottleneck_counts.columns = ['Category', 'Count']
            bottleneck_counts = bottleneck_counts[bottleneck_counts['Category'] != 'Standard Processing (No Debt)']
            
            # Re-designed as a premium donut graph for optimal slide matching
            fig_process = px.pie(
                bottleneck_counts, 
                values='Count', 
                names='Category', 
                hole=0.4,
                color_discrete_sequence=['#f59e0b', '#ef4444', '#3b82f6', '#8b5cf6']
            )
            fig_process.update_traces(
                textposition='inside',
                textinfo='percent',
                insidetextorientation='horizontal',
                hovertemplate="<b>%{label}</b><br>Count:%{value}<br>Share:%{percent}<extra></extra>"
            )
            fig_process.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#9ca3af',
                margin=dict(l=10, r=10, t=10, b=10), 
                height=320,
                showlegend=False
            )
            st.plotly_chart(fig_process, use_container_width=True)
            st.markdown("""
            <div style="font-size: 13px; color: #9ca3af; padding-left: 20px; line-height: 1.8;">
                <span style="color:#f59e0b; font-weight:bold;">■</span> Other Process Friction <br>
                <span style="color:#ef4444; font-weight:bold;">■</span> Manual Communication / Approval Chasing <br>
                <span style="color:#3b82f6; font-weight:bold;">■</span> Hierarchical Approval Delays <br>
                <span style="color:#8b5cf6; font-weight:bold;">■</span> System / OCR Conversion Errors <br>
                <span style="color:#ec4899; font-weight:bold;">■</span> Compliance Gaps / Missing Documentation
            </div>
            """, unsafe_allow_html=True)

    # --- TAB 3: COMPLIANCE GUARDRAIL INGESTION LOGS ---
    with tab_queues:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<p style='color:#9ca3af;'>The system dynamically monitors and gates incoming schemas before it reaches the AI Ingestion Matrix layer.</p>", unsafe_allow_html=True)
        
        tab_clean, tab_reject = st.tabs(["🔒 Layer 1 Clean State (Validated Data)", "🚫 Rejection Queue (Halted by System Guardrails)"])
        
        with tab_clean:
            st.success(f"Verified {work_df[~critical_missing].shape[0]} Rows optimized with uniform ISO schemas and verified metadata.")
            st.dataframe(work_df[~critical_missing][['Invoice_ID', 'Supplier_Name', 'Invoice_Date_Clean', 'Invoice_Amount', 'Tax_Code']].head(50))
            
        with tab_reject:
            st.error(f"Isolated {rejection_count} Rows missing critical structural tags (Supplier ID / Tax Code). Interception Active.")
            st.dataframe(work_df[critical_missing][['Invoice_ID', 'Supplier_Name', 'Invoice_Date', 'Invoice_Amount', 'Internal_Processing_Notes']])

else:
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.info("💡 **Diagnostic Engine Awaiting Ingestion Matrix:** Drop your enterprise Accounts Payable operational log (CSV) into the left sidebar interface to trigger the text-mining filters and audit system risk profiles.")