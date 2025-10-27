import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

# Page Configuration
st.set_page_config(
    page_title="MindCare Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        background: #ffffff;
    }
    .stApp {
        background: #f8f9fa;
    }
    h1 {
        color: #1a202c;
        font-family: 'Helvetica Neue', sans-serif;
        font-weight: 700;
        text-align: center;
        padding: 20px;
        font-size: 3.5em;
        margin-bottom: 30px;
    }
    h2 {
        color: #2d3748;
        font-weight: 600;
        border-left: 5px solid #2563eb;
        padding-left: 15px;
        margin-top: 30px;
    }
    h3 {
        color: #2d3748;
        font-weight: 600;
    }
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin: 10px;
    }
    .stMetric {
        background: #2563eb;
        padding: 20px;
        border-radius: 10px;
        color: white;
    }
    .sidebar .sidebar-content {
        background: #1e293b;
    }
    </style>
""", unsafe_allow_html=True)

# Header with emoji
st.markdown("<h1>🧠 MindCare Analytics Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #64748b; font-size: 1.2em; margin-top: -20px;'>AI-Powered Mental Health System Intelligence</p>", unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("## 📊 Data Input")
st.sidebar.markdown("---")
file_path = st.sidebar.file_uploader("📁 Upload Your Dataset", type=["csv"], help="Upload CSV file with semicolon delimiter")

if file_path is not None:
    df = pd.read_csv(file_path, delimiter=';')
    
    # Data Cleaning
    df['ai_response_time_ms'] = pd.to_numeric(df['ai_response_time_ms'], errors='coerce')
    df['user_satisfaction_score'] = pd.to_numeric(df['user_satisfaction_score'], errors='coerce')
    df['session_length_min'] = pd.to_numeric(df['session_length_min'], errors='coerce')
    df['ai_accuracy'] = pd.to_numeric(df['ai_accuracy'], errors='coerce')
    df['counselor_queue_length'] = pd.to_numeric(df['counselor_queue_length'], errors='coerce')
    df['counselors_on_shift'] = pd.to_numeric(df['counselors_on_shift'], errors='coerce')
    
    # Drop rows with missing values in critical columns
    df = df.dropna(subset=['ai_response_time_ms', 'user_satisfaction_score'])
    df.drop_duplicates(inplace=True)
    
    # Sidebar Filters
    st.sidebar.markdown("## 🎛️ Filters")
    st.sidebar.markdown("---")
    
    # Key Metrics Section
    st.markdown("## 📈 Key Performance Indicators")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_response = df['ai_response_time_ms'].mean()
        st.markdown(f"""
        <div style='background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); text-align: center;'>
            <p style='color: #64748b; font-size: 0.9em; margin: 0;'>⚡ Avg Response Time</p>
            <h2 style='color: #1e293b; margin: 10px 0;'>{avg_response:.0f} ms</h2>
            <p style='color: #10b981; font-size: 0.85em; margin: 0;'>↑ {avg_response - 500:.0f} ms</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        avg_satisfaction = df['user_satisfaction_score'].mean()
        st.markdown(f"""
        <div style='background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); text-align: center;'>
            <p style='color: #64748b; font-size: 0.9em; margin: 0;'>😊 Avg Satisfaction</p>
            <h2 style='color: #1e293b; margin: 10px 0;'>{avg_satisfaction:.2f}/5</h2>
            <p style='color: {"#10b981" if avg_satisfaction > 3.5 else "#ef4444"}; font-size: 0.85em; margin: 0;'>{"↑" if avg_satisfaction > 3.5 else "↓"} {(avg_satisfaction - 3.5):.2f}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        total_sessions = len(df)
        st.markdown(f"""
        <div style='background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); text-align: center;'>
            <p style='color: #64748b; font-size: 0.9em; margin: 0;'>📝 Total Sessions</p>
            <h2 style='color: #1e293b; margin: 10px 0;'>{total_sessions:,}</h2>
            <p style='color: #10b981; font-size: 0.85em; margin: 0;'>Active</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        avg_accuracy = df['ai_accuracy'].mean()
        st.markdown(f"""
        <div style='background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); text-align: center;'>
            <p style='color: #64748b; font-size: 0.9em; margin: 0;'>🎯 AI Accuracy</p>
            <h2 style='color: #1e293b; margin: 10px 0;'>{avg_accuracy:.1%}</h2>
            <p style='color: {"#10b981" if avg_accuracy > 0.85 else "#ef4444"}; font-size: 0.85em; margin: 0;'>{"↑" if avg_accuracy > 0.85 else "↓"} {(avg_accuracy - 0.85):.1%}</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Dataset Preview
    with st.expander("📋 View Dataset Preview", expanded=False):
        st.dataframe(df.head(10), use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"📊 Total Rows: {len(df)}")
            st.info(f"📊 Total Columns: {len(df.columns)}")
        with col2:
            missing = df.isnull().sum().sum()
            duplicates = df.duplicated().sum()
            st.warning(f"⚠️ Missing Values: {missing}")
            st.warning(f"⚠️ Duplicates: {duplicates}")
    
    # Main Visualizations
    st.markdown("## 📊 Data Visualizations")
    
    # Row 1: Response Time and Satisfaction Distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### ⚡ Distribusi Waktu Respons AI")
        fig = px.histogram(
            df, 
            x='ai_response_time_ms',
            nbins=30,
            color_discrete_sequence=['#2563eb'],
            labels={'ai_response_time_ms': 'Waktu Respons (ms)', 'count': 'Jumlah'},
            template='plotly_white'
        )
        fig.update_traces(marker=dict(line=dict(color='#1e40af', width=1.5)))
        fig.update_layout(
            showlegend=False,
            height=400,
            margin=dict(l=20, r=20, t=40, b=20),
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e293b'),
            xaxis=dict(
                showgrid=True,
                gridwidth=1,
                gridcolor='#e2e8f0',
                showline=True,
                linewidth=2,
                linecolor='#1e293b',
                title_font=dict(size=13, color='#1e293b')
            ),
            yaxis=dict(
                showgrid=True,
                gridwidth=1,
                gridcolor='#e2e8f0',
                showline=True,
                linewidth=2,
                linecolor='#1e293b',
                title_font=dict(size=13, color='#1e293b')
            )
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 😊 Distribusi Skor Kepuasan Pengguna")
        fig = px.histogram(
            df,
            x='user_satisfaction_score',
            nbins=20,
            color_discrete_sequence=['#10b981'],
            labels={'user_satisfaction_score': 'Skor Kepuasan', 'count': 'Jumlah'},
            template='plotly_white'
        )
        fig.update_traces(marker=dict(line=dict(color='#059669', width=1.5)))
        fig.update_layout(
            showlegend=False,
            height=400,
            margin=dict(l=20, r=20, t=40, b=20),
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e293b'),
            xaxis=dict(
                showgrid=True,
                gridwidth=1,
                gridcolor='#e2e8f0',
                showline=True,
                linewidth=2,
                linecolor='#1e293b',
                title_font=dict(size=13, color='#1e293b')
            ),
            yaxis=dict(
                showgrid=True,
                gridwidth=1,
                gridcolor='#e2e8f0',
                showline=True,
                linewidth=2,
                linecolor='#1e293b',
                title_font=dict(size=13, color='#1e293b')
            )
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Row 2: Scatter Plots
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🔄 Hubungan Waktu Respons dengan Kepuasan")
        fig = px.scatter(
            df,
            x='ai_response_time_ms',
            y='user_satisfaction_score',
            color='user_satisfaction_score',
            size='session_length_min',
            color_continuous_scale='Viridis',
            labels={
                'ai_response_time_ms': 'Waktu Respons (ms)',
                'user_satisfaction_score': 'Skor Kepuasan',
                'session_length_min': 'Durasi Sesi (menit)'
            },
            template='plotly_white'
        )
        fig.update_traces(marker=dict(line=dict(color='#1e293b', width=0.5)))
        fig.update_layout(
            height=400,
            margin=dict(l=20, r=20, t=40, b=20),
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e293b'),
            xaxis=dict(
                showgrid=True,
                gridwidth=1,
                gridcolor='#e2e8f0',
                showline=True,
                linewidth=2,
                linecolor='#1e293b',
                title_font=dict(size=13, color='#1e293b')
            ),
            yaxis=dict(
                showgrid=True,
                gridwidth=1,
                gridcolor='#e2e8f0',
                showline=True,
                linewidth=2,
                linecolor='#1e293b',
                title_font=dict(size=13, color='#1e293b')
            )
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📋 Hubungan Panjang Antrian dengan Kepuasan")
        fig = px.scatter(
            df,
            x='counselor_queue_length',
            y='user_satisfaction_score',
            color='counselor_available',
            size='session_length_min',
            color_discrete_sequence=['#ef4444', '#10b981'],
            labels={
                'counselor_queue_length': 'Panjang Antrian',
                'user_satisfaction_score': 'Skor Kepuasan',
                'counselor_available': 'Konselor Tersedia',
                'session_length_min': 'Durasi Sesi (menit)'
            },
            template='plotly_white'
        )
        fig.update_traces(marker=dict(line=dict(color='#1e293b', width=0.5)))
        fig.update_layout(
            height=400,
            margin=dict(l=20, r=20, t=40, b=20),
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e293b'),
            xaxis=dict(
                showgrid=True,
                gridwidth=1,
                gridcolor='#e2e8f0',
                showline=True,
                linewidth=2,
                linecolor='#1e293b',
                title_font=dict(size=13, color='#1e293b')
            ),
            yaxis=dict(
                showgrid=True,
                gridwidth=1,
                gridcolor='#e2e8f0',
                showline=True,
                linewidth=2,
                linecolor='#1e293b',
                title_font=dict(size=13, color='#1e293b')
            ),
            legend=dict(
                bgcolor='white',
                bordercolor='#1e293b',
                borderwidth=1
            )
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Row 3: Box Plot and Correlation
    col1, col2 = st.columns([1, 1.5])
    
    with col1:
        st.markdown("### 👨‍⚕️ Kepuasan Berdasarkan Ketersediaan Konselor")
        fig = px.box(
            df,
            x='counselor_available',
            y='user_satisfaction_score',
            color='counselor_available',
            color_discrete_sequence=['#ef4444', '#10b981'],
            labels={
                'counselor_available': 'Konselor Tersedia',
                'user_satisfaction_score': 'Skor Kepuasan'
            },
            template='plotly_white'
        )
        fig.update_traces(marker=dict(line=dict(color='#1e293b', width=1.5)))
        fig.update_layout(
            showlegend=False,
            height=450,
            margin=dict(l=20, r=20, t=40, b=20),
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e293b'),
            xaxis=dict(
                showgrid=False,
                showline=True,
                linewidth=2,
                linecolor='#1e293b',
                title_font=dict(size=13, color='#1e293b')
            ),
            yaxis=dict(
                showgrid=True,
                gridwidth=1,
                gridcolor='#e2e8f0',
                showline=True,
                linewidth=2,
                linecolor='#1e293b',
                title_font=dict(size=13, color='#1e293b')
            )
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 🔥 Matriks Korelasi Antar Fitur")
        correlation_matrix = df[[
            'ai_response_time_ms', 
            'session_length_min', 
            'ai_accuracy',
            'counselors_on_shift', 
            'counselor_queue_length',
            'user_satisfaction_score'
        ]].corr()
        
        # Rename for better readability
        correlation_matrix.index = ['Waktu Respons', 'Durasi Sesi', 'Akurasi AI', 
                                    'Konselor Shift', 'Panjang Antrian', 'Kepuasan']
        correlation_matrix.columns = ['Waktu Respons', 'Durasi Sesi', 'Akurasi AI', 
                                      'Konselor Shift', 'Panjang Antrian', 'Kepuasan']
        
        fig = px.imshow(
            correlation_matrix,
            text_auto='.2f',
            color_continuous_scale='RdBu_r',
            aspect='auto',
            labels=dict(color="Korelasi"),
            template='plotly_white',
            zmin=-1,
            zmax=1
        )
        fig.update_traces(
            textfont=dict(size=11, color='#1e293b', family='Arial Black')
        )
        fig.update_layout(
            height=450,
            margin=dict(l=20, r=20, t=40, b=20),
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=11, color='#1e293b'),
            xaxis=dict(
                showgrid=False,
                showline=True,
                linewidth=2,
                linecolor='#1e293b',
                side='bottom'
            ),
            yaxis=dict(
                showgrid=False,
                showline=True,
                linewidth=2,
                linecolor='#1e293b'
            )
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Insights Section
    st.markdown("---")
    st.markdown("## 💡 Insight & Rekomendasi Sistem")
    
    col1, col2, col3 = st.columns(3)
    
    # Calculate metrics for insights
    correlation_response_satisfaction = df[['ai_response_time_ms', 'user_satisfaction_score']].corr().iloc[0,1]
    avg_queue_length = df['counselor_queue_length'].mean()
    current_accuracy = df['ai_accuracy'].mean()
    
    with col1:
        st.markdown(f"""
        <div style='background: linear-gradient(135deg, #2563eb 0%, #1e40af 100%); 
                    padding: 30px; border-radius: 15px; color: white; box-shadow: 0 4px 12px rgba(37,99,235,0.3);
                    border: 1px solid rgba(255,255,255,0.1);'>
            <div style='display: flex; align-items: center; margin-bottom: 15px;'>
                <span style='font-size: 2em; margin-right: 10px;'>⚡</span>
                <h3 style='color: white; margin: 0; font-size: 1.3em;'>Kecepatan Respons Sistem</h3>
            </div>
            <p style='line-height: 1.6; margin-bottom: 15px; font-size: 0.95em;'>
                Semakin lama AI merespons, pengguna cenderung merasa kurang puas. 
                Data menunjukkan hubungan sebesar <strong>{correlation_response_satisfaction:.2f}</strong> antara waktu respons dan kepuasan.
            </p>
            <div style='background: rgba(255,255,255,0.2); padding: 15px; border-radius: 10px; margin-top: 15px;'>
                <p style='margin: 0; font-weight: 600;'>💡 Saran Perbaikan:</p>
                <p style='margin: 5px 0 0 0; font-size: 0.9em;'>
                    Percepat respons AI dengan upgrade server atau perbaiki kode program. Target: kurangi waktu tunggu hingga 30%.
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div style='background: linear-gradient(135deg, #10b981 0%, #059669 100%); 
                    padding: 30px; border-radius: 15px; color: white; box-shadow: 0 4px 12px rgba(16,185,129,0.3);
                    border: 1px solid rgba(255,255,255,0.1);'>
            <div style='display: flex; align-items: center; margin-bottom: 15px;'>
                <span style='font-size: 2em; margin-right: 10px;'>📋</span>
                <h3 style='color: white; margin: 0; font-size: 1.3em;'>Antrian Konselor</h3>
            </div>
            <p style='line-height: 1.6; margin-bottom: 15px; font-size: 0.95em;'>
                Rata-rata antrian saat ini: <strong>{avg_queue_length:.1f} orang</strong>. 
                Semakin panjang antrian, semakin rendah kepuasan pengguna karena harus menunggu lama.
            </p>
            <div style='background: rgba(255,255,255,0.2); padding: 15px; border-radius: 10px; margin-top: 15px;'>
                <p style='margin: 0; font-weight: 600;'>💡 Saran Perbaikan:</p>
                <p style='margin: 5px 0 0 0; font-size: 0.9em;'>
                    Tambah jumlah konselor di jam-jam ramai atau atur jadwal shift yang lebih fleksibel agar antrian tidak menumpuk.
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div style='background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); 
                    padding: 30px; border-radius: 15px; color: white; box-shadow: 0 4px 12px rgba(245,158,11,0.3);
                    border: 1px solid rgba(255,255,255,0.1);'>
            <div style='display: flex; align-items: center; margin-bottom: 15px;'>
                <span style='font-size: 2em; margin-right: 10px;'>🎯</span>
                <h3 style='color: white; margin: 0; font-size: 1.3em;'>Ketepatan AI</h3>
            </div>
            <p style='line-height: 1.6; margin-bottom: 15px; font-size: 0.95em;'>
                Akurasi AI saat ini: <strong>{current_accuracy:.1%}</strong><br>
                Idealnya harus mencapai <strong>95%</strong> agar jawaban AI benar-benar membantu pengguna.
            </p>
            <div style='background: rgba(255,255,255,0.2); padding: 15px; border-radius: 10px; margin-top: 15px;'>
                <p style='margin: 0; font-weight: 600;'>💡 Saran Perbaikan:</p>
                <p style='margin: 5px 0 0 0; font-size: 0.9em;'>
                    Latih AI dengan lebih banyak data nyata dan perbarui sistemnya secara rutin agar lebih pintar menjawab.
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("<p style='text-align: center; color: #64748b;'>DENINA NASTITI PUTRI AMANI © 2025</p>", unsafe_allow_html=True)

else:
    # Welcome Screen
    st.markdown("""
    <div style='text-align: center; padding: 50px;'>
        <h2 style='color: #2563eb;'>👋 Welcome to MindCare Analytics!</h2>
        <p style='font-size: 1.2em; color: #64748b;'>
            Upload your mental health system dataset to unlock powerful insights and visualizations.
        </p>
        <p style='font-size: 1em; color: #94a3b8; margin-top: 20px;'>
            📁 Click on the sidebar to upload your CSV file (semicolon-delimited)
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature Highlights
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div style='background: white; padding: 30px; border-radius: 15px; 
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center;'>
            <h3 style='color: #2563eb;'>📊 Real-time Analytics</h3>
            <p style='color: #64748b;'>Monitor KPIs and system performance in real-time</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: white; padding: 30px; border-radius: 15px; 
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center;'>
            <h3 style='color: #10b981;'>🎨 Beautiful Visuals</h3>
            <p style='color: #64748b;'>Interactive charts powered by Plotly</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style='background: white; padding: 30px; border-radius: 15px; 
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center;'>
            <h3 style='color: #f59e0b;'>💡 Smart Insights</h3>
            <p style='color: #64748b;'>AI-powered recommendations for optimization</p>
        </div>
        """, unsafe_allow_html=True)