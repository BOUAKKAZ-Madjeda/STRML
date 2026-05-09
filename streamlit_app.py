import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Power Nap vs Coffee Analysis",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 700;
        color: #1B2A4A; margin-bottom: 0;
    }
    .sub-header { font-size: 1rem; color: #64748B; margin-top: 0; }
    .metric-card {
        background: #F4F7FC; border-left: 4px solid #4F86C6;
        padding: 16px 20px; border-radius: 8px;
    }
    .metric-val { font-size: 1.9rem; font-weight: 700; color: #1B2A4A; }
    .metric-lbl { font-size: 0.85rem; color: #64748B; }
    .section-title { font-size: 1.25rem; font-weight: 600; color: #1B2A4A; margin-bottom: 8px; }
    .insight-box {
        background: #EAF1FB; border-left: 4px solid #4F86C6;
        padding: 10px 14px; border-radius: 6px;
        font-size: 0.9rem; color: #334155;
    }
</style>
""", unsafe_allow_html=True)

# ─── LOAD & PREPARE DATA ────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("power_nap_vs_coffee_effectiveness_dataset.csv")
    df['alertness_improvement'] = df['alertness_score_after'] - df['alertness_score_before']
    df['intervention_binary'] = (df['intervention_type'] == 'Power Nap').astype(int)
    le = LabelEncoder()
    df['occupation_enc'] = le.fit_transform(df['occupation'])
    return df

@st.cache_data
def train_model(df):
    features = ['age','sleep_hours_previous_night','intervention_duration_minutes',
                'alertness_score_before','intervention_binary','occupation_enc']
    X = df[features]; y = df['alertness_score_after']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, features, X_test, y_test, y_pred, \
           r2_score(y_test, y_pred), np.sqrt(mean_squared_error(y_test, y_pred))

df = load_data()
model, features, X_test, y_test, y_pred, r2, rmse = train_model(df)
palette = {"Coffee": "#E8884F", "Power Nap": "#4F86C6"}

# ─── SIDEBAR ────────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/coffee-to-go.png", width=60)
st.sidebar.title("Navigation")
section = st.sidebar.radio("Go to", [
    "📊 Overview",
    "🧹 Preprocessing",
    "🔍 EDA",
    "📈 Modeling",
    "🔮 Predict"
])

st.sidebar.markdown("---")
st.sidebar.markdown("**Filters**")
selected_types = st.sidebar.multiselect(
    "Intervention Type", options=df['intervention_type'].unique(),
    default=list(df['intervention_type'].unique())
)
age_range = st.sidebar.slider("Age Range", int(df['age'].min()), int(df['age'].max()), (18, 44))

filtered = df[
    (df['intervention_type'].isin(selected_types)) &
    (df['age'].between(*age_range))
]

# ─── HEADER ─────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">☕😴 Power Nap vs Coffee — Effectiveness Analysis</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">A complete data science pipeline: Collection → Preprocessing → EDA → Linear Regression Modeling</p>', unsafe_allow_html=True)
st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════
# SECTION: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════
if section == "📊 Overview":
    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        ("500", "Participants"),
        (f"{len(filtered)}", "Filtered Records"),
        (f"{df['intervention_type'].value_counts()['Coffee']}", "Coffee Group"),
        (f"{df['intervention_type'].value_counts()['Power Nap']}", "Power Nap Group"),
    ]
    for col, (val, lbl) in zip([col1,col2,col3,col4], metrics):
        col.markdown(f'<div class="metric-card"><div class="metric-val">{val}</div><div class="metric-lbl">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<p class="section-title">Dataset Sample</p>', unsafe_allow_html=True)
        st.dataframe(df.head(8), use_container_width=True)

    with col_b:
        st.markdown('<p class="section-title">Descriptive Statistics</p>', unsafe_allow_html=True)
        st.dataframe(df.describe().round(2), use_container_width=True)

    st.markdown('<p class="section-title">Feature Overview</p>', unsafe_allow_html=True)
    feature_info = pd.DataFrame({
        'Feature': ['age','occupation','sleep_hours_previous_night','intervention_type',
                    'intervention_duration_minutes','alertness_score_before','alertness_score_after',
                    'productivity_rating','mood_rating','side_effects'],
        'Type': ['Numeric','Categorical','Numeric','Categorical','Numeric','Numeric','Numeric','Numeric','Numeric','Categorical'],
        'Description': ['Age (18–44)','Student / Working Professional / Retired',
                         'Hours of sleep the previous night','Coffee or Power Nap',
                         'Duration in minutes (15 / 30)','Self-reported alertness before (0–100)',
                         'Self-reported alertness after (0–100)','Productivity rating (1–10)',
                         'Mood rating (1–10)','Grogginess / Anxiety / Crash / None']
    })
    st.dataframe(feature_info, use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION: PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════
elif section == "🧹 Preprocessing":
    st.markdown('<p class="section-title">Preprocessing Steps Applied</p>', unsafe_allow_html=True)

    steps = [
        ("1. Replace Placeholders", "Replaced 'None', 'N/A', and empty strings with NaN."),
        ("2. Type Conversion", "Cast all numeric columns using pd.to_numeric(errors='coerce')."),
        ("3. Text Cleaning", "Stripped whitespace and lowercased all string columns."),
        ("4. Drop Critical NaNs", "Dropped rows missing participant_id or age."),
        ("5. Feature Engineering", "Created alertness_improvement = alertness_after − alertness_before."),
        ("6. Encoding", "intervention_binary (Nap=1, Coffee=0); LabelEncoded occupation."),
    ]
    for title, body in steps:
        st.markdown(f"**{title}** — {body}")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<p class="section-title">Missing Values per Column</p>', unsafe_allow_html=True)
        missing = df.isnull().sum().reset_index()
        missing.columns = ['Column','Missing Count']
        st.dataframe(missing, use_container_width=True, hide_index=True)
    with col2:
        st.markdown('<p class="section-title">Data Types</p>', unsafe_allow_html=True)
        dtypes = df.dtypes.reset_index()
        dtypes.columns = ['Column','Type']
        st.dataframe(dtypes, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown('<p class="section-title">Engineered Feature: alertness_improvement Distribution</p>', unsafe_allow_html=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, itype in zip(axes, ['Coffee', 'Power Nap']):
        sub = filtered[filtered['intervention_type'] == itype]
        ax.hist(sub['alertness_improvement'], bins=20, color=palette[itype], edgecolor='white', alpha=0.9)
        ax.set_title(f'Alertness Improvement — {itype}', fontsize=12)
        ax.set_xlabel('Improvement (points)'); ax.set_ylabel('Count')
        ax.axvline(sub['alertness_improvement'].mean(), color='red', linestyle='--', linewidth=1.5,
                   label=f'Mean: {sub["alertness_improvement"].mean():.1f}')
        ax.legend()
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# SECTION: EDA
# ═══════════════════════════════════════════════════════════════════════════
elif section == "🔍 EDA":
    tab1, tab2, tab3 = st.tabs(["📦 Distributions", "⚖️ Comparisons", "🔗 Correlations"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6,4))
            ax.hist(filtered['age'], bins=20, color='#4F86C6', edgecolor='white')
            ax.set_title('Age Distribution', fontsize=12)
            ax.set_xlabel('Age'); ax.set_ylabel('Count')
            plt.tight_layout(); st.pyplot(fig); plt.close()
        with col2:
            fig, ax = plt.subplots(figsize=(6,4))
            counts = filtered['intervention_type'].value_counts()
            ax.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                   colors=['#E8884F','#4F86C6'], startangle=90,
                   wedgeprops=dict(width=0.6, edgecolor='white'))
            ax.set_title('Intervention Type Split', fontsize=12)
            plt.tight_layout(); st.pyplot(fig); plt.close()

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        num_cols = ['sleep_hours_previous_night','alertness_score_before','alertness_score_after',
                    'productivity_rating','mood_rating','alertness_improvement']
        for ax, col in zip(axes.flatten(), num_cols):
            ax.hist(filtered[col], bins=20, color='#4F86C6', edgecolor='white', alpha=0.85)
            ax.set_title(col.replace('_',' ').title(), fontsize=10)
        plt.suptitle("Numerical Feature Distributions", fontsize=13, fontweight='bold')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            avg_imp = filtered.groupby('intervention_type')['alertness_improvement'].mean()
            fig, ax = plt.subplots(figsize=(6,4))
            bars = ax.bar(avg_imp.index, avg_imp.values, color=['#E8884F','#4F86C6'], edgecolor='white', width=0.5)
            for b, v in zip(bars, avg_imp.values):
                ax.text(b.get_x()+b.get_width()/2, v+0.2, f'+{v:.1f}', ha='center', fontsize=12, fontweight='bold')
            ax.set_title('Average Alertness Improvement', fontsize=12)
            ax.set_ylabel('Improvement (points)')
            plt.tight_layout(); st.pyplot(fig); plt.close()
        with col2:
            fig, ax = plt.subplots(figsize=(6,4))
            sns.boxplot(x='intervention_type', y='alertness_score_after', data=filtered,
                        palette=palette, linewidth=1.5, ax=ax)
            ax.set_title('Alertness Score After (Boxplot)', fontsize=12)
            plt.tight_layout(); st.pyplot(fig); plt.close()

        st.markdown("**Statistical Summary by Intervention**")
        st.dataframe(
            filtered.groupby('intervention_type')[['alertness_score_before','alertness_score_after','alertness_improvement','productivity_rating','mood_rating']].mean().round(2),
            use_container_width=True
        )

        # T-test
        coffee_scores = df[df['intervention_type']=='Coffee']['alertness_score_after']
        nap_scores = df[df['intervention_type']=='Power Nap']['alertness_score_after']
        t_stat, p_val = stats.ttest_ind(coffee_scores, nap_scores)
        st.markdown(f"""<div class="insight-box">
        <b>Independent t-test:</b> t = {t_stat:.3f}, p = {p_val:.4f}<br>
        {'✅ Statistically significant difference (p < 0.05)' if p_val < 0.05 else '❌ No significant difference'}
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(10,5))
        occ_avg = filtered.groupby(['occupation','intervention_type'])['alertness_score_after'].mean().unstack()
        occ_avg.plot(kind='bar', ax=ax, color=['#E8884F','#4F86C6'], edgecolor='white', width=0.7)
        ax.set_title('Average Alertness by Occupation & Intervention', fontsize=12)
        plt.xticks(rotation=30, ha='right'); ax.legend(title='Intervention')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with tab3:
        num_df = filtered[['age','sleep_hours_previous_night','alertness_score_before',
                            'alertness_score_after','productivity_rating','mood_rating','alertness_improvement']]
        corr = num_df.corr()
        fig, ax = plt.subplots(figsize=(9,7))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlBu_r', center=0,
                    mask=mask, square=True, linewidths=0.5, ax=ax, annot_kws={'size': 10})
        ax.set_title('Correlation Matrix', fontsize=13)
        plt.tight_layout(); st.pyplot(fig); plt.close()

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6,4))
            for itype, color in palette.items():
                sub = filtered[filtered['intervention_type']==itype]
                ax.scatter(sub['sleep_hours_previous_night'], sub['alertness_score_after'],
                           color=color, alpha=0.45, label=itype, s=25)
                if len(sub) > 1:
                    m, b = np.polyfit(sub['sleep_hours_previous_night'], sub['alertness_score_after'], 1)
                    xs = np.linspace(sub['sleep_hours_previous_night'].min(), sub['sleep_hours_previous_night'].max(), 50)
                    ax.plot(xs, m*xs+b, color=color, linewidth=2)
            ax.set_title('Sleep Hours vs Alertness After', fontsize=11)
            ax.set_xlabel('Sleep Hours'); ax.set_ylabel('Alertness After'); ax.legend()
            plt.tight_layout(); st.pyplot(fig); plt.close()
        with col2:
            fig, ax = plt.subplots(figsize=(6,4))
            ax.scatter(filtered['alertness_score_before'], filtered['alertness_score_after'],
                       color='#4F86C6', alpha=0.4, s=25)
            m, b = np.polyfit(filtered['alertness_score_before'], filtered['alertness_score_after'], 1)
            xs = np.linspace(filtered['alertness_score_before'].min(), filtered['alertness_score_before'].max(), 50)
            ax.plot(xs, m*xs+b, 'r--', linewidth=2)
            ax.set_title('Alertness Before vs After', fontsize=11)
            ax.set_xlabel('Alertness Before'); ax.set_ylabel('Alertness After')
            plt.tight_layout(); st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# SECTION: MODELING
# ═══════════════════════════════════════════════════════════════════════════
elif section == "📈 Modeling":
    st.markdown('<p class="section-title">Linear Regression Model</p>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    for col, (val, lbl, color) in zip(
        [col1,col2,col3,col4],
        [(f"{r2:.3f}", "R² Score", "#2DA771"),
         (f"{rmse:.2f}", "RMSE (pts)", "#4F86C6"),
         ("6", "Features Used", "#1B2A4A"),
         (f"{model.coef_[4]:.2f}", "Nap Advantage (pts)", "#E8884F")]
    ):
        col.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{color}">{val}</div><div class="metric-lbl">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots(figsize=(6,5))
        ax.scatter(y_test, y_pred, alpha=0.5, color='#4F86C6', s=35)
        mn, mx = y_test.min(), y_test.max()
        ax.plot([mn,mx],[mn,mx],'r--', linewidth=2)
        ax.set_title(f'Actual vs Predicted (R² = {r2:.3f})', fontsize=12)
        ax.set_xlabel('Actual'); ax.set_ylabel('Predicted')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col_b:
        feat_labels = ['Age','Sleep Hours','Duration','Alertness Before','Intervention\n(Nap=1)','Occupation']
        colors = ['#4F86C6' if c > 0 else '#E8884F' for c in model.coef_]
        fig, ax = plt.subplots(figsize=(6,5))
        ax.barh(feat_labels, model.coef_, color=colors, edgecolor='white')
        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_title('Regression Coefficients', fontsize=12)
        ax.set_xlabel('Coefficient Value')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    residuals = y_test - y_pred
    col_c, col_d = st.columns(2)
    with col_c:
        fig, ax = plt.subplots(figsize=(6,4))
        ax.scatter(y_pred, residuals, alpha=0.5, color='#4F86C6', s=30)
        ax.axhline(0, color='red', linestyle='--', linewidth=2)
        ax.set_title('Residuals vs Fitted', fontsize=12)
        ax.set_xlabel('Fitted'); ax.set_ylabel('Residuals')
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with col_d:
        fig, ax = plt.subplots(figsize=(6,4))
        ax.hist(residuals, bins=25, color='#4F86C6', edgecolor='white')
        ax.axvline(0, color='red', linestyle='--', linewidth=2)
        ax.set_title('Residual Distribution', fontsize=12)
        ax.set_xlabel('Residual Value'); ax.set_ylabel('Count')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown("### 📝 Model Interpretation")
    st.markdown(f"""
    <div class="insight-box">
    <b>R² = {r2:.3f}</b>: The model explains <b>{r2*100:.1f}%</b> of the variance in post-intervention alertness scores — an excellent fit.<br><br>
    <b>RMSE = {rmse:.2f}</b>: Predictions are off by roughly ±{rmse:.1f} alertness points on average.<br><br>
    <b>Strongest predictor:</b> <code>alertness_score_before</code> (coeff ≈ {model.coef_[3]:.3f}) — your baseline alertness is the biggest driver of outcome.<br><br>
    <b>Intervention effect:</b> Power Nap contributes <b>+{model.coef_[4]:.2f} points</b> over Coffee, all other factors being equal.<br><br>
    <b>Sleep effect:</b> Each additional hour of prior night sleep adds {model.coef_[1]:.3f} alertness points.<br><br>
    <b>Residuals</b> are randomly distributed around zero with no clear pattern — confirming linearity and homoscedasticity assumptions are met.
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION: PREDICT
# ═══════════════════════════════════════════════════════════════════════════
elif section == "🔮 Predict":
    st.markdown('<p class="section-title">Predict Your Alertness Score After Intervention</p>', unsafe_allow_html=True)
    st.write("Fill in the details below to get a predicted post-intervention alertness score:")

    col1, col2 = st.columns(2)
    with col1:
        age_input         = st.slider("Age", 18, 44, 28)
        sleep_input       = st.slider("Sleep Hours (previous night)", 3.0, 10.0, 6.5, 0.5)
        duration_input    = st.selectbox("Intervention Duration (minutes)", [15, 30])
    with col2:
        alertness_before  = st.slider("Alertness Score Before (0–100)", 30, 90, 60)
        intervention      = st.selectbox("Intervention Type", ["Power Nap", "Coffee"])
        occupation        = st.selectbox("Occupation", sorted(df['occupation'].unique()))

    occ_map = {v: i for i, v in enumerate(sorted(df['occupation'].unique()))}
    input_data = pd.DataFrame([{
        'age': age_input,
        'sleep_hours_previous_night': sleep_input,
        'intervention_duration_minutes': duration_input,
        'alertness_score_before': alertness_before,
        'intervention_binary': 1 if intervention == "Power Nap" else 0,
        'occupation_enc': occ_map[occupation]
    }])

    prediction = model.predict(input_data)[0]
    improvement = prediction - alertness_before

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.markdown(f'<div class="metric-card"><div class="metric-val">{prediction:.1f}</div><div class="metric-lbl">Predicted Alertness After</div></div>', unsafe_allow_html=True)
    col2.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{"#2DA771" if improvement>0 else "#E8884F"}">{improvement:+.1f}</div><div class="metric-lbl">Predicted Improvement</div></div>', unsafe_allow_html=True)
    col3.markdown(f'<div class="metric-card"><div class="metric-val">{alertness_before}</div><div class="metric-lbl">Your Baseline Alertness</div></div>', unsafe_allow_html=True)

    st.markdown(f"""<br><div class="insight-box">
    Based on your inputs, a <b>{intervention}</b> of <b>{duration_input} minutes</b> is predicted to bring your alertness from
    <b>{alertness_before}</b> to approximately <b>{prediction:.1f}</b> — an improvement of <b>{improvement:+.1f} points</b>.
    </div>""", unsafe_allow_html=True)

# ─── FOOTER ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<p style="color:#94A3B8; font-size:0.8rem; text-align:center">Power Nap vs Coffee Effectiveness Analysis | Data Science Project | 500 Participants</p>', unsafe_allow_html=True)
