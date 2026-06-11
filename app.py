import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="European Bank Churn Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stSidebar"] { background-color: #0f2744; }
    [data-testid="stSidebar"] * { color: #ffffff !important; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stMultiSelect label,
    [data-testid="stSidebar"] .stSlider label { color: #a8c4e0 !important; font-size: 0.8rem !important; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #ffffff !important; }
    [data-testid="stSidebar"] .stMarkdown p { color: #a8c4e0 !important; font-size: 0.82rem !important; }
    .metric-container {
        background: #ffffff;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        border: 1px solid #e8eef5;
        border-top: 4px solid #1a3c5e;
        text-align: center;
    }
    .metric-value { font-size: 1.9rem; font-weight: 700; color: #1a3c5e; margin: 0; }
    .metric-label { font-size: 0.78rem; color: #7a8fa6; margin: 0; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-delta-pos { font-size: 0.78rem; color: #27ae60; }
    .metric-delta-neg { font-size: 0.78rem; color: #c0392b; }
    .section-header {
        font-size: 1rem; font-weight: 600; color: #1a3c5e;
        border-left: 4px solid #1a3c5e; padding-left: 10px;
        margin: 1.2rem 0 0.8rem 0;
    }
    .chart-card {
        background: #ffffff; border-radius: 10px;
        border: 1px solid #e8eef5; padding: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 2px solid #e8eef5; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0; padding: 0.45rem 1.1rem;
        font-size: 0.85rem; font-weight: 500;
    }
    .filter-badge {
        background: #e8f4fd; color: #1a3c5e; border-radius: 20px;
        padding: 2px 10px; font-size: 0.75rem; font-weight: 500;
        display: inline-block; margin: 2px;
    }
    div[data-testid="stVerticalBlock"] > div:has(> [data-testid="stHorizontalBlock"]) {
        gap: 0.6rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Load & cache data ─────────────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    drop_cols = [c for c in ['Year','CustomerId','Surname','RowNumber'] if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)
    df['Balance_Salary_Ratio'] = df['Balance'] / (df['EstimatedSalary'] + 1)
    df['Age_Tenure_Interaction'] = df['Age'] * df['Tenure']
    df['Engagement_Product'] = df['IsActiveMember'] * df['NumOfProducts']
    df['Product_Density'] = df['NumOfProducts'] / (df['Tenure'] + 1)
    df['AgeGroup'] = pd.cut(df['Age'], bins=[18,30,40,50,60,100],
                             labels=['18–30','31–40','41–50','51–60','60+'])
    df['BalanceBand'] = pd.cut(df['Balance'],
                                bins=[-1,1,50000,100000,150000,300000],
                                labels=['Zero','0–50K','50–100K','100–150K','150K+'])
    return df

@st.cache_resource
def train_models(df):
    enc = pd.get_dummies(df.drop(columns=['AgeGroup','BalanceBand']),
                         columns=['Geography','Gender'], drop_first=False)
    X = enc.drop('Exited', axis=1)
    y = enc['Exited']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train)
    Xte_s = scaler.transform(X_test)

    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
        "Decision Tree":       (DecisionTreeClassifier(max_depth=6, random_state=42), False),
        "Random Forest":       (RandomForestClassifier(n_estimators=100, random_state=42), False),
        "Gradient Boosting":   (GradientBoostingClassifier(n_estimators=100, random_state=42), False),
        "XGBoost":             (xgb.XGBClassifier(n_estimators=100, random_state=42,
                                                   eval_metric='logloss', verbosity=0), False),
    }
    results, trained = {}, {}
    for name, (m, scaled) in models.items():
        Xtr = Xtr_s if scaled else X_train
        Xte = Xte_s if scaled else X_test
        m.fit(Xtr, y_train)
        yp  = m.predict(Xte)
        ypr = m.predict_proba(Xte)[:, 1]
        results[name] = {
            "Accuracy":  round(accuracy_score(y_test, yp)*100, 2),
            "Precision": round(precision_score(y_test, yp)*100, 2),
            "Recall":    round(recall_score(y_test, yp)*100, 2),
            "F1-Score":  round(f1_score(y_test, yp)*100, 2),
            "ROC-AUC":   round(roc_auc_score(y_test, ypr)*100, 2),
        }
        trained[name] = (m, scaled)
    return trained, results, scaler, X.columns.tolist(), X_test, Xte_s, y_test

def make_fig(h=3.8):
    fig, ax = plt.subplots(figsize=(5.5, h))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#f8fafc')
    for spine in ax.spines.values(): spine.set_color('#e0e8f0')
    ax.tick_params(colors='#4a6080', labelsize=9)
    ax.xaxis.label.set_color('#4a6080')
    ax.yaxis.label.set_color('#4a6080')
    ax.title.set_color('#1a3c5e')
    ax.grid(axis='y', color='#e0e8f0', linewidth=0.6, linestyle='--')
    ax.set_axisbelow(True)
    return fig, ax

COLORS = {'churn':'#c0392b','retain':'#1a7a4a','blue':'#1a3c5e',
          'mid':'#2980b9','light':'#85b7eb','warn':'#e67e22',
          'geo':['#1a3c5e','#c0392b','#2980b9'],
          'palette':['#1a3c5e','#2980b9','#27ae60','#c0392b','#8e44ad']}

# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🏦 Bank Churn Analytics")
    st.markdown("European Central Bank · 2025")
    st.markdown("---")

    uploaded = st.file_uploader("📂 Upload CSV dataset", type=["csv"])

    if uploaded:
        df_full = load_data(uploaded)

        st.markdown("### Filters")
        st.markdown("All charts update instantly when you change filters.")

        geo_opts = sorted(df_full['Geography'].unique())
        sel_geo = st.multiselect("🌍 Geography", geo_opts, default=geo_opts)

        gen_opts = sorted(df_full['Gender'].unique())
        sel_gen = st.multiselect("👤 Gender", gen_opts, default=gen_opts)

        age_min = int(df_full['Age'].min())
        age_max = int(df_full['Age'].max())
        sel_age = st.slider("🎂 Age range", age_min, age_max, (age_min, age_max))

        tenure_min = int(df_full['Tenure'].min())
        tenure_max = int(df_full['Tenure'].max())
        sel_tenure = st.slider("📅 Tenure (years)", tenure_min, tenure_max,
                               (tenure_min, tenure_max))

        prod_opts = sorted(df_full['NumOfProducts'].unique())
        sel_prods = st.multiselect("📦 No. of products", prod_opts, default=prod_opts)

        active_opts = {"All": [0,1], "Active only": [1], "Inactive only": [0]}
        sel_active_label = st.selectbox("✅ Member status", list(active_opts.keys()))
        sel_active = active_opts[sel_active_label]

        credit_min = int(df_full['CreditScore'].min())
        credit_max = int(df_full['CreditScore'].max())
        sel_credit = st.slider("💳 Credit score", credit_min, credit_max,
                               (credit_min, credit_max))

        st.markdown("---")

        # Apply all filters
        df = df_full[
            (df_full['Geography'].isin(sel_geo)) &
            (df_full['Gender'].isin(sel_gen)) &
            (df_full['Age'].between(*sel_age)) &
            (df_full['Tenure'].between(*sel_tenure)) &
            (df_full['NumOfProducts'].isin(sel_prods)) &
            (df_full['IsActiveMember'].isin(sel_active)) &
            (df_full['CreditScore'].between(*sel_credit))
        ].copy()

        n_filtered = len(df)
        n_total    = len(df_full)
        st.markdown(f"**Showing {n_filtered:,} of {n_total:,} customers**")
        pct_shown = n_filtered / n_total * 100
        st.progress(int(pct_shown))

        if st.button("🔄 Reset all filters"):
            st.rerun()

# ═════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("## 🏦 European Bank Customer Churn Analytics")

if not uploaded:
    st.info("👈 Upload your CSV dataset from the sidebar to begin.")
    st.stop()

if len(df) == 0:
    st.warning("No customers match your current filters. Please adjust the sidebar filters.")
    st.stop()

# Train on full dataset (cached)
trained, results, scaler, feat_cols, X_test, X_test_s, y_test = train_models(df_full)

# ── KPI row ───────────────────────────────────────────────────────────────────
total      = len(df)
churned    = int(df['Exited'].sum())
retained   = total - churned
churn_rate = churned / total * 100
avg_balance= df['Balance'].mean()
avg_age    = df['Age'].mean()
avg_credit = df['CreditScore'].mean()
active_pct = df['IsActiveMember'].mean() * 100

k1,k2,k3,k4,k5,k6 = st.columns(6)
def kpi(col, label, value, delta=None, delta_neg=False):
    delta_html = ""
    if delta:
        cls = "metric-delta-neg" if delta_neg else "metric-delta-pos"
        delta_html = f'<p class="{cls}">{delta}</p>'
    col.markdown(f"""
    <div class="metric-container">
        <p class="metric-label">{label}</p>
        <p class="metric-value">{value}</p>
        {delta_html}
    </div>""", unsafe_allow_html=True)

kpi(k1, "Total Customers", f"{total:,}")
kpi(k2, "Churned", f"{churned:,}", f"{churn_rate:.1f}% rate", delta_neg=True)
kpi(k3, "Retained", f"{retained:,}", f"{100-churn_rate:.1f}%", delta_neg=False)
kpi(k4, "Avg Balance", f"€{avg_balance:,.0f}")
kpi(k5, "Avg Age", f"{avg_age:.1f} yrs")
kpi(k6, "Active Members", f"{active_pct:.1f}%")

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs(["📊 Overview", "🔍 Deep Dive", "🤖 Model Performance",
                "🎯 Risk Calculator", "🔮 What-If Simulator"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    r1c1, r1c2, r1c3 = st.columns(3)

    with r1c1:
        st.markdown('<div class="section-header">Churn split</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        fig.patch.set_facecolor('white')
        wedges, texts, autotexts = ax.pie(
            [retained, churned],
            labels=["Retained", "Churned"],
            autopct="%1.1f%%",
            colors=[COLORS['retain'], COLORS['churn']],
            wedgeprops=dict(width=0.55, edgecolor='white', linewidth=2),
            startangle=140
        )
        for t in texts: t.set_fontsize(10); t.set_color('#1a3c5e')
        for a in autotexts: a.set_fontsize(9); a.set_color('white'); a.set_fontweight('bold')
        ax.set_title("Churn vs Retained", fontsize=11, fontweight='bold', color='#1a3c5e')
        st.pyplot(fig); plt.close()

    with r1c2:
        st.markdown('<div class="section-header">Churn by geography</div>', unsafe_allow_html=True)
        fig, ax = make_fig(3.5)
        geo = df.groupby('Geography')['Exited'].mean() * 100
        bars = ax.bar(geo.index, geo.values, color=COLORS['geo'],
                      width=0.5, edgecolor='white', linewidth=1.5)
        ax.set_ylabel("Churn rate (%)", fontsize=9)
        ax.set_title("Churn rate by country", fontsize=11, fontweight='bold')
        for bar, val in zip(bars, geo.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
                    f"{val:.1f}%", ha='center', fontsize=9, fontweight='bold', color='#1a3c5e')
        ax.set_ylim(0, geo.max()+7)
        st.pyplot(fig); plt.close()

    with r1c3:
        st.markdown('<div class="section-header">Churn by gender</div>', unsafe_allow_html=True)
        fig, ax = make_fig(3.5)
        gen = df.groupby('Gender')['Exited'].mean() * 100
        colors_gen = ['#d4537e' if g == 'Female' else '#2980b9' for g in gen.index]
        bars = ax.bar(gen.index, gen.values, color=colors_gen,
                      width=0.4, edgecolor='white', linewidth=1.5)
        ax.set_ylabel("Churn rate (%)", fontsize=9)
        ax.set_title("Churn rate by gender", fontsize=11, fontweight='bold')
        for bar, val in zip(bars, gen.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                    f"{val:.1f}%", ha='center', fontsize=10, fontweight='bold', color='#1a3c5e')
        ax.set_ylim(0, gen.max()+7)
        st.pyplot(fig); plt.close()

    r2c1, r2c2 = st.columns(2)

    with r2c1:
        st.markdown('<div class="section-header">Churn by age group</div>', unsafe_allow_html=True)
        fig, ax = make_fig(3.8)
        age_grp = df.groupby('AgeGroup', observed=True)['Exited'].mean() * 100
        clrs = ['#c0392b' if v >= 40 else ('#e67e22' if v >= 20 else '#27ae60')
                for v in age_grp.values]
        bars = ax.bar(age_grp.index.astype(str), age_grp.values,
                      color=clrs, width=0.55, edgecolor='white', linewidth=1.5)
        ax.set_ylabel("Churn rate (%)", fontsize=9)
        ax.set_title("Churn rate by age group", fontsize=11, fontweight='bold')
        for bar, val in zip(bars, age_grp.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
                    f"{val:.1f}%", ha='center', fontsize=9, fontweight='bold', color='#1a3c5e')
        ax.set_ylim(0, age_grp.max()+8)
        st.pyplot(fig); plt.close()

    with r2c2:
        st.markdown('<div class="section-header">Churn by number of products</div>', unsafe_allow_html=True)
        fig, ax = make_fig(3.8)
        prod = df.groupby('NumOfProducts')['Exited'].mean() * 100
        clrs = ['#c0392b' if v >= 50 else ('#e67e22' if v >= 20 else '#27ae60')
                for v in prod.values]
        bars = ax.bar(prod.index.astype(str), prod.values,
                      color=clrs, width=0.45, edgecolor='white', linewidth=1.5)
        ax.set_xlabel("Number of products", fontsize=9)
        ax.set_ylabel("Churn rate (%)", fontsize=9)
        ax.set_title("Churn rate by products held", fontsize=11, fontweight='bold')
        for bar, val in zip(bars, prod.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
                    f"{val:.1f}%", ha='center', fontsize=9, fontweight='bold', color='#1a3c5e')
        ax.set_ylim(0, prod.max()+10)
        st.pyplot(fig); plt.close()

    # Active vs Inactive + Balance band side by side
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        st.markdown('<div class="section-header">Active vs inactive members</div>', unsafe_allow_html=True)
        fig, ax = make_fig(3.5)
        act = df.groupby('IsActiveMember')['Exited'].mean() * 100
        labels = ['Inactive','Active']
        clrs   = [COLORS['churn'], COLORS['retain']]
        bars   = ax.bar(labels, act.values, color=clrs, width=0.4,
                        edgecolor='white', linewidth=1.5)
        ax.set_ylabel("Churn rate (%)", fontsize=9)
        ax.set_title("Active vs inactive churn", fontsize=11, fontweight='bold')
        for bar, val in zip(bars, act.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                    f"{val:.1f}%", ha='center', fontsize=11, fontweight='bold', color='#1a3c5e')
        ax.set_ylim(0, act.max()+8)
        st.pyplot(fig); plt.close()

    with r3c2:
        st.markdown('<div class="section-header">Churn by balance band</div>', unsafe_allow_html=True)
        fig, ax = make_fig(3.5)
        bal = df.groupby('BalanceBand', observed=True)['Exited'].mean() * 100
        bars = ax.bar(bal.index.astype(str), bal.values,
                      color=COLORS['mid'], width=0.55, edgecolor='white', linewidth=1.5)
        ax.set_ylabel("Churn rate (%)", fontsize=9)
        ax.set_title("Churn rate by account balance", fontsize=11, fontweight='bold')
        for bar, val in zip(bars, bal.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                    f"{val:.1f}%", ha='center', fontsize=9, fontweight='bold', color='#1a3c5e')
        ax.set_ylim(0, bal.max()+8)
        plt.xticks(rotation=20)
        st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — DEEP DIVE
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    d1, d2 = st.columns(2)
    with d1:
        st.markdown('<div class="section-header">Age distribution by churn</div>', unsafe_allow_html=True)
        fig, ax = make_fig(3.8)
        df[df['Exited']==0]['Age'].plot.hist(bins=25, alpha=0.65, color=COLORS['retain'],
                                              label='Retained', ax=ax)
        df[df['Exited']==1]['Age'].plot.hist(bins=25, alpha=0.65, color=COLORS['churn'],
                                              label='Churned', ax=ax)
        ax.set_xlabel("Age"); ax.set_ylabel("Count")
        ax.set_title("Age distribution", fontsize=11, fontweight='bold')
        ax.legend(fontsize=9)
        st.pyplot(fig); plt.close()

    with d2:
        st.markdown('<div class="section-header">Balance distribution by churn</div>', unsafe_allow_html=True)
        fig, ax = make_fig(3.8)
        df[df['Exited']==0]['Balance'].plot.hist(bins=25, alpha=0.65, color=COLORS['retain'],
                                                  label='Retained', ax=ax)
        df[df['Exited']==1]['Balance'].plot.hist(bins=25, alpha=0.65, color=COLORS['churn'],
                                                  label='Churned', ax=ax)
        ax.set_xlabel("Balance (€)"); ax.set_ylabel("Count")
        ax.set_title("Balance distribution", fontsize=11, fontweight='bold')
        ax.legend(fontsize=9)
        st.pyplot(fig); plt.close()

    d3, d4 = st.columns(2)
    with d3:
        st.markdown('<div class="section-header">Credit score distribution</div>', unsafe_allow_html=True)
        fig, ax = make_fig(3.8)
        df[df['Exited']==0]['CreditScore'].plot.hist(bins=25, alpha=0.65,
                                                      color=COLORS['retain'], label='Retained', ax=ax)
        df[df['Exited']==1]['CreditScore'].plot.hist(bins=25, alpha=0.65,
                                                      color=COLORS['churn'], label='Churned', ax=ax)
        ax.set_xlabel("Credit score"); ax.set_ylabel("Count")
        ax.set_title("Credit score distribution", fontsize=11, fontweight='bold')
        ax.legend(fontsize=9)
        st.pyplot(fig); plt.close()

    with d4:
        st.markdown('<div class="section-header">Tenure distribution</div>', unsafe_allow_html=True)
        fig, ax = make_fig(3.8)
        tenure_churn  = df[df['Exited']==1]['Tenure'].value_counts().sort_index()
        tenure_retain = df[df['Exited']==0]['Tenure'].value_counts().sort_index()
        x = sorted(df['Tenure'].unique())
        w = 0.35
        ax.bar([i-w/2 for i in x],
               [tenure_retain.get(i,0) for i in x],
               w, color=COLORS['retain'], label='Retained', edgecolor='white')
        ax.bar([i+w/2 for i in x],
               [tenure_churn.get(i,0) for i in x],
               w, color=COLORS['churn'], label='Churned', edgecolor='white')
        ax.set_xlabel("Tenure (years)"); ax.set_ylabel("Count")
        ax.set_title("Tenure distribution", fontsize=11, fontweight='bold')
        ax.legend(fontsize=9)
        st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Correlation heatmap (filtered data)</div>', unsafe_allow_html=True)
    num_cols = df.select_dtypes(include=np.number).drop(
        columns=['AgeGroup','BalanceBand'], errors='ignore').columns.tolist()
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor('white')
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="RdYlBu_r",
                center=0, ax=ax, linewidths=0.4, square=True,
                cbar_kws={"shrink": 0.75}, annot_kws={"size": 8})
    ax.set_title("Feature correlation matrix", fontsize=12, fontweight='bold', color='#1a3c5e')
    plt.xticks(rotation=35, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # Salary vs Balance scatter
    st.markdown('<div class="section-header">Salary vs balance — churn pattern</div>', unsafe_allow_html=True)
    sample = df.sample(min(1000, len(df)), random_state=42)
    fig, ax = make_fig(4)
    scatter_colors = [COLORS['churn'] if e else COLORS['retain'] for e in sample['Exited']]
    ax.scatter(sample['EstimatedSalary'], sample['Balance'],
               c=scatter_colors, alpha=0.45, s=18, edgecolors='none')
    ax.set_xlabel("Estimated salary (€)"); ax.set_ylabel("Account balance (€)")
    ax.set_title("Salary vs balance (sample of 1,000)", fontsize=11, fontweight='bold')
    legend_items = [mpatches.Patch(color=COLORS['churn'], label='Churned'),
                    mpatches.Patch(color=COLORS['retain'], label='Retained')]
    ax.legend(handles=legend_items, fontsize=9)
    st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown('<div class="section-header">Model comparison (trained on full dataset)</div>',
                unsafe_allow_html=True)
    metrics_df = pd.DataFrame(results).T.reset_index().rename(columns={'index':'Model'})
    st.dataframe(
        metrics_df.style.highlight_max(subset=['Accuracy','Precision','Recall','F1-Score','ROC-AUC'],
                                        color='#d4edda').format(
            {c: "{:.2f}%" for c in ['Accuracy','Precision','Recall','F1-Score','ROC-AUC']}),
        use_container_width=True, hide_index=True
    )
    best_name = max(results, key=lambda k: results[k]['ROC-AUC'])
    st.success(f"🏆 Best model: **{best_name}** — ROC-AUC: {results[best_name]['ROC-AUC']}%  |  "
               f"F1-Score: {results[best_name]['F1-Score']}%")

    m1, m2 = st.columns(2)
    with m1:
        st.markdown('<div class="section-header">ROC curves — all models</div>', unsafe_allow_html=True)
        fig, ax = make_fig(4.5)
        for (name, (m, scaled)), color in zip(trained.items(), COLORS['palette']):
            Xte = X_test_s if scaled else X_test
            ypr = m.predict_proba(Xte)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, ypr)
            auc = roc_auc_score(y_test, ypr)
            ax.plot(fpr, tpr, label=f"{name} ({auc:.2f})", color=color, lw=2)
        ax.plot([0,1],[0,1],'k--', lw=1, alpha=0.4)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title("ROC curves — all models", fontsize=11, fontweight='bold')
        ax.legend(fontsize=7.5, loc='lower right')
        st.pyplot(fig); plt.close()

    with m2:
        st.markdown('<div class="section-header">Confusion matrix — best model</div>', unsafe_allow_html=True)
        best_m, best_scaled = trained[best_name]
        Xte = X_test_s if best_scaled else X_test
        cm  = confusion_matrix(y_test, best_m.predict(Xte))
        fig, ax = plt.subplots(figsize=(4.5, 4))
        fig.patch.set_facecolor('white')
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Retained','Churned'],
                    yticklabels=['Retained','Churned'],
                    linewidths=0.5, cbar=False, annot_kws={"size": 14, "weight": "bold"})
        ax.set_title(f"Confusion matrix — {best_name}", fontsize=11, fontweight='bold', color='#1a3c5e')
        ax.set_xlabel("Predicted", fontsize=9); ax.set_ylabel("Actual", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Feature importance — Gradient Boosting</div>', unsafe_allow_html=True)
    gb_m = trained["Gradient Boosting"][0]
    fi   = pd.Series(gb_m.feature_importances_, index=feat_cols).sort_values(ascending=True).tail(14)
    fig, ax = make_fig(5)
    clrs = ['#c0392b' if v >= fi.quantile(0.75) else
            ('#e67e22' if v >= fi.quantile(0.5) else '#2980b9') for v in fi.values]
    ax.barh(fi.index, fi.values, color=clrs, edgecolor='white', linewidth=0.8)
    ax.set_xlabel("Importance score", fontsize=9)
    ax.set_title("Top 14 feature importances", fontsize=11, fontweight='bold')
    ax.grid(axis='x', color='#e0e8f0', linewidth=0.6)
    st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — RISK CALCULATOR
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown('<div class="section-header">Individual customer risk calculator</div>', unsafe_allow_html=True)
    st.caption("Enter a customer's details to get their churn probability score instantly.")

    sel_model = st.selectbox("Prediction model", list(trained.keys()), index=3)
    c1, c2, c3 = st.columns(3)
    with c1:
        r_credit  = st.slider("Credit score", 300, 850, 650, key="r_cr")
        r_age     = st.slider("Age", 18, 92, 38, key="r_age")
        r_tenure  = st.slider("Tenure (years)", 0, 10, 5, key="r_ten")
        r_balance = st.number_input("Account balance (€)", 0, 300000, 75000, step=5000, key="r_bal")
    with c2:
        r_prods   = st.selectbox("Number of products", [1,2,3,4], index=1, key="r_prod")
        r_geo     = st.selectbox("Country", ["France","Germany","Spain"], key="r_geo")
        r_gender  = st.selectbox("Gender", ["Male","Female"], key="r_gen")
    with c3:
        r_card    = st.radio("Has credit card?", [1,0],
                             format_func=lambda x: "Yes" if x else "No", key="r_card")
        r_active  = st.radio("Active member?", [1,0],
                             format_func=lambda x: "Yes" if x else "No", key="r_act")
        r_salary  = st.number_input("Estimated salary (€)", 0, 250000, 80000, step=5000, key="r_sal")

    if st.button("Calculate churn risk", type="primary"):
        cust = {
            "CreditScore": r_credit, "Geography": r_geo, "Gender": r_gender,
            "Age": r_age, "Tenure": r_tenure, "Balance": r_balance,
            "NumOfProducts": r_prods, "HasCrCard": r_card, "IsActiveMember": r_active,
            "EstimatedSalary": r_salary,
            "Balance_Salary_Ratio": r_balance/(r_salary+1),
            "Age_Tenure_Interaction": r_age*r_tenure,
            "Engagement_Product": r_active*r_prods,
            "Product_Density": r_prods/(r_tenure+1),
        }
        row = pd.DataFrame([cust])
        row = pd.get_dummies(row, columns=['Geography','Gender'], drop_first=False)
        for col in feat_cols:
            if col not in row.columns: row[col] = 0
        row = row[feat_cols]
        m, scaled = trained[sel_model]
        X_in = scaler.transform(row) if scaled else row
        prob = float(m.predict_proba(X_in)[0,1])
        pct  = prob * 100

        res1, res2, res3 = st.columns([1,1.2,1])
        with res2:
            if pct >= 60:
                color, label, rec = "#c0392b","🔴 High risk","Immediate retention action needed."
            elif pct >= 30:
                color, label, rec = "#e67e22","🟠 Medium risk","Monitor closely. Consider proactive offer."
            else:
                color, label, rec = "#27ae60","🟢 Low risk","Customer appears stable."

            st.markdown(f"""
            <div style="background:#fff;border-radius:12px;border:1px solid #e8eef5;
                        border-top:5px solid {color};padding:1.5rem;text-align:center;">
                <p style="color:#7a8fa6;font-size:0.8rem;margin:0;">Churn probability</p>
                <p style="font-size:3rem;font-weight:700;color:{color};margin:0.2rem 0;">{pct:.1f}%</p>
                <p style="font-size:1rem;font-weight:600;margin:0;">{label}</p>
                <hr style="border-color:#e8eef5;margin:0.8rem 0;">
                <p style="color:#555;font-size:0.85rem;margin:0;">💡 {rec}</p>
            </div>""", unsafe_allow_html=True)

        # Gauge
        fig, ax = plt.subplots(figsize=(6, 3))
        fig.patch.set_facecolor('white')
        theta = np.linspace(np.pi, 0, 300)
        for clr, lo, hi in [('#27ae60',0,0.33),('#e67e22',0.33,0.66),('#c0392b',0.66,1.0)]:
            mask = (theta >= np.pi*(1-hi)) & (theta <= np.pi*(1-lo))
            t = theta[mask]
            ax.fill_between(np.cos(t), np.sin(t), np.cos(t)*0.55, np.sin(t)*0.55,
                            alpha=0.85, color=clr)
        needle = np.pi*(1-prob)
        ax.annotate("", xy=(0.72*np.cos(needle), 0.72*np.sin(needle)), xytext=(0,0),
                    arrowprops=dict(arrowstyle="-|>", color='#1a3c5e', lw=2.5))
        ax.plot(0, 0, 'o', color='#1a3c5e', markersize=8)
        ax.text(0, -0.12, f"{pct:.1f}%", ha='center', fontsize=16,
                fontweight='bold', color=color)
        for val, lbl in [(0,"0%"),(0.5,"50%"),(1,"100%")]:
            a = np.pi*(1-val)
            ax.text(1.15*np.cos(a), 1.15*np.sin(a), lbl, ha='center',
                    va='center', fontsize=8, color='#4a6080')
        ax.set_xlim(-1.3,1.3); ax.set_ylim(-0.3,1.2)
        ax.axis('off')
        st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — WHAT-IF SIMULATOR
# ══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown('<div class="section-header">What-if scenario simulator</div>', unsafe_allow_html=True)
    st.caption("Adjust any parameter — the churn probability updates instantly.")

    w1, w2, w3 = st.columns(3)
    with w1:
        wi_age    = st.slider("Age", 18, 92, 45, key="wi_age")
        wi_credit = st.slider("Credit score", 300, 850, 650, key="wi_cred")
        wi_bal    = st.slider("Balance (€)", 0, 250000, 90000, step=5000, key="wi_bal")
    with w2:
        wi_prods  = st.selectbox("Products", [1,2,3,4], index=1, key="wi_prod")
        wi_tenure = st.slider("Tenure (years)", 0, 10, 5, key="wi_ten")
        wi_sal    = st.slider("Salary (€)", 10000, 200000, 80000, step=5000, key="wi_sal")
    with w3:
        wi_active = st.toggle("Active member", value=True, key="wi_act")
        wi_geo    = st.selectbox("Country", ["France","Germany","Spain"], key="wi_geo")
        wi_gender = st.selectbox("Gender", ["Male","Female"], key="wi_gen")

    def get_prob(overrides={}):
        base = {
            "CreditScore": wi_credit, "Geography": wi_geo, "Gender": wi_gender,
            "Age": wi_age, "Tenure": wi_tenure, "Balance": wi_bal,
            "NumOfProducts": wi_prods, "HasCrCard": 1,
            "IsActiveMember": int(wi_active), "EstimatedSalary": wi_sal,
            "Balance_Salary_Ratio": wi_bal/(wi_sal+1),
            "Age_Tenure_Interaction": wi_age*wi_tenure,
            "Engagement_Product": int(wi_active)*wi_prods,
            "Product_Density": wi_prods/(wi_tenure+1),
        }
        base.update(overrides)
        row = pd.DataFrame([base])
        row = pd.get_dummies(row, columns=['Geography','Gender'], drop_first=False)
        for col in feat_cols:
            if col not in row.columns: row[col] = 0
        row = row[feat_cols]
        m, scaled = trained["Gradient Boosting"]
        X_in = scaler.transform(row) if scaled else row
        return float(m.predict_proba(X_in)[0,1]) * 100

    current_prob = get_prob()
    color_now = "#c0392b" if current_prob >= 60 else ("#e67e22" if current_prob >= 30 else "#27ae60")

    live1, live2 = st.columns([1, 2.5])
    with live1:
        st.markdown(f"""
        <div style="background:#fff;border-radius:12px;border:1px solid #e8eef5;
                    border-left:6px solid {color_now};padding:1.2rem;text-align:center;margin-top:1rem;">
            <p style="color:#7a8fa6;font-size:0.78rem;margin:0;">Live churn probability</p>
            <p style="font-size:2.8rem;font-weight:700;color:{color_now};margin:0.2rem 0;">{current_prob:.1f}%</p>
            <p style="font-size:0.78rem;color:#7a8fa6;margin:0;">Gradient Boosting</p>
        </div>""", unsafe_allow_html=True)

    with live2:
        scenarios = {
            "Current":       current_prob,
            "Make active":   get_prob({"IsActiveMember":1,"Engagement_Product":1*wi_prods}),
            "Make inactive": get_prob({"IsActiveMember":0,"Engagement_Product":0}),
            "1 product":     get_prob({"NumOfProducts":1}),
            "2 products":    get_prob({"NumOfProducts":2}),
            "Germany":       get_prob({"Geography":"Germany"}),
            "France":        get_prob({"Geography":"France"}),
            "Spain":         get_prob({"Geography":"Spain"}),
            "Age +10 yrs":   get_prob({"Age": min(wi_age+10, 92)}),
            "Age -10 yrs":   get_prob({"Age": max(wi_age-10, 18)}),
        }
        fig, ax = make_fig(4.5)
        bar_clrs = ['#c0392b' if v>=60 else ('#e67e22' if v>=30 else '#27ae60')
                    for v in scenarios.values()]
        bars = ax.barh(list(scenarios.keys()), list(scenarios.values()),
                       color=bar_clrs, edgecolor='white', linewidth=1)
        ax.axvline(50, color='#999', linestyle='--', lw=1.2, alpha=0.6)
        ax.set_xlabel("Churn probability (%)")
        ax.set_title("Scenario comparison", fontsize=11, fontweight='bold')
        ax.set_xlim(0, 105)
        for bar, val in zip(bars, scenarios.values()):
            ax.text(val+0.8, bar.get_y()+bar.get_height()/2,
                    f"{val:.1f}%", va='center', fontsize=9, color='#1a3c5e')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#aaa;font-size:0.78rem;'>"
    "🏦 European Bank Churn Analytics · Streamlit · "
    "Models: Logistic Regression · Decision Tree · Random Forest · Gradient Boosting · XGBoost"
    "</p>", unsafe_allow_html=True)
