import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, RidgeCV, LassoCV, LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix, classification_report

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Survey — Regression Analysis",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
    .main { background-color: #f8f9fb; }
    .block-container { padding-top: 2rem; }
    h1 { color: #1a1a2e; }
    h2, h3 { color: #16213e; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #e8eaf6;
        border-radius: 8px 8px 0 0;
        padding: 8px 18px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #3f51b5 !important;
        color: white !important;
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-bottom: 10px;
    }
    .coef-positive { color: #1b5e20; font-weight: 600; }
    .coef-negative { color: #b71c1c; font-weight: 600; }
    .coef-zero     { color: #757575; font-style: italic; }
</style>
""", unsafe_allow_html=True)

# ── Data loading & cleaning ───────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_excel("augmented_survey.xlsx")

    spend_map = {
        'Less than ₹200': 100, '₹200 – ₹500': 350,
        '₹501 – ₹1,000': 750, '₹1,001 – ₹2,000': 1500, 'More than ₹2,000': 2500
    }
    allowance_map = {
        'Less than ₹3,000': 1500, '₹3,000 – ₹6,000': 4500,
        '₹6,001 – ₹10,000': 8000, '₹10,001 – ₹15,000': 12500, 'More than ₹15,000': 17500
    }

    df['gender']        = df['Q1. What is your gender?']
    df['allowance']     = df['Q2. What is your approximate monthly allowance / pocket money?'].map(allowance_map)
    df['year']          = df['Q3. Which year of college are you in?']
    df['venue']         = df['Q4. What type of venue did you go to?']
    df['day']           = df['Q5. What day was the outing?']
    df['intiated_plan'] = df['Q6. Who initiated / planned the outing?']
    df['occasion']      = df['Q7. What was the occasion?']
    df['group_size']    = df['Q8. How many people were in your group, including yourself?']
    df['travel_dist']   = df['Q9. How far did you travel to reach the venue?']
    df['spending']      = df['Q10. Approximately how much did YOU personally spend on this outing? (₹) (Include food, travel, entry, shopping — everything)'].map(spend_map)
    df['rough_budget']  = df['Q11. Did you have a rough budget in mind before going?']
    df['exceed_budget'] = df['Q12. Did your actual spending exceed that budget? (Answer only if Q11 = Yes)']
    df['spend_reason']  = df['Q13. What was the biggest reason you spent what you did? (Pick one)']
    df['outing_freq']   = df['Q14. How often do you go on social outings per month?']
    df['peer_influence']= df["Q15. On a scale of 1–5, how much do your friends' choices influence where you go and what you spend? (1 = Not at all, 5 = Completely driven by friends)"]
    df['discount']      = df['Q16. Did you use any discount or offer? (Zomato, Swiggy Dineout, student discount, etc.)']

    cols = ['gender','allowance','year','venue','day','intiated_plan','occasion',
            'group_size','travel_dist','spending','rough_budget','exceed_budget',
            'spend_reason','outing_freq','peer_influence','discount']
    return df[cols].iloc[:140].copy()

@st.cache_data
def prepare_regression_data(target_col):
    """One-hot encode categoricals, scale numerics, return X, Y."""
    df = load_data()

    cat_cols = [c for c in df.columns if c not in [target_col, 'peer_influence', 'allowance', 'spending']]
    num_cols = [c for c in ['peer_influence', 'allowance', 'spending'] if c != target_col]

    df_enc = pd.get_dummies(df, columns=cat_cols, drop_first=False)

    scaler = StandardScaler()
    df_enc[num_cols] = scaler.fit_transform(df_enc[num_cols])

    Y = df_enc[target_col]
    X = df_enc.drop(columns=[target_col])
    X = X.select_dtypes(include=[np.number])
    return X, Y

@st.cache_data
def prepare_logistic_data():
    """Prepare data for logistic regression: predict discount usage (Yes=1)."""
    df = load_data()

    cat_cols = ['gender','year','venue','day','intiated_plan','occasion',
                'group_size','travel_dist','rough_budget','exceed_budget',
                'spend_reason','outing_freq']
    df_enc = pd.get_dummies(df, columns=cat_cols, drop_first=False)

    scaler = StandardScaler()
    df_enc[['spending','allowance','peer_influence']] = scaler.fit_transform(
        df_enc[['spending','allowance','peer_influence']]
    )

    y = (df_enc['discount'] == 'Yes').astype(int)
    X = df_enc.drop(columns=['discount']).select_dtypes(include=[np.number])
    return X, y

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📊 Student Social Outing & Spending Survey")
st.markdown("**Ridge · Lasso · Logistic Regression** — using first 140 rows of augmented survey data")
st.divider()

df_raw = load_data()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔷 Ridge Regression",
    "🔶 Lasso Regression",
    "🟢 Logistic Regression",
    "📋 Data Preview"
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — RIDGE REGRESSION
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("🔷 Ridge Regression (L2 Penalty)")
    st.markdown("""
    Ridge regression adds a **L2 penalty** (sum of squared coefficients) to the loss function,
    shrinking all coefficients towards zero without eliminating any.
    We use **RidgeCV with K-Fold cross-validation** to find the best alpha (λ).
    """)

    col1, col2 = st.columns([1, 2])
    with col1:
        ridge_target = st.selectbox(
            "Target variable (Y)",
            ["spending", "allowance", "peer_influence"],
            key="ridge_target"
        )
        K_ridge = st.slider("K-Fold splits", 3, 15, 10, key="k_ridge")
        show_ridge_plot = st.checkbox("Show coefficient path plot", value=True, key="ridge_plot_cb")

    st.divider()

    # --- Fit ---
    X_r, Y_r = prepare_regression_data(ridge_target)

    alphas = 20 ** np.linspace(10, -2, 100) * 0.5

    # RidgeCV — best alpha
    ridgecv = RidgeCV(alphas=alphas)
    ridgecv.fit(X_r, Y_r)
    best_alpha_r = ridgecv.alpha_

    # Fit with best alpha
    fitR = Ridge(alpha=best_alpha_r)
    fitR.fit(X_r, Y_r)
    coefs_r = pd.Series(fitR.coef_, index=X_r.columns).sort_values(key=abs, ascending=False)

    # K-Fold MSE
    kfold = KFold(K_ridge, random_state=0, shuffle=True)
    mse_cv = cross_val_score(fitR, X_r, Y_r, cv=kfold, scoring='neg_mean_squared_error')
    avg_mse = -mse_cv.mean()
    rmse    = np.sqrt(avg_mse)

    # Metrics row
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Best Alpha (λ)", f"{best_alpha_r:.4f}")
    mc2.metric(f"K-Fold MSE (K={K_ridge})", f"{avg_mse:,.2f}")
    mc3.metric("RMSE", f"{rmse:,.2f}")

    st.subheader("Top Coefficients (by absolute magnitude)")
    top_n = st.slider("Show top N features", 5, min(30, len(coefs_r)), 15, key="ridge_topn")

    top_coefs = coefs_r.head(top_n)
    fig1, ax1 = plt.subplots(figsize=(8, 0.4 * top_n + 1))
    colors = ['#1b5e20' if v > 0 else '#b71c1c' for v in top_coefs.values]
    ax1.barh(top_coefs.index[::-1], top_coefs.values[::-1], color=colors[::-1], edgecolor='white')
    ax1.axvline(0, color='black', linewidth=0.8)
    ax1.set_xlabel("Coefficient Value")
    ax1.set_title(f"Ridge Coefficients — Target: {ridge_target} | α={best_alpha_r:.4f}")
    ax1.grid(axis='x', alpha=0.3)
    fig1.tight_layout()
    st.pyplot(fig1)
    plt.close()

    # Coefficient path plot
    if show_ridge_plot:
        st.subheader("Coefficient Path (how coefs change with α)")
        coef_path = []
        for a in alphas:
            r = Ridge(alpha=a)
            r.fit(X_r, Y_r)
            coef_path.append(r.coef_)

        fig2, ax2 = plt.subplots(figsize=(9, 4))
        ax2.plot(alphas, coef_path)
        ax2.set_xscale('log')
        ax2.set_xlabel("Alpha (λ) — log scale")
        ax2.set_ylabel("Coefficient value")
        ax2.set_title(f"Ridge Coefficient Path — Target: {ridge_target}")
        ax2.axvline(best_alpha_r, color='red', linestyle='--', linewidth=1.5, label=f"Best α = {best_alpha_r:.3f}")
        ax2.legend()
        ax2.grid(alpha=0.3)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close()

    with st.expander("📋 All Ridge Coefficients (full table)"):
        coef_df = coefs_r.reset_index()
        coef_df.columns = ['Feature', 'Coefficient']
        coef_df['Abs'] = coef_df['Coefficient'].abs()
        coef_df = coef_df.sort_values('Abs', ascending=False).drop(columns='Abs')
        st.dataframe(coef_df.style.background_gradient(subset=['Coefficient'], cmap='RdYlGn', vmin=-coefs_r.abs().max(), vmax=coefs_r.abs().max()), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — LASSO REGRESSION
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("🔶 Lasso Regression (L1 Penalty)")
    st.markdown("""
    Lasso adds an **L1 penalty** (sum of absolute coefficients), which drives some coefficients
    exactly to **zero** — acting as automatic feature selection.
    We use **LassoCV with K-Fold** to find the best alpha.
    """)

    col1, col2 = st.columns([1, 2])
    with col1:
        lasso_target = st.selectbox(
            "Target variable (Y)",
            ["spending", "allowance", "peer_influence"],
            key="lasso_target"
        )
        K_lasso = st.slider("K-Fold splits", 3, 15, 10, key="k_lasso")
        show_lasso_plot = st.checkbox("Show coefficient path plot", value=True, key="lasso_plot_cb")

    st.divider()

    X_l, Y_l = prepare_regression_data(lasso_target)

    alphas_l = 20 ** np.linspace(10, -2, 100) * 0.5

    lassocv = LassoCV(alphas=alphas_l, max_iter=10000)
    lassocv.fit(X_l, Y_l)
    best_alpha_l = lassocv.alpha_

    fitL = Lasso(alpha=best_alpha_l, max_iter=10000)
    fitL.fit(X_l, Y_l)
    coefs_l = pd.Series(fitL.coef_, index=X_l.columns).sort_values(key=abs, ascending=False)

    kfold_l = KFold(K_lasso, random_state=0, shuffle=True)
    mse_cv_l = cross_val_score(fitL, X_l, Y_l, cv=kfold_l, scoring='neg_mean_squared_error')
    avg_mse_l = -mse_cv_l.mean()
    rmse_l    = np.sqrt(avg_mse_l)
    n_zero    = (coefs_l == 0).sum()

    # Metrics
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Best Alpha (λ)", f"{best_alpha_l:.4f}")
    mc2.metric(f"K-Fold MSE (K={K_lasso})", f"{avg_mse_l:,.2f}")
    mc3.metric("RMSE", f"{rmse_l:,.2f}")
    mc4.metric("Features zeroed out", f"{n_zero} / {len(coefs_l)}")

    st.subheader("Top Coefficients (by absolute magnitude)")
    top_n_l = st.slider("Show top N features", 5, min(30, len(coefs_l)), 15, key="lasso_topn")

    # Only non-zero for bar chart
    nonzero = coefs_l[coefs_l != 0].head(top_n_l)
    if len(nonzero) == 0:
        st.warning("All coefficients are zero — try a smaller alpha range or different target.")
    else:
        fig3, ax3 = plt.subplots(figsize=(8, 0.4 * len(nonzero) + 1))
        colors3 = ['#e65100' if v > 0 else '#4a148c' for v in nonzero.values]
        ax3.barh(nonzero.index[::-1], nonzero.values[::-1], color=colors3[::-1], edgecolor='white')
        ax3.axvline(0, color='black', linewidth=0.8)
        ax3.set_xlabel("Coefficient Value")
        ax3.set_title(f"Lasso Non-Zero Coefficients — Target: {lasso_target} | α={best_alpha_l:.4f}")
        ax3.grid(axis='x', alpha=0.3)
        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close()

    # Path plot
    if show_lasso_plot:
        st.subheader("Coefficient Path (how coefs change with α)")
        coef_path_l = []
        for a in alphas_l:
            lm = Lasso(alpha=a, max_iter=10000)
            lm.fit(X_l, Y_l)
            coef_path_l.append(lm.coef_)

        fig4, ax4 = plt.subplots(figsize=(9, 4))
        ax4.plot(alphas_l, coef_path_l)
        ax4.set_xscale('log')
        ax4.set_xlabel("Alpha (λ) — log scale")
        ax4.set_ylabel("Coefficient value")
        ax4.set_title(f"Lasso Coefficient Path — Target: {lasso_target}")
        ax4.axvline(best_alpha_l, color='red', linestyle='--', linewidth=1.5, label=f"Best α = {best_alpha_l:.3f}")
        ax4.legend()
        ax4.grid(alpha=0.3)
        fig4.tight_layout()
        st.pyplot(fig4)
        plt.close()

    with st.expander("📋 All Lasso Coefficients (full table)"):
        coef_df_l = coefs_l.reset_index()
        coef_df_l.columns = ['Feature', 'Coefficient']
        coef_df_l['Selected (≠0)'] = coef_df_l['Coefficient'] != 0
        coef_df_l = coef_df_l.sort_values('Coefficient', key=abs, ascending=False)
        st.dataframe(coef_df_l, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — LOGISTIC REGRESSION
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("🟢 Logistic Regression")
    st.markdown("""
    Logistic regression predicts a **binary outcome** (0 or 1).  
    Here we predict: **Did the student use a discount? (Yes = 1, No = 0)**  
    We use **K-Fold cross-validation** for accuracy, and also apply **Lasso-penalised** logistic regression
    (using `LogisticRegressionCV`) to find the best regularisation constant **C** (inverse of λ).
    """)

    col1, col2 = st.columns([1, 2])
    with col1:
        K_log = st.slider("K-Fold splits", 3, 15, 10, key="k_log")
        use_lasso_log = st.checkbox("Apply L1 (Lasso) regularisation", value=True)

    st.divider()

    X_log, y_log = prepare_logistic_data()

    # Best C via LogisticRegressionCV
    alphas_log = 20 ** np.linspace(10, -2, 100) * 0.5
    Cs = 1 / alphas_log  # C = 1/alpha

    if use_lasso_log:
        logcv = LogisticRegressionCV(Cs=Cs, l1_ratios=[1.0], solver='saga', max_iter=5000, cv=5, random_state=0)
    else:
        logcv = LogisticRegressionCV(Cs=Cs, solver='lbfgs', max_iter=5000, cv=5, random_state=0)

    logcv.fit(X_log, y_log)
    best_C = logcv.C_[0]
    best_alpha_log = 1 / best_C

    # Final model
    if use_lasso_log:
        logit = LogisticRegression(C=best_C, solver='saga', max_iter=5000)
    else:
        logit = LogisticRegression(C=best_C, solver='lbfgs', max_iter=5000)

    logit.fit(X_log, y_log)
    y_pred = logit.predict(X_log)

    # K-Fold accuracy
    kfold_log = KFold(K_log, random_state=0, shuffle=True)
    acc_cv = cross_val_score(logit, X_log, y_log, cv=kfold_log, scoring='accuracy')
    avg_acc = np.mean(acc_cv)
    train_acc = accuracy_score(y_log, y_pred)

    coefs_log = pd.Series(logit.coef_[0], index=X_log.columns).sort_values(key=abs, ascending=False)

    # Metrics
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Best C (1/λ)", f"{best_C:.4f}")
    mc2.metric("Best α (λ)", f"{best_alpha_log:.4f}")
    mc3.metric(f"K-Fold Accuracy (K={K_log})", f"{avg_acc:.1%}")
    mc4.metric("Training Accuracy", f"{train_acc:.1%}")

    # Confusion matrix
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_log, y_pred)
    col_cm, col_cr = st.columns(2)

    with col_cm:
        fig5, ax5 = plt.subplots(figsize=(4, 3))
        im = ax5.imshow(cm, cmap='Blues')
        ax5.set_xticks([0,1]); ax5.set_yticks([0,1])
        ax5.set_xticklabels(['No Discount','Used Discount'])
        ax5.set_yticklabels(['No Discount','Used Discount'])
        ax5.set_xlabel("Predicted"); ax5.set_ylabel("Actual")
        ax5.set_title("Confusion Matrix")
        for i in range(2):
            for j in range(2):
                ax5.text(j, i, cm[i, j], ha='center', va='center', fontsize=14,
                         color='white' if cm[i, j] > cm.max()/2 else 'black')
        fig5.tight_layout()
        st.pyplot(fig5)
        plt.close()

    with col_cr:
        st.markdown("**Classification Report**")
        report = classification_report(y_log, y_pred, target_names=['No Discount','Used Discount'], output_dict=True)
        report_df = pd.DataFrame(report).T
        st.dataframe(report_df.style.format("{:.2f}"), use_container_width=True)

    # K-Fold accuracy per fold
    st.subheader(f"K-Fold Accuracy per Fold (K={K_log})")
    fig6, ax6 = plt.subplots(figsize=(8, 3))
    ax6.bar(range(1, K_log+1), acc_cv, color='#388e3c', edgecolor='white')
    ax6.axhline(avg_acc, color='red', linestyle='--', linewidth=1.5, label=f"Mean = {avg_acc:.3f}")
    ax6.set_xlabel("Fold"); ax6.set_ylabel("Accuracy")
    ax6.set_title("Cross-Validation Accuracy by Fold")
    ax6.set_ylim(0, 1.05)
    ax6.legend(); ax6.grid(axis='y', alpha=0.3)
    fig6.tight_layout()
    st.pyplot(fig6)
    plt.close()

    # Coefficients
    st.subheader("Top Logistic Regression Coefficients")
    top_n_log = st.slider("Show top N features", 5, min(25, len(coefs_log)), 12, key="log_topn")
    top_log = coefs_log.head(top_n_log)

    fig7, ax7 = plt.subplots(figsize=(8, 0.4 * top_n_log + 1))
    colors7 = ['#1565c0' if v > 0 else '#c62828' for v in top_log.values]
    ax7.barh(top_log.index[::-1], top_log.values[::-1], color=colors7[::-1], edgecolor='white')
    ax7.axvline(0, color='black', linewidth=0.8)
    ax7.set_xlabel("Log-Odds Coefficient")
    ax7.set_title(f"Logistic Regression — Predicting Discount Usage | C={best_C:.4f}")
    ax7.grid(axis='x', alpha=0.3)
    fig7.tight_layout()
    st.pyplot(fig7)
    plt.close()

    st.caption("Positive coef → increases probability of using a discount. Negative → decreases it.")

    with st.expander("📋 All Logistic Regression Coefficients"):
        log_df = coefs_log.reset_index()
        log_df.columns = ['Feature', 'Log-Odds Coef']
        log_df['Odds Ratio (exp)'] = np.exp(log_df['Log-Odds Coef'])
        log_df = log_df.sort_values('Log-Odds Coef', key=abs, ascending=False)
        st.dataframe(log_df.style.format({'Log-Odds Coef': '{:.4f}', 'Odds Ratio (exp)': '{:.4f}'}), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — DATA PREVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("📋 Data Preview — First 140 Rows")
    st.markdown(f"**Shape:** {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total students (rows)", df_raw.shape[0])
    c2.metric("Average spending (₹)", f"₹{df_raw['spending'].mean():,.0f}")
    c3.metric("Average allowance (₹)", f"₹{df_raw['allowance'].mean():,.0f}")

    st.dataframe(df_raw, use_container_width=True)

    st.subheader("Summary Statistics")
    st.dataframe(df_raw.describe(), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Spending Distribution")
        fig8, ax8 = plt.subplots(figsize=(5, 3))
        df_raw['spending'].value_counts().sort_index().plot(kind='bar', ax=ax8, color='#5c6bc0', edgecolor='white')
        ax8.set_xlabel("Spending (₹)"); ax8.set_ylabel("Count")
        ax8.set_title("Spending Distribution")
        ax8.grid(axis='y', alpha=0.3)
        fig8.tight_layout()
        st.pyplot(fig8)
        plt.close()

    with col_b:
        st.subheader("Discount Usage")
        fig9, ax9 = plt.subplots(figsize=(5, 3))
        df_raw['discount'].value_counts().plot(kind='pie', ax=ax9, autopct='%1.1f%%',
                                               colors=['#66bb6a','#ef5350'], startangle=90)
        ax9.set_ylabel("")
        ax9.set_title("Used Discount?")
        fig9.tight_layout()
        st.pyplot(fig9)
        plt.close()

st.divider()
st.caption("Project — Student Social Outing & Spending Survey | Ridge, Lasso & Logistic Regression | First 140 rows used")
