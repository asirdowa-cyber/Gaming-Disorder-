import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
import shap

st.set_page_config(page_title="Student Behavioral Risk Dashboard", layout="wide")

st.title("🎓 Cohort A Student Behavioral Risk & XAI Dashboard")
st.write("This interactive web application monitors student sleep behavior, bedtime patterns, and academic risks.")

# Sidebar File Uploader
st.sidebar.header("1. Data Upload")
uploaded_file = st.sidebar.file_uploader("Upload Academic_Research_Survey_Responses.csv", type=["csv"])

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    return df

if uploaded_file is not None:
    df_a = load_data(uploaded_file)
    st.success(f"Successfully loaded {len(df_a)} student responses!")

    # Map Bedtime scores flexibly
    def map_bedtime_score(val):
        if pd.isna(val):
            return np.nan
        s = str(val).lower().strip()
        if any(k in s for k in ["before 11", "9", "10", "before midnight"]):
            return 0.0
        if any(k in s for k in ["11", "11:00", "11 pm", "11.00"]):
            return 1.0
        if any(k in s for k in ["12:00 am–1:00 am", "12-1", "12 am", "12:00"]):
            return 2.0
        if any(k in s for k in ["1:00 am–2:00 am", "1-2", "1 am", "1:00"]):
            return 3.0
        if any(k in s for k in ["2:00 am–3:00 am", "2-3", "2 am", "2:00"]):
            return 4.0
        if any(k in s for k in ["after 3", "3 am", "4 am", "5 am", "3:00"]):
            return 5.0
        return 2.0

    def extract_numeric(series):
        if pd.api.types.is_numeric_dtype(series):
            return pd.to_numeric(series, errors="coerce")
        extracted = series.astype(str).str.extract(r"(\d+\.?\d*)")[0]
        return pd.to_numeric(extracted, errors="coerce")

    col_map = {c.lower(): c for c in df_a.columns}
    weekday_col = next((v for k, v in col_map.items() if "weekday" in k and "hour" in k), None)
    weekend_col = next((v for k, v in col_map.items() if "weekend" in k and "hour" in k), None)
    session_col = next((v for k, v in col_map.items() if "session" in k or "frequency" in k), None)
    bedtime_col = next((v for k, v in col_map.items() if "bedtime" in k or "sleep time" in k), None)
    sleep_hr_col = next((v for k, v in col_map.items() if ("sleep" in k and "hour" in k) or "sleep duration" in k), None)

    work_df = pd.DataFrame(index=df_a.index)
    work_df["Weekday_Hours"] = extract_numeric(df_a[weekday_col]) if weekday_col else 2.0
    work_df["Weekend_Hours"] = extract_numeric(df_a[weekend_col]) if weekend_col else 3.0
    work_df["Session_Freq"] = extract_numeric(df_a[session_col]) if session_col else 2.0
    work_df["Bedtime_Raw"] = df_a[bedtime_col] if bedtime_col else "12:00 AM–1:00 AM"
    work_df["Bedtime_Score"] = work_df["Bedtime_Raw"].apply(map_bedtime_score)
    work_df["Sleep_Hours"] = extract_numeric(df_a[sleep_hr_col]) if sleep_hr_col else 6.5

    for c in ["Weekday_Hours", "Weekend_Hours", "Session_Freq", "Bedtime_Score", "Sleep_Hours"]:
        med = work_df[c].median()
        work_df[c] = work_df[c].fillna(med if not np.isnan(med) else 0.0)

    # Layout Columns
    tab1, tab2 = st.tabs(["📊 Exploratory Data Analysis", "🧠 AI Predictions & Explainability"])

    with tab1:
        st.subheader("Bedtime Distribution")
        bedtime_order = ["Before 11 PM", "11 PM–12 AM", "12–1 AM", "1–2 AM", "2–3 AM", "After 3 AM"]
        score_to_label = {0.0: "Before 11 PM", 1.0: "11 PM–12 AM", 2.0: "12–1 AM", 3.0: "1–2 AM", 4.0: "2–3 AM", 5.0: "After 3 AM"}
        bed_labels = work_df["Bedtime_Score"].map(score_to_label).fillna("12–1 AM")
        bed_counts = bed_labels.value_counts().reindex(bedtime_order, fill_value=0)

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(x=bed_counts.index, y=bed_counts.values, palette="Blues_d", ax=ax)
        plt.xticks(rotation=15)
        st.pyplot(fig)

        st.subheader("Summary Statistics")
        st.dataframe(work_df.describe())

    with tab2:
        # Target Engineering
        z_cols = ["Weekday_Hours", "Weekend_Hours", "Session_Freq", "Bedtime_Score", "Sleep_Hours"]
        z_mat = pd.DataFrame(index=work_df.index)
        for c in z_cols:
            std_val = work_df[c].std()
            z_mat[c] = (work_df[c] - work_df[c].mean()) / std_val if std_val and std_val > 0 else 0.0

        z_risk = z_mat["Weekday_Hours"] + z_mat["Weekend_Hours"] + z_mat["Session_Freq"] + z_mat["Bedtime_Score"] - z_mat["Sleep_Hours"]
        y_a = pd.qcut(z_risk, q=4, labels=[0, 1, 2, 3], duplicates="drop").astype(int).values

        exclude_raw = set([c for c in [weekday_col, weekend_col, session_col, bedtime_col, sleep_hr_col] if c is not None] + ["Timestamp", "ID", "Id", "id", "Name", "Email"])
        other_cols = [c for c in df_a.columns if c not in exclude_raw]
        feat_a = pd.concat([work_df[["Weekday_Hours", "Weekend_Hours", "Session_Freq", "Bedtime_Score", "Sleep_Hours"]], df_a[other_cols]], axis=1)

        for col in feat_a.select_dtypes(include=[np.number]).columns:
            feat_a[col] = feat_a[col].fillna(feat_a[col].median())
        for col in feat_a.select_dtypes(exclude=[np.number]).columns:
            mode_val = feat_a[col].mode()
            feat_a[col] = feat_a[col].fillna(mode_val.iloc[0] if len(mode_val) > 0 else "Missing")

        X_a = pd.get_dummies(feat_a, drop_first=True).astype(float)

        # Train GBDT baseline for live SHAP feature interpretation
        sc_full_a = StandardScaler()
        X_full_a_sc = sc_full_a.fit_transform(X_a)
        gbdt_model = HistGradientBoostingClassifier(max_iter=100, random_state=42).fit(X_full_a_sc, y_a)

        explainer = shap.TreeExplainer(gbdt_model)
        shap_vals = explainer.shap_values(X_full_a_sc)

        st.subheader("Global Feature Importances (SHAP values)")
        if isinstance(shap_vals, list):
            sv_arr = np.stack(shap_vals, axis=0)
            global_imp = np.abs(sv_arr).mean(axis=(0, 1))
        elif shap_vals.ndim == 3:
            global_imp = np.abs(shap_vals).mean(axis=(0, 2))
        else:
            global_imp = np.abs(shap_vals).mean(axis=0)

        fig2, ax2 = plt.subplots(figsize=(10, 5))
        pd.Series(global_imp, index=X_a.columns).sort_values().tail(10).plot(kind="barh", color="#1E4E79", ax=ax2)
        st.pyplot(fig2)

        st.subheader("Single Student Local Risk Diagnostic Tool")
        student_idx = st.slider("Select Student Row Index", 0, len(X_a)-1, 0)

        if isinstance(shap_vals, list):
            local_sv = shap_vals[int(y_a[student_idx])][student_idx]
        elif shap_vals.ndim == 3:
            local_sv = shap_vals[student_idx, :, int(y_a[student_idx])]
        else:
            local_sv = shap_vals[student_idx]

        fig3, ax3 = plt.subplots(figsize=(10, 4))
        local_series = pd.Series(local_sv, index=X_a.columns)
        top_local = local_series.reindex(local_series.abs().sort_values(ascending=True).tail(8).index)
        colors = ["#C0392B" if v > 0 else "#2E86C1" for v in top_local]
        top_local.plot(kind="barh", color=colors, ax=ax3)
        ax3.axvline(0, color="black", lw=0.8)
        st.pyplot(fig3)
else:
    st.info("Please upload your survey results CSV file in the sidebar to begin analysis.")
