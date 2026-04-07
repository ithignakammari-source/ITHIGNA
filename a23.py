import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
st.set_page_config(page_title="Loan Default Risk Scorer", page_icon="🏦", layout="wide")
if "loan_history" not in st.session_state:
    st.session_state.loan_history = []
st.title("🏦 Loan Default Risk Scorer")
st.markdown("Predict whether a loan applicant will **default (1)** or **repay (0)**.")
# ─── DATASET ───
data = {
    "ApplicantID":      [f"A{str(i).zfill(3)}" for i in range(1, 51)],
    "Gender":           (["Male","Female"] * 25),
    "Age":              [28,35,42,25,55,38,29,48,33,None,
                         41,27,52,36,24,50,31,29,45,40,
                         30,43,37,26,56,34,23,49,38,None,
                         42,28,53,35,25,51,32,26,47,38,
                         27,44,36,29,57,33,22,50,41,None],
    "AnnualIncomeLakh": [5,12,8,3,None,10,15,4,7,9,
                         6,11,9,4,3.5,None,13,5,8,10,
                         5.5,12,8.5,3.5,None,10.5,14,4.5,7.5,9.5,
                         6,11,9,4,3.5,None,13,5,8,10,
                         5,12,8,3,None,10,15,4,7,9],
    "LoanAmountLakh":   [10,20,15,8,30,18,25,9,12,None,
                         11,19,14,9,8,None,22,10,13,17,
                         10,21,16,8,29,19,24,10,12,None,
                         11,19,14,9,8,None,22,10,13,17,
                         10,20,15,8,30,18,25,9,12,None],
    "LoanTenureYrs":    [5,10,7,3,15,8,12,4,6,None,
                         5,9,7,4,3,None,11,5,6,8,
                         5,10,7,3,15,8,12,4,6,None,
                         5,9,7,4,3,None,11,5,6,8,
                         5,10,7,3,15,8,12,4,6,None],
    "CreditScore":      [720,650,580,800,None,690,750,560,710,670,
                         730,660,570,790,810,680,760,550,720,680,
                         720,650,580,800,None,690,750,560,710,670,
                         730,660,570,790,810,680,760,550,720,680,
                         720,650,580,800,None,690,750,560,710,670],
    "EMIToIncomeRatio": [0.35,0.20,0.45,0.50,0.60,0.25,0.18,0.55,0.30,0.28,
                         0.33,0.22,0.48,0.52,0.58,0.27,0.16,0.57,0.31,0.26,
                         0.35,0.20,0.45,0.50,0.60,0.25,0.18,0.55,0.30,0.28,
                         0.33,0.22,0.48,0.52,0.58,0.27,0.16,0.57,0.31,0.26,
                         0.35,0.20,0.45,0.50,0.60,0.25,0.18,0.55,0.30,0.28],
    "NumDependents":    [2,1,3,0,4,1,0,3,2,1,
                         2,1,3,1,4,2,0,3,2,1,
                         2,1,3,0,4,1,0,3,2,1,
                         2,1,3,1,4,2,0,3,2,1,
                         2,1,3,0,4,1,0,3,2,1],
    "EmploymentYrs":    [5,10,8,2,15,7,12,3,6,4,
                         5,9,7,3,2,8,11,4,6,5,
                         5,10,8,2,15,7,12,3,6,4,
                         5,9,7,3,2,8,11,4,6,5,
                         5,10,8,2,15,7,12,3,6,4],
    "DefaultRisk":      [0,0,1,1,1,0,0,1,0,0,
                         0,0,1,1,1,0,0,1,0,0,
                         0,0,1,1,1,0,0,1,0,0,
                         0,0,1,1,1,0,0,1,0,0,
                         0,0,1,1,1,0,0,1,0,0],
}
df_raw = pd.DataFrame(data)
st.subheader("📋 Loan Applicant Dataset")
st.dataframe(df_raw)
col1, col2, col3 = st.columns(3)
col1.metric("Total Applicants", len(df_raw))
col2.metric("Defaulters",       df_raw["DefaultRisk"].sum())
col3.metric("Default Rate",     f"{df_raw['DefaultRisk'].mean()*100:.1f}%")
# ─── PREPROCESSING ───
st.subheader("🔧 Data Preprocessing")
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1️⃣ Null Check","2️⃣ Fill Nulls","3️⃣ Dedup & Drop",
    "4️⃣ Encoding","5️⃣ Credit Score Validation","6️⃣ Final Data"
])
with tab1:
    null_info = df_raw.isnull().sum().reset_index()
    null_info.columns = ["Column","Nulls"]
    null_info["% Missing"] = (null_info["Nulls"] / len(df_raw) * 100).round(1)
    st.dataframe(null_info)
    fig_null, ax_null = plt.subplots()
    cols_nn = null_info[null_info["Nulls"] > 0]
    ax_null.bar(cols_nn["Column"], cols_nn["% Missing"], color="#e74c3c")
    ax_null.set_title("Missing Values per Column")
    ax_null.set_xticklabels(cols_nn["Column"], rotation=30, ha="right")
    st.pyplot(fig_null)
with tab2:
    df = df_raw.copy()
    for col in ["Age","AnnualIncomeLakh","LoanAmountLakh","LoanTenureYrs","CreditScore"]:
        df[col] = df[col].fillna(df[col].median())
    st.success("✅ Nulls filled with median!")
    st.dataframe(df.isnull().sum().rename("Remaining"))
with tab3:
    df = df.drop_duplicates().drop(["ApplicantID"], axis=1)
    st.success(f"Shape: **{df.shape}**")
with tab4:
    df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})
    st.write("Gender encoded: Male=0, Female=1")
    st.dataframe(df.head(8))
with tab5:
    valid = ((df["CreditScore"] >= 300) & (df["CreditScore"] <= 900)).all()
    st.write(f"{'✅' if valid else '❌'} All Credit Scores in valid range (300–900)")
    fig_cs, ax_cs = plt.subplots()
    ax_cs.hist(df["CreditScore"], bins=8, color="#e67e22", edgecolor="white")
    ax_cs.axvline(x=700, color="green", linestyle="--", label="Good Credit (700+)")
    ax_cs.legend(); ax_cs.set_title("Credit Score Distribution")
    st.pyplot(fig_cs)
with tab6:
    st.dataframe(df)
    st.info(f"Final shape: **{df.shape}**")
# ─── FEATURE ENGINEERING ───
st.subheader("⚙️ Feature Engineering")
df["DebtToIncome"]     = df["LoanAmountLakh"] / (df["AnnualIncomeLakh"] + 1)
df["LoanToTenure"]     = df["LoanAmountLakh"] / (df["LoanTenureYrs"] + 1)
df["CreditRiskBand"]   = pd.cut(df["CreditScore"], bins=[0,580,670,740,800,900],
                                labels=[4,3,2,1,0]).astype(int)
df["IncomePerDepend"]  = df["AnnualIncomeLakh"] / (df["NumDependents"] + 1)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Avg Debt-to-Income",    f"{df['DebtToIncome'].mean():.2f}")
col2.metric("Avg Credit Score",      f"{df['CreditScore'].mean():.0f}")
col3.metric("High EMI Ratio (>0.4)", f"{(df['EMIToIncomeRatio'] > 0.4).sum()}")
col4.metric("Good Credit (>700)",    f"{(df['CreditScore'] > 700).sum()}")
# ─── VISUALIZATION ───
st.subheader("📊 Visualizations")
col1, col2 = st.columns(2)
with col1:
    fig1, ax1 = plt.subplots()
    for val, color, label in [(0,"#2ecc71","No Default"),(1,"#e74c3c","Defaulted")]:
        s = df[df["DefaultRisk"] == val]
        ax1.scatter(s["CreditScore"], s["EMIToIncomeRatio"], color=color, label=label, alpha=0.8)
    ax1.set_xlabel("Credit Score"); ax1.set_ylabel("EMI to Income Ratio")
    ax1.set_title("Credit Score vs EMI Ratio"); ax1.legend()
    st.pyplot(fig1)
with col2:
    fig2, ax2 = plt.subplots()
    for val, color, label in [(0,"#2ecc71","No Default"),(1,"#e74c3c","Defaulted")]:
        s = df[df["DefaultRisk"] == val]
        ax2.scatter(s["AnnualIncomeLakh"], s["LoanAmountLakh"], color=color, label=label, alpha=0.8)
    ax2.set_xlabel("Annual Income (Lakh)"); ax2.set_ylabel("Loan Amount (Lakh)")
    ax2.set_title("Income vs Loan Amount"); ax2.legend()
    st.pyplot(fig2)
col1, col2 = st.columns(2)
with col1:
    gender_default = df.groupby("Gender")["DefaultRisk"].mean()
    fig3, ax3 = plt.subplots()
    ax3.bar(["Male","Female"], gender_default.values, color=["#3498db","#e91e63"])
    ax3.set_title("Gender vs Default Rate"); ax3.set_ylabel("Default Rate")
    st.pyplot(fig3)
with col2:
    fig4, ax4 = plt.subplots()
    ax4.bar(["Band 4\n<580","Band 3\n580-670","Band 2\n670-740","Band 1\n740-800","Band 0\n>800"],
            df.groupby("CreditRiskBand")["DefaultRisk"].mean().values, color="#e67e22")
    ax4.set_title("Credit Risk Band vs Default Rate"); ax4.set_ylabel("Default Rate")
    st.pyplot(fig4)
st.subheader("🔗 Correlation Matrix")
st.dataframe(df.corr(numeric_only=True))
# ─── OUTLIER ───
st.subheader("📦 Outlier Detection")
fig5, ax5 = plt.subplots()
ax5.boxplot([df["CreditScore"]/100, df["EMIToIncomeRatio"]*10, df["DebtToIncome"]],
            labels=["CreditScore÷100","EMIRatio×10","DebtToIncome"])
ax5.set_title("Outlier Check"); st.pyplot(fig5)
# ─── MODEL ───
st.subheader("🤖 Logistic Regression + Decision Tree Comparison")
X = df.drop("DefaultRisk", axis=1)
y = df["DefaultRisk"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
lr_model = LogisticRegression(max_iter=1000)
dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
lr_model.fit(X_train, y_train)
dt_model.fit(X_train, y_train)
st.success("✅ Both Models Trained!")
# ─── EVALUATION ───
st.subheader("📈 Evaluation — Model Comparison")
for name, m in [("Logistic Regression", lr_model), ("Decision Tree", dt_model)]:
    yp = m.predict(X_test)
    yb = m.predict_proba(X_test)[:, 1]
    st.write(f"**{name}** — Accuracy: `{accuracy_score(y_test,yp)*100:.1f}%` | ROC-AUC: `{roc_auc_score(y_test,yb):.2f}`")
model = lr_model
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, y_pred)
fig6, ax6 = plt.subplots()
ax6.imshow(cm, cmap="Oranges")
ax6.set_xticks([0,1]); ax6.set_yticks([0,1])
ax6.set_xticklabels(["Repaid","Defaulted"]); ax6.set_yticklabels(["Repaid","Defaulted"])
for i in range(2):
    for j in range(2):
        ax6.text(j, i, cm[i,j], ha="center", va="center", fontsize=14)
ax6.set_title("Confusion Matrix (Logistic Regression)")
ax6.set_xlabel("Predicted"); ax6.set_ylabel("Actual")
st.pyplot(fig6)
st.text(classification_report(y_test, y_pred, target_names=["Repaid","Defaulted"]))
# ─── PREDICTION ───
st.subheader("🎯 Score a Loan Applicant")
col1, col2, col3 = st.columns(3)
with col1:
    gender       = st.selectbox("Gender", ["Male(0)","Female(1)"])
    age          = st.slider("Age", 18, 70, 35)
    income       = st.slider("Annual Income (Lakh)", 1.0, 50.0, 8.0)
with col2:
    loan_amt     = st.slider("Loan Amount (Lakh)", 1.0, 100.0, 15.0)
    tenure       = st.slider("Loan Tenure (Yrs)", 1, 30, 7)
    credit_score = st.slider("Credit Score", 300, 900, 700)
with col3:
    emi_ratio    = st.slider("EMI to Income Ratio", 0.05, 0.80, 0.30)
    dependents   = st.slider("Number of Dependents", 0, 6, 2)
    emp_yrs      = st.slider("Employment Years", 0, 30, 5)
if st.button("🏦 Score Loan Application"):
    g_val       = int(gender.split("(")[1].replace(")",""))
    dti         = loan_amt / (income + 1)
    ltt         = loan_amt / (tenure + 1)
    cr_band     = 4 if credit_score < 580 else (3 if credit_score < 670 else (2 if credit_score < 740 else (1 if credit_score < 800 else 0)))
    inc_dep     = income / (dependents + 1)
    input_df = pd.DataFrame([[g_val, age, income, loan_amt, tenure, credit_score,
                               emi_ratio, dependents, emp_yrs, dti, ltt, cr_band, inc_dep]],
                            columns=X.columns)
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    score_label = "POOR" if credit_score < 580 else ("FAIR" if credit_score < 670 else ("GOOD" if credit_score < 740 else "EXCELLENT"))
    st.info(f"📊 Credit Band: **{score_label}** | Debt-to-Income: **{dti:.2f}** | Income/Dependent: **{inc_dep:.2f}L**")
    if pred == 1:
        st.error(f"🚨 **HIGH DEFAULT RISK** — Probability: {prob*100:.1f}% — Loan Not Recommended")
    else:
        st.success(f"✅ **LOW DEFAULT RISK** — Probability: {prob*100:.1f}% — Loan Recommended")
    st.session_state.loan_history.append({
        "Age": age, "Income (L)": income, "Loan (L)": loan_amt,
        "Credit Score": credit_score, "EMI Ratio": emi_ratio,
        "Result": "🚨 Default Risk" if pred==1 else "✅ Safe",
        "Probability": f"{prob*100:.1f}%"
    })
if st.session_state.loan_history:
    st.subheader("🕓 Scoring History")
    st.dataframe(pd.DataFrame(st.session_state.loan_history))