import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

# PAGE CONFIG
st.set_page_config(
    page_title="Employee Attrition Analytics",
    page_icon="📊",
    layout="wide"
)

# CSS
with open("style.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# LOAD FILES
model = pickle.load(open("attrition_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

df = pd.read_csv("employees.csv")
importance = pd.read_csv("feature_importance.csv")
columns = pd.read_csv("columns.csv").iloc[:, 0].tolist()

# SIDEBAR
st.sidebar.title("📊 HR Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analytics",
        "Prediction Tool",
        "Feature Importance",
        "About"
    ]
)

# ==================================================
# DASHBOARD
# ==================================================
if page == "Dashboard":

    st.markdown("""
    <div class="title-container">
        <h1>Employee Attrition Analytics</h1>
        <hr>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Workforce Overview")

    total_employees = len(df)

    # Change this if Attrition is 0/1
    attrition_rate = (
        (df["Attrition"] == "Yes").mean()
        * 100
    )

    avg_income = int(df["MonthlyIncome"].mean())

    avg_tenure = round(
        df["YearsAtCompany"].mean(),
        1
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Employees", total_employees)
    col2.metric("Attrition Rate", f"{attrition_rate:.1f}%")
    col3.metric("Avg Income", avg_income)
    col4.metric("Avg Tenure", avg_tenure)

    st.write("")

    c1, c2 = st.columns(2)

    with c1:
        fig = px.pie(
            df,
            names="Attrition",
            title="Attrition Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with c2:
        fig = px.histogram(
            df,
            x="Department",
            color="Attrition",
            barmode="group",
            title="Department-wise Attrition"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# ==================================================
# ANALYTICS
# ==================================================
elif page == "Analytics":

    st.markdown("""
    <div class="title-container">
        <h1>Analytics Dashboard</h1>
        <hr>
    </div>
    """, unsafe_allow_html=True)

    fig1 = px.histogram(
        df,
        x="OverTime",
        color="Attrition",
        barmode="group",
        title="Overtime vs Attrition"
    )

    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.box(
        df,
        x="Attrition",
        y="MonthlyIncome",
        title="Monthly Income vs Attrition"
    )

    st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.box(
        df,
        x="Attrition",
        y="YearsAtCompany",
        title="Years At Company vs Attrition"
    )

    st.plotly_chart(fig3, use_container_width=True)

    fig4 = px.histogram(
        df,
        x="JobSatisfaction",
        color="Attrition",
        barmode="group",
        title="Job Satisfaction vs Attrition"
    )

    st.plotly_chart(fig4, use_container_width=True)

# ==================================================
# PREDICTION TOOL
# ==================================================
elif page == "Prediction Tool":

    st.markdown("""
    <div class="title-container">
        <h1>Attrition Prediction Tool</h1>
        <hr>
    </div>
    """, unsafe_allow_html=True)

    st.write(
    "Enter employee information below."
)

# -----------------------------------
# INPUT FORM
# -----------------------------------

    col1, col2 = st.columns(2)

    with col1:

        age = st.slider(
            "Age",
            min_value=18,
            max_value=60,
            value=30
        )

        monthly_income = st.number_input(
            "Monthly Income",
            min_value=1000,
            max_value=25000,
            value=5000
        )

        distance = st.slider(
            "Distance From Home",
            min_value=1,
            max_value=30,
            value=5
        )

        overtime = st.selectbox(
            "OverTime",
            ["No", "Yes"]
        )

    with col2:

        job_satisfaction = st.selectbox(
            "Job Satisfaction",
            [1, 2, 3, 4]
        )

        total_working_years = st.slider(
            "Total Working Years",
            min_value=0,
            max_value=40,
            value=5
        )

        years_at_company = st.slider(
            "Years At Company",
            min_value=0,
            max_value=40,
            value=3
        )

        marital_status = st.selectbox(
            "Marital Status",
            ["Single", "Married", "Divorced"]
        )

        business_travel = st.selectbox(
            "Business Travel",
            [
                "Non-Travel",
                "Travel_Rarely",
                "Travel_Frequently"
            ]
        )

    st.write("")

    # -----------------------------------
    # PREDICT BUTTON
    # -----------------------------------

    if st.button("Predict Attrition Risk"):

        input_data = pd.DataFrame(
            0,
            index=[0],
            columns=columns
        )

        # Important Features

        input_data["Age"] = age
        input_data["MonthlyIncome"] = monthly_income
        input_data["DistanceFromHome"] = distance
        input_data["JobSatisfaction"] = job_satisfaction
        input_data["TotalWorkingYears"] = total_working_years
        input_data["YearsAtCompany"] = years_at_company

        # Overtime

        if overtime == "Yes":
            input_data["OverTime_Yes"] = 1

        # Marital Status

        if marital_status == "Married":
            input_data["MaritalStatus_Married"] = 1

        elif marital_status == "Single":
            input_data["MaritalStatus_Single"] = 1

        # Business Travel

        if business_travel == "Travel_Frequently":
            input_data["BusinessTravel_Travel_Frequently"] = 1

        elif business_travel == "Travel_Rarely":
            input_data["BusinessTravel_Travel_Rarely"] = 1

        # Scale Input

        scaled_data = scaler.transform(
            input_data
        )

        # Prediction

        prediction = model.predict(
            scaled_data
        )

        probability = model.predict_proba(
            scaled_data
        )[0][1]

        st.write("---")

        st.subheader(
            "Prediction Results"
        )

        metric_col1, metric_col2 = st.columns(2)

        with metric_col1:

            st.metric(
                label="Attrition Probability",
                value=f"{probability:.2%}"
            )

            st.progress(
                float(probability)
            )

        with metric_col2:

            if prediction[0] == 1:

                st.error(
                    "🔴 High Attrition Risk"
                )

            else:

                st.success(
                    "🟢 Low Attrition Risk"
                )

        # -----------------------------------
        # RECOMMENDATIONS
        # -----------------------------------

        st.write("")

        if probability >= 0.60:

            st.warning("""
    ### Recommended HR Actions

    • Schedule a retention discussion

    • Review workload and overtime

    • Reassess compensation package

    • Improve work-life balance

    • Explore internal growth opportunities
            """)

        elif probability >= 0.30:

            st.info("""
    ### Moderate Risk

    • Monitor employee satisfaction

    • Conduct periodic check-ins

    • Review engagement levels
            """)

        else:

            st.success("""
    ### Low Risk

    Employee currently shows
    a low probability of attrition.
            """)

# ==================================================
# FEATURE IMPORTANCE
# ==================================================
elif page == "Feature Importance":

    st.markdown("""
    <div class="title-container">
        <h1>Feature Importance</h1>
        <hr>
    </div>
    """, unsafe_allow_html=True)

    top_features = (
        importance
        .sort_values(
            by="Importance",
            ascending=False
        )
        .head(10)
    )

    fig = px.bar(
        top_features,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top Factors Affecting Attrition"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ==================================================
# ABOUT
# ==================================================
elif page == "About":

    st.markdown("""
    <div class="title-container">
        <h1>About Project</h1>
        <hr>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### Employee Attrition Analytics System

    This project uses Machine Learning
    to predict employee attrition risk.

    ### Dataset

    IBM HR Analytics Dataset

    ### Models Used

    - Logistic Regression
    - Decision Tree
    - Random Forest

    ### Best Performing Model

    Logistic Regression

    ### Developed By

    Ananya Choudhury
    """)

# FOOTER
st.markdown("""
<div class="footer">
Built by <b>Ananya Choudhury</b><br>
Machine Learning • Streamlit • HR Analytics
</div>
""", unsafe_allow_html=True)