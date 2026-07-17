import streamlit as st
import pandas as pd
import plotly.express as px
import joblib


# Page Setting


st.set_page_config(
    page_title="Employee Attrition Dashboard",
    page_icon="👨‍💼",
    layout="wide"
)

# Load Files

df = pd.read_csv(
    r"E:\data science project\IBM HR Analytics Employee Attrition & Performance\dataset\clean_new_employee_attrition.csv"
)

model = joblib.load(
    r"E:\data science project\IBM HR Analytics Employee Attrition & Performance\attrition_model.pkl"
)

scaler = joblib.load(
    r"E:\data science project\IBM HR Analytics Employee Attrition & Performance\scaler.pkl"
)

encoders = joblib.load(
    r"E:\data science project\IBM HR Analytics Employee Attrition & Performance\label_encoders.pkl"
)


# Sidebar


st.sidebar.image(
    "https://img.icons8.com/color/96/conference-call.png",
    width=80
)

st.sidebar.title("HR Analytics")

st.sidebar.write("Employee Attrition Prediction")



page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Prediction",
        "Analytics",
        "Model",
        "About"
    ]
)



# Dark Theme CSS


st.markdown("""
<style>

/* Main Background */
.stApp{
    background-color:#0E1117;
    color:white;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background:#161B22;
}

/* Metric Cards */
div[data-testid="metric-container"]{
    background:#1F2937;
    border:1px solid #374151;
    border-radius:12px;
    padding:15px;
}

/* Buttons */
.stButton>button{
    background:#2563EB;
    color:white;
    border-radius:8px;
    border:none;
    font-weight:bold;
}

.stButton>button:hover{
    background:#1D4ED8;
    color:white;
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stSelectbox,
.stSlider{
    border-radius:8px;
}

</style>
""", unsafe_allow_html=True)

# Dashboard

if page == "Dashboard":

    st.title("👨‍💼 Employee Attrition Dashboard")

    st.info(
        "Predict whether an employee is likely to Stay or Leave using Machine Learning."
    )

    total = len(df)
    stay = len(df[df["Attrition"]=="No"])
    leave = len(df[df["Attrition"]=="Yes"])

    c1,c2,c3 = st.columns(3)

    c1.metric("👨 Total Employees", total)
    c2.metric("✅ Employees Stay", stay)
    c3.metric("❌ Employees Left", leave)

    st.markdown("---")

    col1,col2 = st.columns(2)

    with col1:

        fig = px.pie(
            df,
            names="Attrition",
            title="Employee Attrition",
            hole=0.5,
            color="Attrition",
            color_discrete_map={
                "Yes":"red",
                "No":"green"
            }
        )

        st.plotly_chart(fig,use_container_width=True)

    with col2:

        dep = df["Department"].value_counts().reset_index()

        dep.columns=["Department","Employees"]

        fig = px.bar(
            dep,
            x="Department",
            y="Employees",
            color="Department",
            title="Department Distribution",
            text="Employees"
        )

        st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")

    fig = px.histogram(
        df,
        x="Age",
        nbins=20,
        title="Age Distribution",
        color="Attrition"
    )

    st.plotly_chart(fig,use_container_width=True)
# ==========================
# Prediction
# ==========================

elif page == "Prediction":

    st.title("🔮 Employee Attrition Prediction")

    st.write("Fill the employee details below and click Predict.")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        age = st.slider("Age", 18, 60, 30)

        gender = st.selectbox(
            "Gender",
            encoders["Gender"].classes_
        )

        department = st.selectbox(
            "Department",
            encoders["Department"].classes_
        )

        jobrole = st.selectbox(
            "Job Role",
            encoders["JobRole"].classes_
        )

        business = st.selectbox(
            "Business Travel",
            encoders["BusinessTravel"].classes_
        )

        marital = st.selectbox(
            "Marital Status",
            encoders["MaritalStatus"].classes_
        )

        overtime = st.selectbox(
            "Over Time",
            encoders["OverTime"].classes_
        )

    with col2:

        education = st.slider("Education", 1, 5, 3)

        income = st.number_input(
            "Monthly Income",
            min_value=1000,
            max_value=50000,
            value=5000
        )

        distance = st.slider(
            "Distance From Home",
            1,
            30,
            5
        )

        total_years = st.slider(
            "Total Working Years",
            0,
            40,
            10
        )

        years_company = st.slider(
            "Years At Company",
            0,
            40,
            5
        )

        job_sat = st.slider(
            "Job Satisfaction",
            1,
            4,
            3
        )

        worklife = st.slider(
            "Work Life Balance",
            1,
            4,
            3
        )

        env = st.slider(
            "Environment Satisfaction",
            1,
            4,
            3
        )

        involvement = st.slider(
            "Job Involvement",
            1,
            4,
            3
        )

    st.markdown("---")

    if st.button("🚀 Predict Attrition", use_container_width=True):

        sample = pd.DataFrame({

            "Age":[age],
            "Gender":[encoders["Gender"].transform([gender])[0]],
            "Department":[encoders["Department"].transform([department])[0]],
            "JobRole":[encoders["JobRole"].transform([jobrole])[0]],
            "BusinessTravel":[encoders["BusinessTravel"].transform([business])[0]],
            "DistanceFromHome":[distance],
            "Education":[education],
            "EnvironmentSatisfaction":[env],
            "JobInvolvement":[involvement],
            "JobSatisfaction":[job_sat],
            "MaritalStatus":[encoders["MaritalStatus"].transform([marital])[0]],
            "MonthlyIncome":[income],
            "OverTime":[encoders["OverTime"].transform([overtime])[0]],
            "TotalWorkingYears":[total_years],
            "WorkLifeBalance":[worklife],
            "YearsAtCompany":[years_company]

        })

        sample = sample[scaler.feature_names_in_]

        sample = scaler.transform(sample)

        prediction = model.predict(sample)

        probability = model.predict_proba(sample)

        stay = probability[0][0] * 100
        leave = probability[0][1] * 100

        st.markdown("---")

        if prediction[0] == 1:

            st.error("❌ Employee is Likely to Leave")

            st.snow()

        else:

            st.success("✅ Employee is Likely to Stay")

            st.balloons()

        c1, c2 = st.columns(2)

        with c1:
            st.metric("Stay Probability", f"{stay:.2f}%")

        with c2:
            st.metric("Leave Probability", f"{leave:.2f}%")

        st.progress(int(max(stay, leave)))

        st.markdown("---")

        st.subheader("📋 Employee Summary")

        st.write(f"**👤 Age:** {age}")
        st.write(f"**🏢 Department:** {department}")
        st.write(f"**💼 Job Role:** {jobrole}")
        st.write(f"**💰 Monthly Income:** ₹{income}")
        st.write(f"**⏳ Total Working Years:** {total_years}")
        st.write(f"**🏠 Years At Company:** {years_company}")
# ==========================
# Analytics
# ==========================

elif page == "Analytics":

    st.title("📊 Employee Analytics")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            df,
            x="Department",
            color="Attrition",
            title="Department vs Attrition",
            barmode="group"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.scatter(
            df,
            x="Age",
            y="MonthlyIncome",
            color="Attrition",
            title="Age vs Monthly Income"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    fig = px.box(
        df,
        x="Department",
        y="MonthlyIncome",
        color="Department",
        title="Department vs Monthly Income"
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================
# Model
# ==========================

elif page == "Model":

    st.title("🤖 Model Information")

    col1, col2 = st.columns(2)

    col1.metric("Algorithm", "Random Forest")
    col2.metric("Features", "16")

    st.markdown("---")

    st.subheader("Project Details")

    st.info("""
✅ Dataset : IBM HR Analytics

✅ Target : Attrition

✅ Feature Scaling : StandardScaler

✅ Encoding : LabelEncoder

✅ Prediction :

0 → Employee Stay

1 → Employee Leave
""")
    st.subheader("Project Benefits")
    ("""
✅ Benefits of the Project
\n*Helps HR departments identify employees who are likely to leave the organization.
\n*Reduces employee turnover by enabling early intervention.
\n*Saves recruitment, hiring, and training costs.
\n*Supports data-driven decision-making using Machine Learning.
\n*Provides quick and accurate predictions based on employee information.
\n*Improves workforce planning and employee retention strategies.
\n*Offers an interactive and user-friendly dashboard for easy analysis.
\n*Assists organizations in improving employee satisfaction and overall productivity.
""")
    st.subheader("Project Conclusion")
    ("""
✅ Conclusion

The Employee Attrition Prediction System is a Machine Learning-based application that predicts whether
an employee is likely to stay with or leave the organization. By analyzing important employee-related factors
such as age, job role, income, work experience, and job satisfaction, the system provides accurate predictions
to support HR decision-making. The Streamlit-based interactive dashboard makes the application simple, fast,
and easy to use. This project demonstrates how Machine Learning and Data Analytics can help organizations 
reduce employee attrition, improve workforce management, and make informed business decisions.

""")
    st.subheader("Features Used")

    features = pd.DataFrame({

        "Features":[

            "Age",
            "Gender",
            "Department",
            "JobRole",
            "BusinessTravel",
            "DistanceFromHome",
            "Education",
            "EnvironmentSatisfaction",
            "JobInvolvement",
            "JobSatisfaction",
            "MaritalStatus",
            "MonthlyIncome",
            "OverTime",
            "TotalWorkingYears",
            "WorkLifeBalance",
            "YearsAtCompany"

        ]

    })

    st.dataframe(features, use_container_width=True)


# ==========================
# About
# ==========================

elif page == "About":

    st.title("ℹ About Project")

    st.success("Employee Attrition Prediction System")

    st.write("""
This project predicts whether an employee is likely to leave the company using Machine Learning.

### Technologies Used

• Python

• Pandas

• Scikit-Learn

• Streamlit

• Plotly Express

### Machine Learning Model

• Random Forest Classifier

### Dataset

IBM HR Analytics Employee Attrition Dataset

### Developed By

👨‍💻 Garvit Sardana

MCA Student

Kurukshetra University
""")

    st.markdown("---")

    st.caption("© 2026 Employee Attrition Prediction System")
# ==================================================
# EXTRA FEATURES (PART-4)

