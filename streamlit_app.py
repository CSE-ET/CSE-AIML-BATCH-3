import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import os
from datetime import datetime
from diabetes_prediction_model import DiabetesPredictionModel

# Page configuration
st.set_page_config(
    page_title="🩺 Diabetes Prediction System",
    page_icon="Hospital",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling 
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .prediction-result {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .diabetes-positive {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
    }
    .diabetes-negative {
        background-color: #e8f5e8;
        border-left: 4px solid #4caf50;
    }
    .info-section {
        background-color: #f8fdff;
        padding: 1.8rem;
        border-radius: 15px;
        border-left: 6px solid #1976d2;
        margin: 1.5rem 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
    }
    .ancient-box {
        background-color: #fff8e1;
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 5px solid #ff8f00;
        margin: 1rem 0;
        font-style: italic;
        color: #5d4037;
    }
    .remedy-box {
        background-color: #e8f5e9;
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 5px solid #43a047;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load the diabetes dataset"""
    return pd.read_csv('diabetes.csv')

@st.cache_resource
def load_or_train_model():
    """Load existing model or train a new one"""
    model = DiabetesPredictionModel()
    
    if os.path.exists('diabetes_model.pkl'):
        model.load_model()
        st.success("Pre-trained model loaded successfully!✅")
    else:
        with st.spinner("Training models... This may take a few minutes."):
            model.load_data()
            model.preprocess_data()
            model.train_models()
            model.save_model()
        st.success("Models trained and saved successfully!")
    
    return model


def show_home_page(data, model):
    st.header(" 🩺 Welcome to Diabetes Prediction System")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Records", len(data))
    
    with col2:
        diabetes_count = data['Outcome'].sum()
        st.metric("Diabetes Cases", diabetes_count)
    
    with col3:
        no_diabetes_count = len(data) - diabetes_count
        st.metric("Non-Diabetes Cases", no_diabetes_count)
    
    st.markdown("---")
    
    st.subheader(" 📑 Dataset Overview")
    st.write("This dataset contains medical information for diabetes prediction including:")
    
    feature_descriptions = {
        'Pregnancies': 'Number of times pregnant',
        'Glucose': 'Plasma glucose concentration (mg/dL)',
        'BloodPressure': 'Diastolic blood pressure (mm Hg)',
        'SkinThickness': 'Triceps skin fold thickness (mm)',
        'Insulin': '2-Hour serum insulin (mu U/ml)',
        'BMI': 'Body mass index (weight in kg/(height in m)²)',
        'DiabetesPedigreeFunction': 'Diabetes pedigree function',
        'Age': 'Age in years',
        'Outcome': 'Target variable (0 = No diabetes, 1 = Diabetes)'
    }
    
    for feature, description in feature_descriptions.items():
        st.write(f"• **{feature}**: {description}")
    
    st.markdown("---")
    
    st.subheader(" 👾 Model Information")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(f"**Best Model: Random Forest**")
        st.write(f"**Accuracy: 84.2 %**")
    
    with col2:
        st.write("**Available Models:**")
        st.write("• SVM")
        st.write("• RANDOM FOREST")
        st.write("• NAIVE BAYES")
        st.write("• DECISION TREES")
    
    st.markdown("---")
    
    st.subheader("🚀 Quick Prediction Example")
    st.write("Try our prediction system with sample data:")
    
    if st.button("Run Sample Prediction"):
        sample_features = [6, 148, 72, 35, 0, 33.6, 0.627, 50]
        result = model.predict_diabetes(sample_features)
        
        st.write("**Sample Patient Data:**")
        st.write(f"Pregnancies: 6, Glucose: 148, Blood Pressure: 72, Skin Thickness: 35")
        st.write(f"Insulin: 0, BMI: 33.6, Diabetes Pedigree: 0.627, Age: 50")
        
        if result['prediction'] == 1:
            st.markdown(f'<div class="prediction-result diabetes-positive">', unsafe_allow_html=True)
            st.write(f"**Prediction: Diabetes Detected**")
            st.write(f"Confidence: {result['probability']:.2%}")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="prediction-result diabetes-negative">', unsafe_allow_html=True)
            st.write(f"**Prediction: No Diabetes Detected**")
            st.write(f"Confidence: {result['probability']:.2%}")
            st.markdown('</div>', unsafe_allow_html=True)

def show_data_analysis(data):
    st.header("📊 Data Analysis")
    
    st.subheader(" 📗 Basic Statistics")
    st.dataframe(data.describe())
    
    st.subheader("🔍 Missing Values Analysis")
    missing_data = data.isnull().sum()
    if missing_data.sum() == 0:
        st.success("✅ No missing values found in the dataset!")
    else:
        fig = px.bar(x=missing_data.index, y=missing_data.values, title="Missing Values Count")
        st.plotly_chart(fig)
    
    st.subheader(" 🎯 Target Variable Distribution")
    col1, col2 = st.columns(2)
    
    with col1:
        outcome_counts = data['Outcome'].value_counts()
        fig = px.pie(values=outcome_counts.values, names=['No Diabetes', 'Diabetes'],
                    title="Diabetes Outcome Distribution")
        st.plotly_chart(fig)
    
    with col2:
        fig = px.bar(x=['No Diabetes', 'Diabetes'], y=outcome_counts.values,
                    title="Diabetes Outcome Count")
        st.plotly_chart(fig)
    
    st.subheader(" 📊 Feature Distributions")
    
    numeric_features = data.select_dtypes(include=[np.number]).columns.tolist()
    selected_features = st.multiselect(
        "Select features to visualize:",
        numeric_features,
        default=numeric_features[:4]
    )
    
    if selected_features:
        fig = make_subplots(rows=len(selected_features), cols=1, 
                           subplot_titles=selected_features)
        
        for i, feature in enumerate(selected_features, 1):
            fig.add_trace(
                go.Histogram(x=data[feature], name=feature),
                row=i, col=1
            )
        
        fig.update_layout(height=200*len(selected_features), 
                         title_text="Feature Distributions")
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("🔗 Correlation Matrix")
    correlation_matrix = data.corr()
    
    fig = px.imshow(correlation_matrix, 
                    title="Feature Correlation Matrix",
                    color_continuous_scale='RdBu')
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("🎯 Correlation with Target Variable")
    target_correlations = correlation_matrix['Outcome'].sort_values(ascending=False)
    
    fig = px.bar(x=target_correlations.index, y=target_correlations.values,
                title="Feature Correlation with Diabetes Outcome")
    st.plotly_chart(fig)

def show_prediction_page(model):
    st.header("🔮 Diabetes Prediction")
    
    st.write("Enter patient information to predict diabetes risk:")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=0)
            glucose = st.number_input("Glucose Level (mg/dL)", min_value=0, max_value=300, value=120)
            blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=80)
            skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)
        
        with col2:
            insulin = st.number_input("Insulin Level (mu U/ml)", min_value=0, max_value=1000, value=80)
            bmi = st.number_input("BMI (kg/m²)", min_value=0.0, max_value=100.0, value=25.0, step=0.1)
            diabetes_pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
            age = st.number_input("Age (years)", min_value=0, max_value=120, value=30)
        
        submitted = st.form_submit_button("Predict Diabetes Risk")
    
    if submitted:
        st.session_state.last_inputs = {
            'pregnancies': pregnancies,
            'glucose': glucose,
            'blood_pressure': blood_pressure,
            'skin_thickness': skin_thickness,
            'insulin': insulin,
            'bmi': bmi,
            'diabetes_pedigree': diabetes_pedigree,
            'age': age
        }

        features = {
            'Pregnancies': pregnancies,
            'Glucose': glucose,
            'BloodPressure': blood_pressure,
            'SkinThickness': skin_thickness,
            'Insulin': insulin,
            'BMI': bmi,
            'DiabetesPedigreeFunction': diabetes_pedigree,
            'Age': age
        }
        
        try:
            result = model.predict_diabetes(features)
            st.session_state.last_result = result
            
            st.markdown("---")
            st.subheader("📋 Patient Information")
            
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Pregnancies:** {pregnancies}")
                st.write(f"**Glucose:** {glucose} mg/dL")
                st.write(f"**Blood Pressure:** {blood_pressure} mm Hg")
                st.write(f"**Skin Thickness:** {skin_thickness} mm")
            with col2:
                st.write(f"**Insulin:** {insulin} mu U/ml")
                st.write(f"**BMI:** {bmi} kg/m²")
                st.write(f"**Diabetes Pedigree:** {diabetes_pedigree}")
                st.write(f"**Age:** {age} years")
            
            st.markdown("---")
            st.subheader("Prediction Results")
            
            if result['prediction'] == 1:
                st.markdown('<div class="prediction-result diabetes-positive">', unsafe_allow_html=True)
                st.markdown("### DIABETES RISK DETECTED")
                st.markdown(f"**Confidence:** {result['probability']:.2%}")
                st.markdown(f"**Diabetes Probability:** {result['diabetes_probability']:.2%}")
                st.markdown(f"**No Diabetes Probability:** {result['no_diabetes_probability']:.2%}")
                st.markdown("</div>", unsafe_allow_html=True)
                st.warning("Recommendation: Please consult with a healthcare professional for further evaluation and testing.")
            else:
                st.markdown('<div class="prediction-result diabetes-negative">', unsafe_allow_html=True)
                st.markdown("### NO DIABETES RISK DETECTED")
                st.markdown(f"**Confidence:** {result['probability']:.2%}")
                st.markdown(f"**Diabetes Probability:** {result['diabetes_probability']:.2%}")
                st.markdown(f"**No Diabetes Probability:** {result['no_diabetes_probability']:.2%}")
                st.markdown("</div>", unsafe_allow_html=True)
                st.success("Recommendation: Continue maintaining a healthy lifestyle with regular check-ups.")
            
            st.subheader("📊 Probability Distribution")
            fig = go.Figure(data=[
                go.Bar(x=['No Diabetes', 'Diabetes'], 
                      y=[result['no_diabetes_probability'], result['diabetes_probability']],
                      marker_color=['#4caf50', '#f44336'])
            ])
            fig.update_layout(title="Prediction Probabilities", yaxis_title="Probability")
            st.plotly_chart(fig)
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")

# === REMAINING FEATURES (Medication Reminder & Exercise Recommendations) ===
if 'medication_reminders' not in st.session_state:
    st.session_state.medication_reminders = []

def medication_reminder_page():
    st.header(" 💊 Medication Reminder")
    st.write("Set reminders for your diabetes medications")

    with st.form("add_reminder"):
        med_name = st.text_input("Medication Name", placeholder="e.g., Metformin")
        dosage = st.text_input("Dosage", placeholder="e.g., 500mg")
        time = st.time_input("Reminder Time", value=datetime.now().time())
        submitted = st.form_submit_button("Add Reminder")

        if submitted and med_name:
            reminder = {
                "name": med_name,
                "dosage": dosage,
                "time": time.strftime("%I:%M %p"),
                "added": datetime.now().strftime("%Y-%m-%d")
            }
            st.session_state.medication_reminders.append(reminder)
            st.success(f"Reminder set: {med_name} {dosage} at {time.strftime('%I:%M %p')}")

    if st.session_state.medication_reminders:
        st.subheader("✍️ Your Reminders")
        for i, r in enumerate(st.session_state.medication_reminders):
            with st.expander(f"{r['name']} - {r['dosage']} at {r['time']}"):
                st.write(f"Added on: {r['added']}")
                if st.button("Remove", key=f"del_{i}"):
                    st.session_state.medication_reminders.pop(i)
                    st.rerun()
    else:
        st.info("No reminders set yet.")

def exercise_recommendations_page():
    st.header(" 🏃‍➡️ Exercise Recommendations")
    
    if not hasattr(st.session_state, 'last_result') or not hasattr(st.session_state, 'last_inputs'):
        st.warning("Please make a prediction first in the 'Make Prediction' tab.")
        return
    
    bmi = st.session_state.last_inputs['bmi']
    age = st.session_state.last_inputs['age']
    has_diabetes = st.session_state.last_result['prediction'] == 1

    st.write(f"**Your BMI:** {bmi:.1f} | **Age:** {age} years")
    
    if bmi < 18.5:
        bmi_status = "Underweight"
    elif bmi < 25:
        bmi_status = "Normal"
    elif bmi < 30:
        bmi_status = "Overweight"
    else:
        bmi_status = "Obese"

    st.write(f"**BMI Category:** {bmi_status}")

    st.markdown("### Personalized Exercise Plan")
    
    if has_diabetes:
        st.error("High Diabetes Risk – Exercise is critical!")
        st.write("- **150+ minutes** of moderate exercise per week")
        st.write("- Brisk walking, swimming, cycling recommended")
        st.write("- Strength training 2–3 times/week")
    else:
        st.success("Low Risk – Great job maintaining health!")
        st.write("- Continue 30+ minutes of daily activity")
    
    if bmi >= 25:
        st.write("- Focus on **cardio + strength training** for weight management")
    
    if age > 50:
        st.write("- Include **yoga, stretching, balance exercises**")
        st.write("- Avoid high-impact activities")

    st.info("Tip: Even 10-minute walks after meals help lower blood sugar!")


def diabetes_information_page():
    st.markdown("<h1 style='text-align:center; color:#c2185b;'>📚 Understanding Diabetes: Ancient Wisdom Meets AI-Powered Prevention</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; font-size:1.3rem; color:#555;'>Ancient Wisdom Meets Modern Science</ Select", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### What is Diabetes?")
    st.write("""
    Diabetes (called **Madhumeha** in Ayurveda) is a condition where the body cannot properly regulate blood sugar due to insufficient insulin or insulin resistance.  
    In ancient times, it was known as **"honey urine disease"** because ants were attracted to the sweet urine of affected people.
    """)

    st.markdown("### Types of Diabetes")
    st.write("""
    • **Type 1 Diabetes** – Body does not produce insulin (autoimmune)  
    • **Type 2 Diabetes** – Most common (90%), body resists insulin  
    • **Gestational Diabetes** – Occurs during pregnancy  
    • **Prediabetes** – Early stage, reversible with lifestyle changes
    """)





    st.markdown("<div class='info-section'>", unsafe_allow_html=True)
    st.markdown("### Traditional Diagnosis Methods")
    st.markdown("""
    <div class='remedy-box'><b>Fasting Blood Sugar Test</b> – After 8+ hours of fasting</div>
    <div class='remedy-box'><b>Oral Glucose Tolerance Test (OGTT)</b> – Drink glucose solution, test after 2 hours</div>
    <div class='remedy-box'><b>HbA1c Test</b> – Average blood sugar over 2–3 months</div>
    <div class='remedy-box'><b>Urine Sugar Test</b> – Historical method (less common today)</div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)




    st.markdown("<div class='info-section'>", unsafe_allow_html=True)
    st.markdown("### Ancient Signs of Diabetes (From Ayurveda & Traditional Medicine)")
    st.markdown("""
    <div class='ancient-box'>Ants gathering around urine → Classic sign (urine tastes sweet)</div>
    <div class='ancient-box'>White lines or ridges on fingernails (Beau's lines)</div>
    <div class='ancient-box'>Excessive thirst even after drinking water</div>
    <div class='ancient-box'>Frequent urination, especially at night</div>
    <div class='ancient-box'>Dry, itchy skin (especially on legs and feet)</div>
    <div class='ancient-box'>Slow-healing wounds or frequent infections</div>
    <div class='ancient-box'>Unexplained weight loss despite eating normally</div>
    <div class='ancient-box'>Sweet or fruity smell in breath</div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='info-section'>", unsafe_allow_html=True)
    st.markdown("### Trusted Natural Home Remedies (Ayurvedic & Time-Tested)")
    st.markdown("""
    <div class='remedy-box'>**Bitter Gourd (Karela)** – Drink 30ml juice daily on empty stomach</div>
    <div class='remedy-box'>**Fenugreek Seeds (Methi)** – Soak 1 tsp overnight, drink water + eat seeds</div>
    <div class='remedy-box'>**Indian Gooseberry (Amla)** – High in Vitamin C, improves insulin sensitivity</div>
    <div class='remedy-box'>**Jamun Seed Powder** – 1 tsp daily with water</div>
    <div class='remedy-box'>**Cinnamon (Dalchini)** – ½ tsp in warm water daily</div>
    <div class='remedy-box'>**Neem Leaves** – Chew 4–5 fresh leaves daily</div>
    <div class='remedy-box'>**Okra (Ladyfinger) Water** – Soak cut okra overnight, drink in morning</div>
    <div class='remedy-box'>**Turmeric + Amla Powder** – Ancient anti-diabetic combination</div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)



    st.markdown("<div class='info-section'>", unsafe_allow_html=True)
    st.markdown("### 🧘‍♀️ Yoga & Pranayama for Diabetes Control")
    st.markdown("""
    <div class='remedy-box'><b>Recommended Asanas:</b> Surya Namaskar (5 rounds daily), Paschimottanasana, Ardha Matsyendrasana, Dhanurasana</div>
    <div class='remedy-box'><b>Pranayama:</b> Kapalbhati (5 minutes daily), Anulom Vilom (10 minutes daily)</div>
    <div class='remedy-box'><b>Benefits:</b> Stimulates pancreas, reduces stress, improves insulin sensitivity</div>
    <div class='remedy-box'><b>Best Time:</b> Early morning on empty stomach</div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)




    st.markdown("<div class='info-section'>", unsafe_allow_html=True)
    st.markdown("### 🥗 Ancient Indian Dietary Guidelines")
    st.markdown("""
    <div class='remedy-box'><b>Time Your Meals:</b> Eat before sunset, largest meal at noon</div>
    <div class='remedy-box'><b>Combine Wisely:</b> Never mix fruit with meals; eat alone as snack</div>
    <div class='remedy-box'><b>Seasonal Eating:</b> Bitter gourd in monsoon, jamun in summer</div>
    <div class='remedy-box'><b>Herbal Waters:</b> Drink methi/fenugreek water overnight daily</div>
    <div class='remedy-box'><b>Spice Synergy:</b> Always combine turmeric with black pepper</div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)




    st.markdown("<div class='info-section'>", unsafe_allow_html=True)
    st.markdown("### ⏰ Daily Routine (Dinacharya) for Prevention")
    st.markdown("""
    <div class='remedy-box'><b>Morning (5-7 AM):</b> Wake up, drink copper vessel water, 30-minute walk/yoga, herbal tea (cinnamon + turmeric)</div>
    <div class='remedy-box'><b>Daytime:</b> Eat largest meal between 12-2 PM, include bitter vegetables</div>
    <div class='remedy-box'><b>Evening:</b> Light dinner before 8 PM, 10-minute meditation, warm water with cinnamon at bedtime</div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)



    # st.markdown("### Ancient Lifestyle Wisdom")
    # st.success("""
    # • Walk 100 steps after every meal (Ayurvedic "Shatapavali")  
    # • Avoid sleeping during the day  
    # • Eat only when truly hungry  
    # • Include all six tastes: sweet, sour, salty, bitter, pungent, astringent  
    # • Practice yoga: Surya Namaskar, Paschimottanasana, Dhanurasana  
    # • Drink water from copper or earthen pots
    # """)



    st.markdown("<div class='info-section'>", unsafe_allow_html=True)
    st.markdown("### 🍃 Ancient Lifestyle Wisdom")
    st.markdown("""
    <div class='remedy-box'><b>Post-Meal Walk:</b> Walk 100 steps after every meal (Ayurvedic "Shatapavali")</div>
    <div class='remedy-box'><b>Sleep Discipline:</b> Avoid sleeping during daytime hours</div>
    <div class='remedy-box'><b>Mindful Eating:</b> Eat only when truly hungry, not by the clock</div>
    <div class='remedy-box'><b>Six Tastes:</b> Include all six tastes in meals: sweet, sour, salty, bitter, pungent, astringent</div>
    <div class='remedy-box'><b>Daily Yoga:</b> Practice Surya Namaskar, Paschimottanasana, Dhanurasana</div>
    <div class='remedy-box'><b>Water Wisdom:</b> Drink water stored in copper or earthen pots</div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)



    st.markdown("<div class='info-section'>", unsafe_allow_html=True)
    st.markdown("### 🔬 Warning Signs Often Ignored")
    st.markdown("""
    <div class='remedy-box'><b>Skin Changes:</b> Dark patches on neck/armpits (Acanthosis Nigricans)</div>
    <div class='remedy-box'><b>Oral Health:</b> Frequent gum infections, bad breath</div>
    <div class='remedy-box'><b>Infections:</b> Recurrent yeast infections, slow-healing wounds</div>
    <div class='remedy-box'><b>Energy Levels:</b> Excessive daytime sleepiness, chronic fatigue</div>
    <div class='remedy-box'><b>Mood Changes:</b> Unexplained irritability, mood swings</div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


    st.markdown("---")  # Optional horizontal line for separation

    st.markdown("""
    <div style="background-color:#f0f8ff; padding:25px; border-radius:12px; border-left:5px solid #4CAF50; margin-top:30px;">
        <h4 style="color:#2E7D32; text-align:center; font-style:italic;">💚 A Message of Hope</h4>
        <p style="text-align:center; font-size:18px; color:#333; line-height:1.6;">
            <b>"Your health is not a destination, but a daily journey.<br>
            Today's small step—whether a walk, a mindful meal, or checking your risk—<br>
            is your victory over tomorrow's worry."</b>
        </p>
        <p style="text-align:center; color:#666; font-size:14px; margin-top:10px;">
            – Inspired by Ancient & Modern Wisdom
        </p>
    </div>
    """, unsafe_allow_html=True)



    st.warning("These traditional signs and remedies have been used for thousands of years in Ayurveda. Always consult a doctor before making major changes.")









# === MAIN FUNCTION (With Diabetes Information added) ===
def main():
    st.markdown('<h1 class="main-header">🏥 Diabetes Prediction System</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    try:
        data = load_data()
        model = load_or_train_model()
    except Exception as e:
        st.error(f"Error loading data or model: {str(e)}")
        st.info("Please ensure 'diabetes.csv' is in the current directory.")
        return
    
    st.sidebar.title("Navigation 🧭")
    page = st.sidebar.selectbox(
        "Choose a page:",
        [
            "Home 🏠", 
            "Data Analysis 📊", 
            "Make Prediction 📈",
            "Medication Reminder 💊",
            "Exercise Recommendations 👣",
            "Diabetes Information 💉"  
        ]
    )
    
    if page == "Home 🏠":
        show_home_page(data, model)
    elif page == "Data Analysis 📊":
        show_data_analysis(data)
    elif page == "Make Prediction 📈":
        show_prediction_page(model)
    elif page == "Medication Reminder 💊":
        medication_reminder_page()
    elif page == "Exercise Recommendations 👣":
        exercise_recommendations_page()
    elif page == "Diabetes Information 💉":
        diabetes_information_page()

if __name__ == "__main__":
    main()