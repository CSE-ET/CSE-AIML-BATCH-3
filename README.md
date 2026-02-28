# 🏥 Diabetes Prediction System

A comprehensive machine learning system for diabetes risk prediction with an interactive web interface built using Streamlit.

## 🎯 Project Overview

This project implements a complete diabetes prediction system that analyzes patient data to predict diabetes risk. It includes:

- **Multiple Machine Learning Models**: Random Forest, Logistic Regression, SVM, XGBoost, and more
- **Interactive Web Interface**: User-friendly Streamlit application
- **Comprehensive Data Analysis**: Statistical analysis and visualizations
- **Real-time Predictions**: Instant diabetes risk assessment
- **Model Performance Comparison**: Detailed metrics and comparisons

## 📊 Dataset

The system uses the Pima Indians Diabetes Database containing 768 patient records with 8 features:

- **Pregnancies**: Number of times pregnant
- **Glucose**: Plasma glucose concentration (mg/dL)
- **BloodPressure**: Diastolic blood pressure (mm Hg)
- **SkinThickness**: Triceps skin fold thickness (mm)
- **Insulin**: 2-Hour serum insulin (mu U/ml)
- **BMI**: Body mass index (kg/m²)
- **DiabetesPedigreeFunction**: Diabetes pedigree function
- **Age**: Age in years
- **Outcome**: Target variable (0 = No diabetes, 1 = Diabetes)

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or download the project files**
2. **Navigate to the project directory**
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

#### Option 1: Web Interface (Recommended)
```bash
streamlit run streamlit_app.py
```
Then open your browser to `http://localhost:8501`

#### Option 2: Command Line
```bash
python diabetes_prediction_model.py
```

## 🎨 Features

### 🤖 Machine Learning Models
- **Random Forest**: Ensemble learning with 200 estimators
- **Logistic Regression**: Linear classification model
- **Support Vector Machine**: Kernel-based classification
- **Decision Tree**: Tree-based classification
- **Naive Bayes**: Probabilistic classifier
- **K-Nearest Neighbors**: Distance-based classification
- **XGBoost**: Gradient boosting framework

### 📊 Data Analysis
- **Statistical Summaries**: Descriptive statistics for all features
- **Data Visualization**: Interactive charts and graphs
- **Correlation Analysis**: Feature correlation matrices
- **Missing Value Handling**: Automatic imputation
- **Feature Distributions**: Histograms and box plots

### 🌐 Web Interface
- **Home Dashboard**: Overview and quick stats
- **Data Analysis**: Comprehensive data exploration
- **Model Performance**: Comparison of all models
- **Prediction Interface**: Interactive form for patient data
- **Feature Importance**: Analysis of key predictors

### 🔮 Prediction Features
- **Real-time Predictions**: Instant diabetes risk assessment
- **Probability Scores**: Confidence levels for predictions
- **Patient Information Display**: Organized patient data view
- **Recommendations**: Medical advice based on results
- **Visual Results**: Probability distribution charts

## 📁 Project Structure

```
diabetes_prediction/
│
├── diabetes_prediction_model.py    # Main ML model class
├── streamlit_app.py               # Streamlit web application
├── requirements.txt               # Python dependencies
├── diabetes.csv                   # Dataset file
├── diabetes_model.pkl             # Saved model (auto-generated)
├── README.md                      # Project documentation
└── WINDOWS_SETUP_GUIDE.md        # Detailed Windows setup guide
```

## 🏆 Model Performance

Based on the analysis, the best performing models are:

1. **Logistic Regression**: ~78.7% accuracy
2. **Random Forest**: ~76.4% accuracy
3. **Support Vector Machine**: ~74.8% accuracy
4. **Naive Bayes**: ~74.4% accuracy
5. **XGBoost**: ~72.4% accuracy
6. **Decision Tree**: ~71.7% accuracy
7. **K-Nearest Neighbors**: ~69.3% accuracy

## 🎯 Key Features

### Data Preprocessing
- **Missing Value Imputation**: Handles missing data intelligently
- **Feature Scaling**: Standardizes features for better model performance
- **Data Validation**: Ensures data quality and consistency

### Model Training
- **Cross-validation**: Robust model evaluation
- **Hyperparameter Optimization**: Optimized model parameters
- **Model Persistence**: Save and load trained models

### User Experience
- **Responsive Design**: Works on desktop and mobile
- **Intuitive Interface**: Easy-to-use web application
- **Real-time Feedback**: Instant predictions and results
- **Professional Styling**: Clean and modern UI

## 🔧 Technical Details

### Dependencies
- **numpy**: Numerical computing
- **pandas**: Data manipulation and analysis
- **scikit-learn**: Machine learning algorithms
- **xgboost**: Gradient boosting
- **streamlit**: Web application framework
- **plotly**: Interactive visualizations
- **matplotlib**: Static plotting
- **seaborn**: Statistical visualizations

### Architecture
- **Modular Design**: Separated ML logic and web interface
- **Object-Oriented**: Clean class-based implementation
- **Caching**: Efficient data and model loading
- **Error Handling**: Robust error management

## 📈 Usage Examples

### Making a Prediction
1. Navigate to "🔮 Make Prediction" in the web interface
2. Enter patient information:
   - Pregnancies: 6
   - Glucose: 148 mg/dL
   - Blood Pressure: 72 mm Hg
   - Skin Thickness: 35 mm
   - Insulin: 0 mu U/ml
   - BMI: 33.6 kg/m²
   - Diabetes Pedigree: 0.627
   - Age: 50 years
3. Click "Predict Diabetes Risk"
4. View results with confidence scores

### Data Analysis
1. Navigate to "📊 Data Analysis"
2. Explore statistical summaries
3. View correlation matrices
4. Analyze feature distributions
5. Examine missing value patterns

## 🛠️ Customization

### Adding New Models
```python
# In diabetes_prediction_model.py
from sklearn.ensemble import GradientBoostingClassifier

# Add to models dictionary
self.models['Gradient Boosting'] = GradientBoostingClassifier()
```

### Modifying Features
```python
# Update feature names
self.feature_names = ['Feature1', 'Feature2', ...]
```

### Custom Visualizations
```python
# Add custom plots in streamlit_app.py
import plotly.graph_objects as go
fig = go.Figure()
# Add your custom visualization
```

## 🔒 Important Notes

### Medical Disclaimer
⚠️ **This is a demonstration system and should not replace professional medical advice. Always consult healthcare professionals for medical decisions.**

### Data Privacy
- Patient data is processed locally
- No data is transmitted to external servers
- All predictions are made on your local machine

### Model Limitations
- Based on a specific dataset (Pima Indians)
- May not generalize to all populations
- Requires accurate input data for reliable predictions

## 🤝 Contributing

Contributions are welcome! Please feel free to:

1. **Report bugs** or issues
2. **Suggest new features**
3. **Improve documentation**
4. **Add new machine learning models**
5. **Enhance the user interface**

## 📚 References

- **Dataset**: Pima Indians Diabetes Database
- **Machine Learning**: Scikit-learn documentation
- **Web Framework**: Streamlit documentation
- **Visualization**: Plotly documentation

## 📞 Support

For questions or issues:

1. Check the troubleshooting section in `WINDOWS_SETUP_GUIDE.md`
2. Review the code comments and documentation
3. Consult the official documentation for dependencies

## 📄 License

This project is open source and available under the MIT License.

---

**Built with ❤️ for healthcare and machine learning education**

**Stay healthy and keep learning! 🏥💪** 