import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from xgboost import XGBClassifier

class DiabetesPredictionModel:
    def __init__(self):
        self.models = {}
        self.performance = {}   # FIX: Store performance results
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_accuracy = 0
        self.best_model_name = None
        self.feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                             'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        
    def load_data(self, file_path='diabetes.csv'):
        """Load and preprocess the diabetes dataset"""
        print("Loading diabetes dataset...")
        self.diabetes_df = pd.read_csv(file_path)
        print(f"Dataset loaded with {len(self.diabetes_df)} records and {len(self.diabetes_df.columns)} features")
        return self.diabetes_df
    
    def preprocess_data(self):
        """Preprocess the data by handling missing values and scaling"""
        print("Preprocessing data...")
        
        # Create a copy for preprocessing
        self.diabetes_df_processed = self.diabetes_df.copy(deep=True)
        
        # Replace 0 values with NaN for specific columns
        columns_to_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        self.diabetes_df_processed[columns_to_fix] = self.diabetes_df_processed[columns_to_fix].replace(0, np.nan)
        
        # Fill missing values
        self.diabetes_df_processed['Glucose'].fillna(self.diabetes_df_processed['Glucose'].mean(), inplace=True)
        self.diabetes_df_processed['BloodPressure'].fillna(self.diabetes_df_processed['BloodPressure'].mean(), inplace=True)
        self.diabetes_df_processed['SkinThickness'].fillna(self.diabetes_df_processed['SkinThickness'].median(), inplace=True)
        self.diabetes_df_processed['Insulin'].fillna(self.diabetes_df_processed['Insulin'].median(), inplace=True)
        self.diabetes_df_processed['BMI'].fillna(self.diabetes_df_processed['BMI'].median(), inplace=True)
        
        # Prepare features and target
        X = self.diabetes_df_processed.drop('Outcome', axis=1)
        y = self.diabetes_df_processed['Outcome']
        
        # Scale the features
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=self.feature_names
        )
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_scaled, y, test_size=0.33, random_state=7
        )
        
        print("Data preprocessing completed!")
        print(f"Training set: {len(self.X_train)} samples")
        print(f"Test set: {len(self.X_test)} samples")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_models(self):
        """Train multiple machine learning models"""
        print("Training multiple models...")
        
        # Initialize models
        self.models = {
            'Random Forest': RandomForestClassifier(n_estimators=200, random_state=7),
            'Decision Tree': DecisionTreeClassifier(random_state=7),
            'Logistic Regression': LogisticRegression(random_state=7),
            'Naive Bayes': GaussianNB(),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'SVM': SVC(probability=True, random_state=7),
            'XGBoost': XGBClassifier(gamma=0, random_state=7, use_label_encoder=False, eval_metric='logloss')
        }
        
        # Train all models
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(self.X_train, self.y_train)
            
            # Evaluate model
            y_pred = model.predict(self.X_test)
            accuracy = accuracy_score(self.y_test, y_pred)

            # Store performance results
            self.performance[name] = {
                'accuracy': accuracy,
                'confusion_matrix': confusion_matrix(self.y_test, y_pred),
                'classification_report': classification_report(self.y_test, y_pred, zero_division=0)
            }
            
            print(f"{name} - Test Accuracy: {accuracy:.4f}")
            
            # Track best model
            if accuracy > self.best_accuracy:
                self.best_accuracy = accuracy
                self.best_model = model
                self.best_model_name = name
        
        print(f"\nBest model: {self.best_model_name} with accuracy: {self.best_accuracy:.4f}")
        return self.models
    
    def get_model_performance(self, model_name):
        """Get detailed performance metrics for a specific model"""
        return self.performance.get(model_name, None)
    
    def predict_diabetes(self, features):
        """Predict diabetes outcome for new data"""
        if self.best_model is None:
            raise ValueError("No model has been trained yet!")
        
        # Ensure features are in the correct format
        if isinstance(features, list):
            features = np.array(features).reshape(1, -1)
        elif isinstance(features, dict):
            features = np.array([[
                features.get('Pregnancies', 0),
                features.get('Glucose', 0),
                features.get('BloodPressure', 0),
                features.get('SkinThickness', 0),
                features.get('Insulin', 0),
                features.get('BMI', 0),
                features.get('DiabetesPedigreeFunction', 0),
                features.get('Age', 0)
            ]])
        
        # Scale the features
        features_scaled = self.scaler.transform(features)
        
        # Make prediction
        prediction = self.best_model.predict(features_scaled)[0]
        probability = self.best_model.predict_proba(features_scaled)[0]
        
        return {
            'prediction': int(prediction),
            'probability': float(probability[1] if prediction == 1 else probability[0]),
            'diabetes_probability': float(probability[1]),
            'no_diabetes_probability': float(probability[0])
        }
    
    def get_feature_importance(self):
        """Get feature importance from the best model"""
        if self.best_model is None:
            return None
        
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
        elif hasattr(self.best_model, 'coef_'):
            importance = np.abs(self.best_model.coef_[0])
        else:
            return None
        
        return dict(zip(self.feature_names, importance))
    
    def save_model(self, filepath='diabetes_model.pkl'):
        """Save the best model and scaler"""
        if self.best_model is None:
            raise ValueError("No model has been trained yet!")
        
        model_data = {
            'model': self.best_model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_name': self.best_model_name,
            'accuracy': self.best_accuracy
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='diabetes_model.pkl'):
        """Load a saved model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.best_model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.best_model_name = model_data['model_name']
        self.best_accuracy = model_data['accuracy']

        # FIX: repopulate models dict with best model
        self.models = {self.best_model_name: self.best_model}
        
        print(f"Model loaded from {filepath}")
        print(f"Model: {self.best_model_name}, Accuracy: {self.best_accuracy:.4f}")


def main():
    """Main function to demonstrate the diabetes prediction model"""
    # Initialize the model
    model = DiabetesPredictionModel()
    
    # Load and preprocess data
    model.load_data()
    model.preprocess_data()
    
    # Train models
    model.train_models()
    
    # Save the best model
    model.save_model()
    
    # Example prediction
    example_features = [6, 148, 72, 35, 0, 33.6, 0.627, 50]  # From the dataset
    result = model.predict_diabetes(example_features)
    
    print(f"\nExample Prediction:")
    print(f"Features: {example_features}")
    print(f"Prediction: {'Diabetes' if result['prediction'] == 1 else 'No Diabetes'}")
    print(f"Confidence: {result['probability']:.2%}")
    
    # Feature importance
    importance = model.get_feature_importance()
    if importance:
        print(f"\nFeature Importance:")
        for feature, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
            print(f"{feature}: {imp:.4f}")

if __name__ == "__main__":
    main()
