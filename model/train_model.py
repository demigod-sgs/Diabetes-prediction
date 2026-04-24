import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def train_model():
    print("=" * 60)
    print("DIABETES PREDICTION MODEL TRAINING")
    print("=" * 60)
    
    # Load dataset
    try:
        data = pd.read_csv("../data/diabetes_prediction_dataset.csv")
        print(f"✅ Dataset loaded successfully!")
        print(f"   Shape: {data.shape}")
        print(f"   Columns: {list(data.columns)}")
        print(f"\n📊 Dataset Info:")
        print(data.info())
        print(f"\n📈 Dataset Statistics:")
        print(data.describe())
    except FileNotFoundError:
        print("❌ Error: Dataset not found at '../data/diabetes_prediction_dataset.csv'")
        print("   Please check the file path and try again.")
        return None
    
    # Check for missing values
    print(f"\n🔍 Checking for missing values:")
    print(data.isnull().sum())
    
    # Encode categorical variables
    print(f"\n🔄 Encoding categorical variables...")
    le_gender = LabelEncoder()
    le_smoking = LabelEncoder()
    
    data['gender'] = le_gender.fit_transform(data['gender'])
    data['smoking_history'] = le_smoking.fit_transform(data['smoking_history'])
    
    print(f"   Gender encoding: {dict(zip(le_gender.classes_, le_gender.transform(le_gender.classes_)))}")
    print(f"   Smoking history encoding: {dict(zip(le_smoking.classes_, le_smoking.transform(le_smoking.classes_)))}")
    
    # Features and target
    X = data.drop("diabetes", axis=1)
    y = data["diabetes"]
    
    print(f"\n📊 Feature columns: {list(X.columns)}")
    print(f"   Target distribution:")
    print(f"   Non-diabetic (0): {(y == 0).sum()} ({(y == 0).mean()*100:.2f}%)")
    print(f"   Diabetic (1): {(y == 1).sum()} ({(y == 1).mean()*100:.2f}%)")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"\n✂️ Data split:")
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")
    
    # Scale features (important for some models)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    print(f"\n🤖 Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    print(f"   Model training completed!")
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n📈 Model Performance:")
    print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Non-Diabetic', 'Diabetic']))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n🔑 Feature Importance:")
    for idx, row in feature_importance.iterrows():
        print(f"   {row['feature']}: {row['importance']:.4f}")
    
    # Save all necessary files
    print(f"\n💾 Saving model and preprocessing objects...")
    
    # Save model
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("   ✅ model.pkl saved")
    
    # Save scaler
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("   ✅ scaler.pkl saved")
    
    # Save accuracy
    with open("accuracy.pkl", "wb") as f:
        pickle.dump(accuracy, f)
    print("   ✅ accuracy.pkl saved")
    
    # Save features list
    with open("features.pkl", "wb") as f:
        pickle.dump(X.columns.tolist(), f)
    print("   ✅ features.pkl saved")
    
    # Save label encoders
    with open("label_encoders.pkl", "wb") as f:
        pickle.dump({
            'gender': le_gender,
            'smoking_history': le_smoking
        }, f)
    print("   ✅ label_encoders.pkl saved")
    
    # Save model info
    model_info = {
        'model_type': 'RandomForestClassifier',
        'n_estimators': 100,
        'max_depth': 10,
        'accuracy': accuracy,
        'features': X.columns.tolist(),
        'feature_importance': feature_importance.to_dict('records'),
        'training_samples': len(X_train),
        'test_samples': len(X_test)
    }
    
    with open("model_info.pkl", "wb") as f:
        pickle.dump(model_info, f)
    print("   ✅ model_info.pkl saved")
    
    print(f"\n" + "=" * 60)
    print("✅ MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    return model, scaler, accuracy

if __name__ == "__main__":
    train_model()