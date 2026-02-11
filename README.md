# Fraud Anomaly Detection System

A production-ready fraud detection system for fintech payment transactions. Built with Python, featuring unsupervised machine learning models, advanced feature engineering, and production feedback loop simulation.

## 🎯 What This Does

Detects fraudulent payment transactions using unsupervised machine learning. The system:
- **Generates** realistic synthetic payment data with embedded fraud patterns
- **Engineers** 25+ predictive features from raw transaction data
- **Trains** multiple ML models (IsolationForest & One-Class SVM)
- **Calibrates** decision thresholds for business requirements
- **Simulates** a production fraud investigation workflow

## 🚀 Quick Start

### Installation

```bash
# Clone or download this repo
cd transaction-anomaly-detection

# Install dependencies
pip install -r requirements.txt
```

### Run the System

```bash
# Execute the complete pipeline
python main.py
```

The system will run through all 7 steps and show you detailed progress. Takes ~2-3 minutes.

## 📁 Project Structure

```
transaction-anomaly-detection/
├── main.py                  # Main entry point - run this!
├── requirements.txt         # Python dependencies
├── README.md               # This file
│
├── src/                    # Source code package
│   ├── __init__.py
│   ├── data_generator.py   # Synthetic data creation
│   ├── feature_engineer.py # Feature engineering logic
│   ├── model_trainer.py    # ML model training
│   └── evaluator.py        # Performance evaluation
│
└── fraud_detection_system.py  # Legacy single-file version
```

## � How It Works

### 1. Data Generation (`data_generator.py`)
Creates 10,000 synthetic transactions with 3 fraud patterns:
- **Velocity Attacks**: Rapid-fire small transactions
- **Late Night High-Value**: Large purchases at 2-4 AM
- **Category Anomalies**: Unusual merchant categories for user

### 2. Feature Engineering (`feature_engineer.py`)
Builds 27 features across 4 categories:
- **Temporal**: Hour, day, weekend, business hours
- **Velocity**: Transaction counts/sums in 1h, 24h, 7d windows
- **Behavioral**: User-specific Z-scores, percentiles, category frequency
- **Global**: Statistical features across all transactions

### 3. Model Training (`model_trainer.py`)
Trains two unsupervised models:
- **IsolationForest**: Tree-based anomaly detection
- **One-Class SVM**: Support vector boundary method

Both use sklearn Pipelines with RobustScaler preprocessing.

### 4. Evaluation & Calibration (`evaluator.py`)
- Measures Precision-Recall AUC
- Calibrates threshold for 85% recall target
- Categorizes alerts into High/Medium/Low risk

### 5. Feedback Loop Simulation (`main.py`)
Simulates production usage by reviewing top 100 alerts

## � Expected Performance

- **Precision-Recall AUC**: 0.70 - 0.90
- **Recall**: 85% (via threshold calibration)
- **False Positive Rate**: < 10%
- **Top 100 Alert Precision**: 50-60%

## 💡 Usage Examples

### Basic Usage
```python
from src import DataGenerator, FeatureEngineer, AnomalyDetector

# Generate data
generator = DataGenerator(n_samples=10000)
df = generator.generate()

# Engineer features
engineer = FeatureEngineer()
df_features = engineer.fit_transform(df)

# Train model
detector = AnomalyDetector()
model = detector.train_isolation_forest(X_train)
```

### Advanced: Custom Parameters
```python
# Generate more data with higher fraud rate
generator = DataGenerator(
    n_samples=50000,
    fraud_rate=0.10,
    n_users=5000
)

# Train with different contamination
detector = AnomalyDetector()
model = detector.train_isolation_forest(
    X_train,
    tune_hyperparameters=False  # Faster, uses defaults
)
```

## 🛠️ Tech Stack

- **Python** 3.8+
- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning
- **matplotlib** - Visualization

## 📝 Key Features

✅ **Modular Design**: Clean separation of concerns  
✅ **Production-Ready**: sklearn Pipelines for deployment  
✅ **Well-Documented**: Comments explain the "why", not just the "what"  
✅ **Reproducible**: Fixed random seeds throughout  
✅ **Tested**: Each module can be run independently  

## 🧪 Testing Individual Modules

Each module can be tested standalone:

```bash
# Test data generation
python -m src.data_generator

# Test feature engineering
python -m src.feature_engineer

# Test model training
python -m src.model_trainer

# Test evaluation
python -m src.evaluator
```

## 🎓 Learning Resources

This project demonstrates:
- Unsupervised anomaly detection
- Imbalanced data handling
- Time series feature engineering
- Model calibration for business metrics
- Production ML pipeline design

Great for:
- Portfolio projects
- Interview preparation (SDET/MLE roles)
- Learning fraud detection techniques

## 📄 License

MIT License - Free to use for educational and commercial purposes.

## 👤 Author

Built by a Senior ML Engineer specializing in Fintech fraud detection.

---

**Note**: Uses synthetic data for demonstration. For production, integrate with real transaction feeds and implement continuous monitoring.
