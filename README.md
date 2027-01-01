Two end-to-end projects: predicting house prices (regression) and customer churn (classification).

🚀 Live Demos
Project	Type	Best model	Score	App

🏠 House Price Prediction	Regression	Gradient Boosting	R² 0.81	Open app
link:https://supervisedmodels-iexrczf84zyjrt3qzgdq2n.streamlit.app/

📞 Customer Churn Prediction	Classification	Random Forest	Accuracy 81.6%	Open app
 link:https://supervisedclassification-model.streamlit.app/

📁 Repository structure
├── housing-price-prediction/      # notebook, data, app.py, house_model.pkl
├── customer-churn-prediction/     # notebook, telco.csv
└── README.md

🏠 1. House Price Prediction (Regression)
Goal: Predict the median house value of a California neighborhood.
Steps: EDA, encoding, train/test split, model comparison, Streamlit dashboard.

Model	Train R²	Test R²
Linear Regression	0.62	0.61
Random Forest	0.97	0.79
Gradient Boosting	0.87	0.81

Final model: Gradient Boosting (MAE about 29,160, RMSE about 43,005).

Run the dashboard from the housing folder:

bash
pip install streamlit scikit-learn pandas joblib
streamlit run app.py

📞 2. Customer Churn Prediction (Classification)
Goal: Predict whether a telecom customer will leave.
Dataset: IBM Telco Customer Churn sample data from Kaggle (7,043 customers, 50 columns).

Steps:
Filled missing values in Offer and Internet Type
Removed ID, constant and data leakage columns
Checked outliers and correlation
Encoded text columns and split the data 80/20
Compared three algorithms

Final model: Random Forest, with 81.6% accuracy.

🛠️ Tools
Python, pandas, scikit-learn, Matplotlib, Seaborn, Streamlit

Algorithms used:
Regression: Linear Regression, Decision Tree, Random Forest, Gradient Boosting
Classification: Random Forest, ADD_ALGORITHM_2, ADD_ALGORITHM_3

⚠️ Limitations
These are learning projects. The churn data is a fictional IBM sample, and the house price estimates are not current market prices.

👩‍💻 Author
zunaira 
