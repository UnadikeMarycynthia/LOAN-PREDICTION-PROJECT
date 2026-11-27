# LOAN-PREDICTION-PROJECT
Loan Approval Prediction Using Machine Learning
Project Overview
This project focuses on developing a machine learning model capable of predicting whether a loan application should be approved or rejected based on an applicant's financial and personal information. The objective was to automate the loan evaluation process and demonstrate how machine learning can support more accurate and efficient decision-making in the financial sector.
Traditionally, loan approval decisions require extensive manual review of an applicant's profile, credit history, income level, and asset ownership. This process can be time-consuming and sometimes inconsistent. Through this project, I aimed to build a predictive system that can learn patterns from historical loan application records and use those patterns to make future approval predictions.
Using Python, Pandas, Scikit-learn, and Google Colab, I designed a complete machine learning workflow that includes data cleaning, feature engineering, preprocessing, model training, evaluation, prediction, and model serialization

Problem Statement
Financial institutions receive thousands of loan applications and must determine whether an applicant qualifies for approval. Making these decisions manually can be difficult because multiple factors need to be evaluated simultaneously.
The goal of this project was to develop a classification model capable of predicting loan approval status based on information such as:
Number of dependents
Education level
Employment status
Annual income
Loan amount requested
Loan term
CIBIL score
Asset ownership
The final system should be able to classify applications into two categories:
Approved
Rejected

Project Objectives
The major objectives of this project were:
To understand and analyze a loan approval dataset.
To clean and preprocess raw data.
To transform categorical variables into machine-readable numerical values.
To engineer meaningful features that improve prediction performance.
To build a machine learning classification model.
To evaluate the predictive performance of the model.
To make predictions on new loan applications.
To save the trained model for future deployment.

Technologies and Libraries Used
Programming Language
Python
Development Environment
Google Colab
Libraries Used
Pandas
Used for data loading, manipulation, cleaning, and analysis.
NumPy
Used for numerical computations and array operations.
Matplotlib
Imported for data visualization tasks.
Scikit-learn
Used for:
Train-test splitting
Data scaling
Logistic Regression
Model evaluation
Pickle
Used to save the trained machine learning model for future use.

Dataset Description
The dataset used for this project contains records of loan applicants and their financial profiles.The dataset contained:
4,269 records
Multiple financial indicators
Both categorical and numerical variables
The target variable was loan_status.
Step 1: Importing Required Libraries
The first phase of the project involved importing the necessary Python libraries.
<img width="1791" height="716" alt="image" src="https://github.com/user-attachments/assets/ee5d809f-d65f-4bb3-912f-78783f5006c8" />

These libraries formed the foundation for all subsequent preprocessing and machine learning operations.

Step 2: Loading the Dataset
After importing the libraries, I uploaded the dataset and loaded it into a Pandas DataFrame.

The DataFrame allowed me to efficiently inspect and manipulate the data.
To verify successful loading, I displayed the first few records:
df.head()

This helped me gain an initial understanding of the dataset structure.

Step 3: Initial Data Exploration
Before building any model, I explored the dataset to understand its characteristics.
Statistical Summary
I generated descriptive statistics using:
df.describe()
<img width="1737" height="522" alt="image" src="https://github.com/user-attachments/assets/8d58ed7f-f8cf-49fe-a4b6-777e0b3f2684" />

The output provided:
Count
Mean
Standard deviation
Minimum values
Maximum values
Quartiles
This allowed me to understand the distribution of income, assets, loan amounts, and credit scores.
Column Inspection
To review all available features, I used:
Df.columns 

This confirmed that all expected variables were present.

Step 4: Missing Value Analysis
Data quality significantly affects model performance.
To identify missing values, I performed:
df.isna().sum()
<img width="1332" height="507" alt="image" src="https://github.com/user-attachments/assets/f79e42b5-0127-4ab8-98c2-ef658115ab95" />

Observation
The dataset contained no missing values.
This was an advantage because it eliminated the need for:
Mean imputation
Median imputation
Data removal techniques
As a result, I was able to proceed directly to feature preparation.

Step 5: Data Cleaning
Cleaning Column Names
I removed unnecessary leading and trailing spaces from column names.
df.columns = df.columns.str.strip()

This helped maintain consistency and prevented future referencing errors.
Removing Unnecessary Features
The dataset contained a column called:
Loan_id
Since this feature only serves as a unique identifier and does not contribute to loan approval decisions, it was removed.
df.drop(columns=['loan_id'], inplace=True)
Removing irrelevant variables helps reduce noise and improve model efficiency.

Step 6: Feature Engineering
One of the most important stages of the project was feature engineering. The dataset originally contained four separate asset variables:
Residential_assets_value
Commercial_assets_value
Uxury_assets_value
Bank_asset_value
Rather than keeping all four features separately, I created a single combined feature called:
Assets
Asset Combination Formula

Reason
The total asset value of an applicant provides a stronger overall representation of financial strength than individual asset categories.
After creating the new feature, I removed the original asset columns.This simplified the feature space while preserving valuable information.
Step 7: Encoding Categorical Variables
Machine learning models require numerical input.
The dataset contained categorical variables that needed conversion.

Education Encoding
The education variable contained:
Graduate
Not Graduate
I converted them into numerical values:
Graduate = 1
Not Graduate = 0
Implementation:


Self Employment Encoding
The self_employed feature contained:
Yes
No
I encoded them as:

Loan Status Encoding
The target variable contained:
Approved
Rejected
I converted them into:

This transformed the problem into a binary classification task.

Step 8: Preparing Features and Target Variables
Once preprocessing was complete, I separated the independent variables from the dependent variable.
Features (X)
input_data = df.drop(columns=['loan_status'])
These are the variables the model uses for learning.
Target (Y)
output_data = df['loan_status']
This is the value the model attempts to predict.




Step 9: Splitting the Dataset
To evaluate model performance fairly, I divided the data into training and testing datasets.
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(	
Result
Training Set:
3,415 records
Testing Set:
854 records
The training data was used to teach the model while the testing data was used to evaluate its performance on unseen examples.


<img width="1432" height="620" alt="image" src="https://github.com/user-attachments/assets/028d6d9f-6e23-4f7b-a78d-b7203f1c457c" />

Step 10: Feature Scaling
The dataset contains features with significantly different ranges.
For example:
Income values are in millions.
CIBIL scores range roughly between 300 and 900.
To prevent features with larger numerical values from dominating the model, I applied standardization.
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
Training data scaling:
x_train_scaled = scaler.fit_transform(x_train)
Testing data scaling:
x_test_scaled = scaler.transform(x_test)
This improves the performance and stability of Logistic Regression.

Step 11: Building the Machine Learning Model
For this project, I selected Logistic Regression.
from sklearn.linear_model import LogisticRegression
Why Logistic Regression?
I selected Logistic Regression because:
It performs well on binary classification problems.
It is computationally efficient.
It produces interpretable results.
It serves as a strong baseline classification algorithm.
Model creation:
model = LogisticRegression()

<img width="1311" height="377" alt="image" src="https://github.com/user-attachments/assets/ac4692bf-43e2-4a66-b02d-ad8f7e8e334c" />

Training:
model.fit(x_train_scaled, y_train)
At this stage, the algorithm learned patterns linking applicant characteristics to loan approval decisions.
Step 12: Model Evaluation
To evaluate model performance, I used:
model.score(x_test_scaled, y_test)
Model Accuracy
Accuracy = 91.45%
This means the model correctly predicted the loan status of approximately 91 out of every 100 applications in the testing dataset.
Interpretation
An accuracy above 90% indicates that the model successfully captured meaningful relationships within the dataset and can make highly reliable predictions.
Step 13: Making Predictions
After successful training, I tested the model using a new applicant profile.
The applicant information was formatted into a DataFrame and scaled using the previously fitted scaler.
pred_data = scaler.transform(pred_data)
Prediction:
model.predict(pred_data)
Result
array([1])
Meaning
The model predicted:
Loan Approved
Since the output value was:
1
The system classified the applicant as eligible for loan approval.
This demonstrated that the trained model can successfully evaluate unseen loan applications.



Step 14: Saving the Trained Model
To make the model reusable for future applications, deployment, or integration into a web application, I saved both the model and scaler objects using Pickle.
Save Model

import pickle as pk
pk.dump(model, open('model.pkl', 'wb'))
Save Scaler
pk.dump(scaler, open('scaler.pkl', 'wb'))
Saving these files eliminates the need to retrain the model every time predictions are required.

<img width="1377" height="571" alt="image" src="https://github.com/user-attachments/assets/b08bf688-ed2d-467a-ac90-543d7851b778" />



My Results Of This Project
At the completion of this project, I successfully:
 Loaded and analyzed a real-world loan approval dataset.
 Cleaned and prepared the dataset for machine learning.
 Created a new engineered feature called Assets.
Convert categorical variables into numerical values.
 Built a complete machine learning classification pipeline.
 Applied feature scaling using StandardScaler.
Trained a Logistic Regression model.
 Achieved approximately 91.45% prediction accuracy.
 Successfully predicted loan approval status for new applicants.
 Serialized the trained model and scaler for future deployment.

Conclusion
This project demonstrates how machine learning can be applied to automate loan approval decisions using historical applicant data. Through careful preprocessing, feature engineering, data standardization, and model training, I developed a Loan Approval Prediction System capable of producing highly accurate predictions.
One of the key strengths of this project was the transformation of multiple asset-related features into a single financial strength indicator, which simplified the dataset while retaining useful information. Additionally, the use of Logistic Regression provided an efficient and interpretable approach to binary classification.
With an accuracy of approximately 91.45%, the resulting model shows strong predictive capability and can serve as a foundation for more advanced loan risk assessment systems. Future improvements could include testing multiple classification algorithms such as Random Forest, XGBoost, and Support Vector Machines to determine whether even higher predictive performance can be achieved.
