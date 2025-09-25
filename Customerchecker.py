import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report , confusion_matrix
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

data = pd.read_csv('Machine Learning/Customers_Mall_dataset.csv')

le = LabelEncoder()
data['Gender'] = le.fit_transform(data['Gender'])

output = data[['Age', 'Annual Income (k$)','Spending Score (1-100)']]
model = KMeans(n_clusters=5, random_state=42, n_init=10)
data['Group'] = model.fit_predict(output)

plt.figure(figsize=(6,5))

for group in data['Group'].unique():
    group_score = data[data['Group'] == group]
    if group == 0:
        plt.scatter(group_score['Annual Income (k$)'], group_score[ 'Spending Score (1-100)'], label="Budget Customers(Low, Low)")
    elif group == 1:
        plt.scatter(group_score['Annual Income (k$)'], group_score[ 'Spending Score (1-100)'], label="Average Customers(Medium, Medium)")
    elif group == 2:
        plt.scatter(group_score['Annual Income (k$)'], group_score[ 'Spending Score (1-100)'], label="Luxury Customers(High, High)")
    elif group == 3:
        plt.scatter(group_score['Annual Income (k$)'], group_score[ 'Spending Score (1-100)'], label="Careful Spenders(High, Low)")
    else:
        plt.scatter(group_score['Annual Income (k$)'], group_score[ 'Spending Score (1-100)'], label="Potential Premiums(Low, High)")        

plt.xlabel('Anual Income in k$')
plt.ylabel('Spending Score')
plt.title('Customer Segments (KMean)')
plt.legend()
plt.grid(True)
plt.show()


features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
Scaler = StandardScaler()
df_scaled = data.copy()
df_scaled[features] = Scaler.fit_transform(data[features])


X = df_scaled[features]
Y = df_scaled['Group']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y , test_size=0.2 , random_state=42)

model = KNeighborsClassifier(n_neighbors=4)
scores = cross_val_score(model, X, Y, cv=5)  # 5-fold cross-validation
print("Scores:", np.round(scores,2))
print("Standard Deviation:", np.std(scores))
print("Mean Accuracy:", np.round(scores.mean(),2))
model.fit(X_train, Y_train)

y_pred = model.predict(X_test)
print('Classification report')
print(classification_report(Y_test,y_pred))

conf_matrix = confusion_matrix(Y_test, y_pred)
print('----Predict your result----')
try:
    Age = float(input('Enter your age: '))
    AnnualIncome= float(input('Enter Annual Income in (k$): '))
    Spending_score = float(input('Enter Spending Score (1-100): '))
    

    user_input_df = pd.DataFrame([{
        'Age': Age,
        'Annual Income (k$)': AnnualIncome,
        'Spending Score (1-100)': Spending_score
    }])

    user_input_scaled = Scaler.transform(user_input_df)
    prediction = model.predict(user_input_scaled)[0]
    
    if prediction == 0:
        print('Prediction based on Customer data: Budget Customers')
    elif prediction == 1:
        print('Prediction based on Customer data: Average Customers')
    elif prediction == 2:
        print('Prediction based on Customer data: Luxury Customers')
    elif prediction == 3:
        print('Prediction based on Customer data: Careful Spenders')
    else:  
        print('Prediction based on Customer data: Potential Premiums')
except Exception as e:
    print("An Error Occour")

    