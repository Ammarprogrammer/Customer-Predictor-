📊 Customer Segmentation & Prediction (KMeans + KNN)

This project segments customers into groups using **KMeans clustering** and predicts customer type using **KNeighborsClassifier**.  
It classifies customers into 5 categories:
- **0 → Budget Customers**
- **1 → Average Customers**
- **2 → Luxury Customers**
- **3 → Careful Spenders**
- **4 → Potential Premiums**

---

## 📌 Features Used
- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`

---

## ⚙️ Workflow
1. **Import Libraries** → pandas, numpy, sklearn, matplotlib, seaborn  
2. **Data Preprocessing**
   - Encode categorical features (Gender → 0,1 using LabelEncoder)  
   - Scale features using **StandardScaler**  
3. **KMeans Clustering**
   - Divide customers into **5 clusters (0–4)**  
   - Plot scatter plot:  
     - X-axis → Annual Income (k$)  
     - Y-axis → Spending Score (1–100)  
     - Title → `Customer Segments (KMeans)`  
4. **Train-Test Split**
   - 80% training, 20% testing  
5. **Model Training**
   - Apply **KNeighborsClassifier** with `n_neighbors=4`  
   - Train model with scaled features  
6. **Evaluation**
   - Cross Validation (score, mean, std)  
   - Confusion Matrix  
   - Classification Report (precision, recall, f1-score, accuracy)  
7. **Prediction**
   - Predict on test data (`X_test`)  
   - Accept user input and classify customer into one of the 5 groups  

---

## 📊 Visualizations
- **Customer Segments (KMeans)**  
  - X-axis → Annual Income (k$)  
  - Y-axis → Spending Score  
  - Clusters (0–4) visualized with colors  

---

## 🧮 Example User Input
```python
# Example input
X_new = [[25, 55, 75]]  # Age=25, Income=55k, Spending Score=75
predicted_customer = model.predict(X_new)
print("Prediction based on Customer data:", predicted_customer)
