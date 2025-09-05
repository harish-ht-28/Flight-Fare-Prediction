import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load your Excel dataset (make sure it is uploaded to Colab)
data = pd.read_excel('/content/drive/MyDrive/Azure for Data Analytics - Flight Fare Prediction /flight_fare.xlsx')

# Display the first few rows
print("First 5 rows of data:")
display(data.head())

# Data info and summary statistics
print("\nData Info:")
data.info()

print("\nSummary Statistics:")
display(data.describe(include='all'))

# Check missing values
print("\nMissing values per column:")
print(data.isnull().sum())

# Handling missing values - example: fill numerical columns with median
num_cols = data.select_dtypes(include=['float64', 'int64']).columns
data[num_cols] = data[num_cols].fillna(data[num_cols].median())

# For categorical columns, fill missing with mode
cat_cols = data.select_dtypes(include=['object']).columns
for col in cat_cols:
    data[col] = data[col].fillna(data[col].mode()[0])

# Convert categorical columns to category dtype (optional, can be done after encoding)
# for col in cat_cols:
#     data[col] = data[col].astype('category')

# --- Feature Engineering (Date and Time) ---
data['Date_of_Journey'] = pd.to_datetime(data['Date_of_Journey'], format='%d/%m/%Y')
data['Journey_day'] = data['Date_of_Journey'].dt.day
data['Journey_month'] = data['Date_of_Journey'].dt.month

# Ensure 'Arrival_Time' and 'Dep_Time' are string type before using .str
data['Arrival_Time'] = data['Arrival_Time'].astype(str)
data['Dep_Time'] = data['Dep_Time'].astype(str)

# Clean 'Arrival_Time' and 'Dep_Time' by extracting only the time part (HH:MM)
data['Arrival_Time'] = data['Arrival_Time'].str.extract(r'(\d{2}:\d{2})')[0]
data['Dep_Time'] = data['Dep_Time'].str.extract(r'(\d{2}:\d{2})')[0]

# Convert cleaned time strings to datetime objects for hour/minute extraction
data['Dep_Time_dt'] = pd.to_datetime(data['Dep_Time'], format='%H:%M')
data['Arrival_Time_dt'] = pd.to_datetime(data['Arrival_Time'], format='%H:%M')

# Extract hour and minute
data['Dep_hour'] = data['Dep_Time_dt'].dt.hour
data['Dep_minute'] = data['Dep_Time_dt'].dt.minute
data['Arrival_hour'] = data['Arrival_Time_dt'].dt.hour
data['Arrival_minute'] = data['Arrival_Time_dt'].dt.minute

# Drop original date and time columns, and the temporary datetime columns
data = data.drop(['Date_of_Journey', 'Dep_Time', 'Arrival_Time', 'Dep_Time_dt', 'Arrival_Time_dt'], axis=1)

# --- Feature Engineering (Duration) ---
def convert_duration_to_minutes(duration):
    if pd.isnull(duration):
        return None
    duration_parts = duration.split()
    total_minutes = 0
    for part in duration_parts:
        if 'h' in part:
            total_minutes += int(part.replace('h', '')) * 60
        elif 'm' in part:
            total_minutes += int(part.replace('m', ''))
    return total_minutes

data['Duration_minutes'] = data['Duration'].apply(convert_duration_to_minutes)

# Drop the original 'Duration' column
data = data.drop('Duration', axis=1)


# Visualization: Distribution of fare (replace 'Fare' with your actual column name)
plt.figure(figsize=(10, 6))
sns.histplot(data['Price'].dropna(), bins=30, kde=True) # Changed 'Fare' to 'Price' and added dropna()
plt.title('Fare Distribution')
plt.xlabel('Price') # Changed 'Fare' to 'Price'
plt.ylabel('Frequency')
plt.show()

# Visualization: Count of flights by Airline (replace 'Airline' with your actual column)
plt.figure(figsize=(12, 6))
sns.countplot(data['Airline'], order=data['Airline'].value_counts().index) # Changed 'Airline' to the actual column name if needed, assuming it's 'Airline'
plt.title('Number of Flights by Airline')
plt.xticks(rotation=45)
plt.show()

# Visualization: Boxplot of Fare by Airline
plt.figure(figsize=(12, 6))
sns.boxplot(x='Airline', y='Price', data=data) # Changed 'Fare' to 'Price'
plt.title('Fare by Airline')
plt.xticks(rotation=45)
plt.show()

# Correlation heatmap for numeric features
plt.figure(figsize=(10, 8))
sns.heatmap(data.select_dtypes(include=[np.number]).corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap of Numeric Features')
plt.show()

# Example of grouping and aggregation: Average fare by route or source-destination pair
if 'Source' in data.columns and 'Destination' in data.columns:
    route_fare = data.groupby(['Source', 'Destination'])['Price'].mean().reset_index() # Changed 'Fare' to 'Price'
    print("\nAverage Fare by Route (Source-Destination):")
    print(route_fare.sort_values(by='Price', ascending=False).head(10))

# Save cleaned and processed data (optional)
data.to_csv('flight_fare_cleaned.csv', index=False)
print("\nCleaned data saved as 'flight_fare_cleaned.csv'.")

# --- Added flight fare prediction code ---

# Encode categorical variables with LabelEncoder
# Select categorical columns for Label Encoding
categorical_cols_for_encoding = ['Airline', 'Source', 'Destination', 'Route', 'Total_Stops', 'Additional_Info']

le = LabelEncoder()
for col in categorical_cols_for_encoding:
    data[col] = le.fit_transform(data[col])

# Features and target
X = data.drop('Price', axis=1)
y = data['Price']

# Split into train and test datasets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale numeric features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Random Forest Regressor
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R-squared Score: {r2}")
