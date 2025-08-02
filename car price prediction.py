import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Sample dataset
data = {
    'year': [2010, 2012, 2015, 2018, 2020, 2011, 2014, 2017, 2019, 2013],
    'mileage': [70000, 50000, 30000, 20000, 15000, 80000, 45000, 25000, 10000, 60000],
    'brand': ['Toyota', 'Honda', 'BMW', 'Toyota', 'BMW', 'Honda', 'Toyota', 'BMW', 'Honda', 'Toyota'],
    'price': [7000, 8500, 20000, 22000, 27000, 6500, 12000, 21000, 25000, 8000]
}

df = pd.DataFrame(data)

# One-hot encode brand column (without dropping first to keep all dummy columns)
df_encoded = pd.get_dummies(df, columns=['brand'])

# Save the columns except the target
feature_columns = df_encoded.columns.drop('price')

X = df_encoded[feature_columns]
y = df_encoded['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error on test set: ${mae:.2f}")

# Function to prepare new data for prediction
def prepare_input(year, mileage, brand, feature_columns):
    # Create DataFrame for new data
    df_new = pd.DataFrame({'year': [year], 'mileage': [mileage], 'brand': [brand]})
    # One-hot encode brand with same columns as training
    df_new_encoded = pd.get_dummies(df_new, columns=['brand'])
    
    # Add missing columns with 0
    for col in feature_columns:
        if col not in df_new_encoded.columns:
            df_new_encoded[col] = 0
    
    # Reorder columns to match training data
    df_new_encoded = df_new_encoded[feature_columns]
    
    return df_new_encoded

# Example prediction for a 2016 Honda with 40000 miles
new_car = prepare_input(2016, 40000, 'Honda', feature_columns)
predicted_price = model.predict(new_car)
print(f"Predicted price for the car: ${predicted_price[0]:.2f}")
