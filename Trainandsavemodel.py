import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ---- 1. Load data ----
df = pd.read_csv('supply_chain_delay_dataset.csv')

# ---- 2. Feature engineering (BEFORE label encoding) ----
df['delay_per_km'] = df['delay_duration_hours'] / df['distance_km']
df['load_ratio'] = df['shipment_weight'] / df['shipment_volume']


def traffic_cat(x):
    if x < 3:
        return 'Low'
    elif x < 7:
        return 'Medium'
    else:
        return 'High'


df['traffic_category'] = df['traffic_index'].apply(traffic_cat)

df['risk_score'] = (
    df['traffic_index'] + df['route_complexity_score'] +
    df['handling_issues_count'] + df['dispatch_delay_hours']
)

weather_map = {'Clear': 1, 'Cloudy': 2, 'Fog': 3, 'Rain': 3, 'Storm': 4}
df['weather_severity_index'] = df['weather_condition'].map(weather_map)

df['risk_tier'] = pd.qcut(df['delay_duration_hours'], q=4, labels=['Low', 'Medium', 'High', 'Severe'])

# ---- 3. Encoders (SEPARATE encoder per column — critical fix from before) ----
le_product = LabelEncoder()
le_transport = LabelEncoder()
le_weather = LabelEncoder()
le_traffic = LabelEncoder()

df['product_category'] = le_product.fit_transform(df['product_category'])
df['transport_mode'] = le_transport.fit_transform(df['transport_mode'])
df['weather_condition'] = le_weather.fit_transform(df['weather_condition'])
df['traffic_category'] = le_traffic.fit_transform(df['traffic_category'])

print("NaN check:", df['weather_severity_index'].isna().sum())

# ---- 4. Define X, y ----
target_reg = 'delay_duration_hours'
drop_cols = ['delay_duration_hours', 'risk_tier', 'delay_per_km']

X = df.drop(columns=drop_cols)
y_reg = df[target_reg]

# ---- 5. Train/test split ----
X_train, X_test, y_reg_train, y_reg_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

# ---- 6. Scaling ----
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---- 7. Polynomial Regression (best performing model) ----
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_reg_train)
y_pred_poly = poly_model.predict(X_test_poly)

r2 = r2_score(y_reg_test, y_pred_poly)
print(f"Polynomial Regression R2: {r2:.3f}")

# ---- 8. Save everything the Streamlit app will need ----
joblib.dump(poly_model, 'poly_model.pkl')
joblib.dump(poly, 'poly_transformer.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(le_product, 'le_product.pkl')
joblib.dump(le_transport, 'le_transport.pkl')
joblib.dump(le_weather, 'le_weather.pkl')
joblib.dump(le_traffic, 'le_traffic.pkl')
joblib.dump(list(X.columns), 'feature_columns.pkl')

print("\nAll model artifacts saved successfully.")
print("Files created: poly_model.pkl, poly_transformer.pkl, scaler.pkl,")
print("le_product.pkl, le_transport.pkl, le_weather.pkl, le_traffic.pkl, feature_columns.pkl")