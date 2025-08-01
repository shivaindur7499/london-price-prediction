import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

# Load the dataset
try:
    df = pd.read_csv('London Property Listings Dataset.csv')
except FileNotFoundError:
    print("Error: 'London Property Listings Dataset.csv' not found. Ensure the file is in the same directory.")
    exit(1)

# Remove duplicates
df = df.drop_duplicates()

# Define features and target
X = df.drop(columns='Price')
y = df['Price']

# Define categorical and numerical columns
categorical_cols = X.select_dtypes(include='object').columns
numerical_cols = X.select_dtypes(include='number').columns

# Create the preprocessing pipeline
transformer = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
        ('num', StandardScaler(), numerical_cols)
    ],
    remainder='passthrough'
)

# Create the full pipeline with preprocessing and model
pipe = Pipeline(steps=[
    ('preprocessor', transformer),
    ('regressor', KNeighborsRegressor())
])

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
pipe.fit(X_train, y_train)

# Save the model to a pickle file
try:
    with open('london_property_knn_model.pkl', 'wb') as f:
        pickle.dump(pipe, f)
    print("Model saved successfully to 'london_property_knn_model.pkl'")
except Exception as e:
    print(f"Error saving model: {e}")