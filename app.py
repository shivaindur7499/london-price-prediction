import gradio as gr
import pandas as pd
import pickle
import numpy as np
import os

# Load the trained model
model_path = 'london_property_knn_model.pkl'
if not os.path.exists(model_path):
    error_msg = f"Error: Model file '{model_path}' not found. Ensure it is in the same directory as app.py and uploaded to the Hugging Face Space repository."
    print(error_msg)
    raise FileNotFoundError(error_msg)

try:
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    error_msg = f"Error loading model file '{model_path}': {str(e)}"
    print(error_msg)
    raise Exception(error_msg)

# Load dataset for dynamic input options (optional)
dataset_path = 'London Property Listings Dataset.csv'
if os.path.exists(dataset_path):
    try:
        df = pd.read_csv(dataset_path)
        property_types = sorted(df['Property Type'].unique().tolist())
        postcodes = sorted(df['Postcode'].unique().tolist())
        areas = sorted(df['Area'].unique().tolist())
        price_categories = sorted(df['Price_Category'].unique().tolist())
        print("Loaded input options from dataset.")
    except Exception as e:
        print(f"Error loading dataset '{dataset_path}': {e}. Using fallback options.")
        property_types = ['Apartment', 'Flat', 'House', 'Terraced', 'Semi-Detached']
        postcodes = ['E14', 'SW20', 'NW1', 'SE1', 'W1', 'EC1', 'N1', 'SW1', 'WC1', 'E1']
        areas = ['Eastern', 'South Western', 'North Western', 'South Eastern', 'Western', 'Central']
        price_categories = ['Low', 'High']
else:
    print(f"Warning: '{dataset_path}' not found. Using fallback input options.")
    property_types = ['Apartment', 'Flat', 'House', 'Terraced', 'Semi-Detached']
    postcodes = ['E14', 'SW20', 'NW1', 'SE1', 'W1', 'EC1', 'N1', 'SW1', 'WC1', 'E1']
    areas = ['Eastern', 'South Western', 'North Western', 'South Eastern', 'Western', 'Central']
    price_categories = ['Low', 'High']

# Define the prediction function with input validation
def predict_price(property_type, bedrooms, bathrooms, size, postcode, area, price_category, area_avg_price):
    try:
        # Validate inputs
        if not property_type or property_type not in property_types:
            return f"Error: Invalid Property Type. Choose from {property_types}"
        if not (0 <= bedrooms <= 10):
            return "Error: Bedrooms must be between 0 and 10."
        if not (0 <= bathrooms <= 10):
            return "Error: Bathrooms must be between 0 and 10."
        if not (100 <= size <= 10000):
            return "Error: Size must be between 100 and 10,000 sq ft."
        if not postcode or postcode not in postcodes:
            return f"Error: Invalid Postcode. Choose from {postcodes}"
        if not area or area not in areas:
            return f"Error: Invalid Area. Choose from {areas}"
        if not price_category or price_category not in price_categories:
            return f"Error: Invalid Price Category. Choose from {price_categories}"
        if not (100000 <= area_avg_price <= 10000000):
            return "Error: Area Average Price must be between £100,000 and £10,000,000."

        # Create a DataFrame from inputs
        input_data = pd.DataFrame({
            'Property Type': [property_type],
            'Bedrooms': [float(bedrooms)],
            'Bathrooms': [float(bathrooms)],
            'Size': [float(size)],
            'Postcode': [postcode],
            'Area': [area],
            'Price_Category': [price_category],
            'Area_Avg_Price': [float(area_avg_price)]
        })

        # Make prediction
        prediction = model.predict(input_data)[0]
        return f"Predicted Property Price: £{prediction:,.2f}"
    except Exception as e:
        return f"Prediction Error: {str(e)}"

# Create Gradio interface
iface = gr.Interface(
    fn=predict_price,
    inputs=[
        gr.Dropdown(choices=property_types, label="Property Type", value=property_types[0]),
        gr.Slider(minimum=0, maximum=10, step=1, label="Bedrooms", value=1),
        gr.Slider(minimum=0, maximum=10, step=1, label="Bathrooms", value=1),
        gr.Number(label="Size (sq ft)", value=500, minimum=100, maximum=10000),
        gr.Dropdown(choices=postcodes, label="Postcode", value=postcodes[0]),
        gr.Dropdown(choices=areas, label="Area", value=areas[0]),
        gr.Dropdown(choices=price_categories, label="Price Category", value=price_categories[0]),
        gr.Number(label="Area Average Price (£)", value=1000000, minimum=100000, maximum=10000000)
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="London Property Price Predictor",
    description="Enter property details to predict the price based on the London Property Listings dataset. Ensure all inputs are valid.",
    allow_flagging="never"
)

# Launch the interface
if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860, debug=False)