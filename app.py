import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load the trained model
try:
    with open('london_property_knn_model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    raise FileNotFoundError("Model file 'london_property_knn_model.pkl' not found. Ensure it is in the same directory.")

# Define the prediction function
def predict_price(property_type, bedrooms, bathrooms, size, postcode, area, price_category, area_avg_price):
    try:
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
        
        # Return formatted prediction
        return f"Predicted Property Price: £{prediction:,.2f}"
    except Exception as e:
        return f"Error: {str(e)}"

# Define input options based on dataset
property_types = ['Apartment', 'Flat', 'House', 'Terraced', 'Semi-Detached']  # Adjust based on dataset
postcodes = ['E14', 'SW20', 'NW1', 'SE1', 'W1', 'EC1', 'N1', 'SW1', 'WC1', 'E1']  # Example subset; adjust as needed
areas = ['Eastern', 'South Western', 'North Western', 'South Eastern', 'Western', 'Central']  # Adjust based on dataset
price_categories = ['Low', 'High']  # Adjust based on dataset

# Create Gradio interface
iface = gr.Interface(
    fn=predict_price,
    inputs=[
        gr.Dropdown(choices=property_types, label="Property Type"),
        gr.Slider(minimum=0, maximum=10, step=1, label="Bedrooms"),
        gr.Slider(minimum=0, maximum=10, step=1, label="Bathrooms"),
        gr.Number(label="Size (sq ft)", value=500),
        gr.Dropdown(choices=postcodes, label="Postcode"),
        gr.Dropdown(choices=areas, label="Area"),
        gr.Dropdown(choices=price_categories, label="Price Category"),
        gr.Number(label="Area Average Price (£)", value=1000000)
    ],
    outputs="text",
    title="London Property Price Predictor",
    description="Enter property details to predict the price based on the London Property Listings dataset."
)

# Launch the interface
if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860)