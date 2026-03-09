import pandas as pd

# Carbon emission factors (kg CO2 per km)
EMISSION_FACTORS = {
    "PublicBusOnly": 0.105,
    "MRT_LRTOnly": 0.041,
    "MRT_LRTandPublicBusOnly": 0.07,
    "OthercombinationsofMRT_LRTorPublicBus": 0.08,
    "Taxi_PrivateHireCarOnly": 0.192,
    "CarOnly": 0.192,
    "PrivateCharteredBus_VanOnly": 0.105,
    "Lorry_PickupOnly": 0.180,
    "Motorcycle_ScooterOnly": 0.103,
    "Others": 0.15,
    "NoTransportRequired": 0.0
}

def calculate_eco_score(mode, distance_km=5):
    emission_factor = EMISSION_FACTORS.get(mode, 0.15)
    emission = emission_factor * distance_km

    score = 100 - (emission * 10)
    if score < 0:
        score = 0

    return round(score, 2), round(emission, 3)

def process_dataset(input_path, output_path):
    df = pd.read_csv(input_path)

    mode_columns = [
        "PublicBusOnly",
        "MRT_LRTOnly",
        "MRT_LRTandPublicBusOnly",
        "OthercombinationsofMRT_LRTorPublicBus",
        "Taxi_PrivateHireCarOnly",
        "CarOnly",
        "PrivateCharteredBus_VanOnly",
        "Lorry_PickupOnly",
        "Motorcycle_ScooterOnly",
        "Others",
        "NoTransportRequired"
    ]

    structured_data = []

    for mode in mode_columns:
        if mode in df.columns:
            total_students = df[mode].sum()
            eco_score, emission = calculate_eco_score(mode)

            structured_data.append({
                "Mode": mode,
                "Total_Students": total_students,
                "Estimated_Emission_per_Trip": emission,
                "Eco_Score": eco_score
            })

    result_df = pd.DataFrame(structured_data)
    result_df.to_csv(output_path, index=False)

    print("Structured and processed dataset saved successfully.")
