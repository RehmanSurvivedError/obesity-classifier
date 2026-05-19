import pandas as pd

def preprocess_input(data: dict) -> pd.DataFrame:
    data["Gender"] = data["Gender"].lower()
    data["family_history_with_overweight"] = data["family_history_with_overweight"].lower()
    data["FAVC"] = data["FAVC"].lower()
    data["CAEC"] = data["CAEC"].lower()

    if data["Height"] <= 0:
        raise ValueError("Height must be greater than 0")

    data["BMI"] = data["Weight"] / (data["Height"] ** 2)

    def age_group(age):
        if age <= 30:
            return "young"
        elif age <= 45:
            return "adult"
        else:
            return "senior"

    data["AgeGroup"] = age_group(data["Age"])

    valid_gender = ['male', 'female']
    valid_caec = ['no', 'sometimes', 'frequently', 'always']
    valid_yes_no = ['yes', 'no']

    if data["Gender"] not in valid_gender:
        raise ValueError("Invalid Gender")

    if data["CAEC"] not in valid_caec:
        raise ValueError("Invalid CAEC")

    if data["FAVC"] not in valid_yes_no:
        raise ValueError("Invalid FAVC")

    if data["family_history_with_overweight"] not in valid_yes_no:
        raise ValueError("Invalid family history")

    features = [
        'BMI', 'Gender',
        'family_history_with_overweight',
        'FAVC', 'FCVC', 'NCP',
        'CAEC', 'CH2O', 'FAF', 'TUE',
        'AgeGroup'
    ]

    df = pd.DataFrame([data])[features]

    return df