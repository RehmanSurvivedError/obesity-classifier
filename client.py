import requests
import json
from typing import Dict, Any

API_URL = "http://127.0.0.1:8000/predict"


def collect_user_input() -> Dict[str, Any]:
    print("\n" + "=" * 60)
    print("OBESITY LEVEL PREDICTOR WITH ENSEMBLE LEARNING")
    print("=" * 60)

    data = {}

    print("\nPlease enter the following information:")
    print("-" * 40)

    # Numerical inputs
    data["Age"] = float(input("Age (years): "))
    data["Height"] = float(input("Height (meters): "))
    data["Weight"] = float(input("Weight (kg): "))
    data["FCVC"] = float(input("Vegetable consumption frequency (1-3): "))
    data["NCP"] = float(input("Number of main meals (1-4): "))
    data["CH2O"] = float(input("Daily water intake (1-3): "))
    data["FAF"] = float(input("Physical activity frequency (0-3): "))
    data["TUE"] = float(input("Technology usage time (0-2): "))

    # Categorical inputs
    print("\nCategorical Information:")
    data["Gender"] = input("Gender (Male/Female): ").strip().lower()
    data["family_history_with_overweight"] = input("Family history of overweight (yes/no): ").strip().lower()
    data["FAVC"] = input("High calorie food consumption (yes/no): ").strip().lower()
    data["CAEC"] = input("Snacking between meals (no/sometimes/frequently/always): ").strip().lower()

    # Model selection
    print("\n🤖 Model Selection:")
    print("1. Auto (use best available model)")
    print("2. Original Random Forest")
    print("3. Ensemble Stacking (if available)")

    model_choice = input("Choose model (1-3): ").strip()
    if model_choice == "2":
        data["use_ensemble"] = False
    elif model_choice == "3":
        data["use_ensemble"] = True
    else:
        data["use_ensemble"] = True  # Auto

    return data


def send_request(data: Dict[str, Any]) -> Dict[str, Any]:
    try:
        response = requests.post(API_URL, json=data)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        print("\nERROR: API server is not running.")
        print("   Run: uvicorn app:app --reload")
        return {"error": "Connection failed"}
    except requests.exceptions.HTTPError as e:
        print(f"\nHTTP Error: {e}")
        if response.text:
            error_detail = response.json().get("detail", "Unknown error")
            print(f"   Detail: {error_detail}")
        return {"error": str(e)}
    except Exception as e:
        print(f"\nERROR: {e}")
        return {"error": str(e)}


def display_result(result: Dict[str, Any]):
    if result and "error" not in result:
        print("\n" + "=" * 60)
        print("PREDICTION RESULT")
        print("=" * 60)

        # Get obesity level with emoji
        prediction = result.get('prediction', 'Unknown')
        confidence = result.get('confidence', 0) * 100
        model_used = result.get('model_used', 'Unknown')

        # Emoji mapping for obesity levels
        emoji_map = {
            'Insufficient_Weight': '⚠️',
            'Normal_Weight': '✅',
            'Overweight_Level_I': '📈',
            'Overweight_Level_II': '📊',
            'Obesity_Type_I': '🔴',
            'Obesity_Type_II': '🔴🔴',
            'Obesity_Type_III': '🔴🔴🔴'
        }

        emoji = emoji_map.get(prediction)

        print(f"\n{emoji} Obesity Level: {prediction}")
        print(f"Confidence: {confidence:.2f}%")
        print(f"Model Used: {model_used.upper()}")

        # Confidence level indicator
        if confidence >= 80:
            print("High confidence prediction")
        elif confidence >= 60:
            print("Moderate confidence prediction")
        else:
            print("Low confidence prediction - consider consulting a doctor")

        print("\n" + "=" * 60)
    else:
        print(f"\nPrediction failed: {result.get('error', 'Unknown error')}")


def main():
    print("\nWelcome to Advanced Obesity Predictor")
    print("Powered by Ensemble Machine Learning")

    while True:
        data = collect_user_input()

        print("\n📤 Sending prediction request...")
        result = send_request(data)
        display_result(result)

        again = input("\n🔄 Make another prediction? (yes/no): ").strip().lower()
        if again != "yes":
            print("\n👋 Thank you for using Obesity Predictor!")
            print("   Stay healthy! 🏃‍♂️")
            break


if __name__ == "__main__":
    main()