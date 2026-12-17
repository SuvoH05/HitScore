
from predictor import predict_steam_url

steam_url = "https://store.steampowered.com/app/1372880/The_Day_Before/"

try:
    result = predict_steam_url(steam_url)

    print("\n========== GAME REVIEW PREDICTOR ==========")
    print("Game:", result["name"])
    print("Predicted Review Category:", result["category"])
    print("Image:", result["image"])

    print("\nPrediction Probabilities:")

    for category, probability in result["probabilities"].items():
        print(f"{category}: {probability}%")

    print("===========================================\n")

except Exception as e:
    print("Error:", e)
