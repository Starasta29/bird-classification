from bird_predictor import BirdSongPredictor

# Initialize
predictor = BirdSongPredictor()

# Predict
predictor.predict_and_display('wavfiles/121281-8.wav', top_k=5)