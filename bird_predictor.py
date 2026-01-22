"""
Bird Song Prediction Script
Load a trained model and predict bird species from audio files
"""

import numpy as np
import librosa
import pickle
from tensorflow import keras
import sys


class BirdSongPredictor:
    def __init__(self, model_path='best_model_fast.keras',
                 label_encoder_path='label_encoder_fast.pkl'):
        print("Loading model...")
        self.model = keras.models.load_model(model_path)
        print(f" Model loaded from {model_path}")

        print("Loading label encoder...")
        with open(label_encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        print(f" Label encoder loaded from {label_encoder_path}")

        self.num_classes = len(self.label_encoder.classes_)
        print(f" Model can identify {self.num_classes} bird species\n")

        self.sample_rate = 16000
        self.duration = 3
        self.max_length = self.sample_rate * self.duration

        self.n_mels = 64
        self.n_fft = 1024
        self.hop_length = 512

    def load_and_preprocess_audio(self, audio_path):
        print(f"Loading audio: {audio_path}")

        try:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate, duration=self.duration)
        except Exception as e:
            print(f"✗ Error loading audio: {e}")
            return None

        # Ensure fixed length
        if len(audio) < self.max_length:
            audio = np.pad(audio, (0, self.max_length - len(audio)))
        else:
            audio = audio[:self.max_length]

        print(f"Audio loaded: {len(audio)} samples at {self.sample_rate} Hz")

        # Convert to mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )

        # Convert to dB scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Add batch and channel dimensions: (height, width) -> (1, height, width, 1)
        mel_spec_db = mel_spec_db[np.newaxis, ..., np.newaxis]

        print(f"Spectrogram created: shape {mel_spec_db.shape}\n")

        return mel_spec_db

    def predict(self, audio_path, top_k=3):
        spectrogram = self.load_and_preprocess_audio(audio_path)

        if spectrogram is None:
            return None

        print("Making prediction...")
        predictions = self.model.predict(spectrogram, verbose=0)

        probabilities = predictions[0]

        top_indices = np.argsort(probabilities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            species = self.label_encoder.inverse_transform([idx])[0]
            confidence = probabilities[idx]
            results.append((species, confidence))

        return results

    def predict_and_display(self, audio_path, top_k=3):

        print("=" * 60)
        print("BIRD SONG CLASSIFICATION")
        print("=" * 60)

        results = self.predict(audio_path, top_k=top_k)

        if results is None:
            print("✗ Prediction failed")
            return

        print("=" * 60)
        print("PREDICTION RESULTS")
        print("=" * 60)

        for i, (species, confidence) in enumerate(results, 1):
            bar_length = int(confidence * 40)
            bar = "█" * bar_length + "░" * (40 - bar_length)

            if i == 1:
                print(f"\nTOP PREDICTION:")
                print(f"   Species: {species}")
                print(f"   Confidence: {confidence:.2%}")
                print(f"   [{bar}]")
            else:
                print(f"\n#{i}: {species}")
                print(f"   Confidence: {confidence:.2%}")
                print(f"   [{bar}]")

        print("\n" + "=" * 60)

        top_confidence = results[0][1]
        if top_confidence > 0.9:
            print("Very confident prediction!")
        elif top_confidence > 0.7:
            print("Confident prediction")
        elif top_confidence > 0.5:
            print("Moderate confidence - could be ambiguous")
        else:
            print("Low confidence - difficult to classify")

        print("=" * 60 + "\n")


def main():

    predictor = BirdSongPredictor(
        model_path='best_model_fast.keras',
        label_encoder_path='label_encoder_fast.pkl'
    )

    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
    else:
        print("Enter the path to the WAV file:")
        audio_file = input("> ").strip().strip('"').strip("'")

    predictor.predict_and_display(audio_file, top_k=5)


def predict_multiple_files(file_list, model_path='best_model_fast.keras',
                           label_encoder_path='label_encoder_fast.pkl'):
    predictor = BirdSongPredictor(model_path, label_encoder_path)

    results_summary = []

    for audio_file in file_list:
        print(f"\nProcessing: {audio_file}")
        print("-" * 60)

        results = predictor.predict(audio_file, top_k=1)

        if results:
            species, confidence = results[0]
            results_summary.append({
                'file': audio_file,
                'species': species,
                'confidence': confidence
            })
            print(f"Predicted: {species} ({confidence:.2%})")
        else:
            results_summary.append({
                'file': audio_file,
                'species': 'ERROR',
                'confidence': 0.0
            })
            print("Prediction failed")

    # Print summary
    print("\n" + "=" * 60)
    print("BATCH PREDICTION SUMMARY")
    print("=" * 60)
    for result in results_summary:
        print(f"{result['file']}")
        print(f"  → {result['species']} ({result['confidence']:.2%})")
    print("=" * 60)

    return results_summary


if __name__ == "__main__":
    # Run single file prediction
    main()

    # Example of batch prediction (uncomment to use):
    # files = [
    #     'bird1.wav',
    #     'bird2.wav',
    #     'bird3.wav'
    # ]
    # predict_multiple_files(files)