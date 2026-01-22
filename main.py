import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
from glob import glob
import IPython.display as ipd
import tensorflow as tf
from PIL import Image
import librosa.display
from pathlib import Path
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

# df = pd.read_csv("bird_songs_metadata.csv")
# df.head(10)
#
# class_name = df["name"].unique()
# print(class_name)
#
# values = df["name"].value_counts()
#
# # fig, ax = plt.subplots(figsize=(12, 8))
# # ax.bar(class_name, values)
# # plt.show()
#
# path_to_wav = "wavfiles/"
# datafiles = glob(path_to_wav + "/*.wav")
#
# # def generate_spectrogram(file_audio, identifier):
# #     audio_data, sample_rate = librosa.load(path_to_wav + file_audio)
# #     spec_mel = librosa.feature.melspectrogram(y=audio_data, sr=sample_rate)
# #     spec_mel = librosa.power_to_db(spec_mel, ref=np.max)
# #     figure, axis = plt.subplots(figsize=(15, 5))
# #     axis.set_title("Mel Spectrogram")
# #     plt.suptitle(identifier)
# #     librosa.display.specshow(spec_mel, x_axis='time', y_axis='log', ax=axis)
# #     plt.show()
# #     return ipd.Audio(path_to_wav + file_audio, rate=sample_rate)
# #
# # i = np.random.randint(0, df.shape[0])
# # generate_spectrogram(df.loc[i, "filename"], df.loc[i, "name"])
#
# file_name = "wavfiles/101308-0.wav"
# audio_data, sample_rate = librosa.load(file_name)
#
# plt.plot(audio_data)
# plt.title("Waveform")
# plt.xlabel("Sample")
# plt.ylabel("Amplitude")
# plt.show()


class BirdSongDataset:

    def __init__(self, csv_path, audio_dir, sample_rate=22050, duration=5):
        """
        Args:
            csv_path: Path to CSV file with metadata
            audio_dir: Directory containing wav files
            sample_rate: Target sample rate for audio
            duration: Duration in seconds to standardize audio clips
        """
        self.df = pd.read_csv(csv_path)
        self.audio_dir = Path(audio_dir)
        self.sample_rate = sample_rate
        self.duration = duration
        self.max_length = sample_rate * duration

    def explore_data(self):
        print(f"Total samples: {len(self.df)}")
        print(f"\nSpecies distribution:")
        print(self.df['species'].value_counts().head(10))
        print(f"\nTotal unique species: {self.df['species'].nunique()}")
        print(f"\nSound types: {self.df['sound_type'].unique()}")

    def load_audio(self, filename):
        filepath = self.audio_dir / filename
        try:
            # Load audio
            audio, sr = librosa.load(filepath, sr=self.sample_rate, duration=self.duration)

            # Pad or trim to fixed length
            if len(audio) < self.max_length:
                audio = np.pad(audio, (0, self.max_length - len(audio)))
            else:
                audio = audio[:self.max_length]

            return audio
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            return None

    def audio_to_melspectrogram(self, audio, n_mels=128, n_fft=2048, hop_length=512):
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length
        )
        # Convert to log scale (dB)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db

    def visualize_sample(self, filename):
        audio = self.load_audio(filename)
        if audio is None:
            return

        mel_spec = self.audio_to_melspectrogram(audio)

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        # Waveform
        librosa.display.waveshow(audio, sr=self.sample_rate, ax=axes[0])
        axes[0].set_title('Waveform')
        axes[0].set_xlabel('Time (s)')

        # Mel spectrogram
        img = librosa.display.specshow(
            mel_spec,
            sr=self.sample_rate,
            hop_length=512,
            x_axis='time',
            y_axis='mel',
            ax=axes[1]
        )
        axes[1].set_title('Mel Spectrogram')
        fig.colorbar(img, ax=axes[1], format='%+2.0f dB')

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    dataset = BirdSongDataset(
        csv_path='bird_songs_metadata.csv',
        audio_dir='wavfiles/',
        sample_rate=22050,
        duration=5
    )