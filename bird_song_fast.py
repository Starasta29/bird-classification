import pandas as pd
import numpy as np
import librosa
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU
tf.config.threading.set_inter_op_parallelism_threads(4)
tf.config.threading.set_intra_op_parallelism_threads(4)


class BirdSongDataset:
    def __init__(self, csv_path, audio_dir, sample_rate=16000, duration=3):
        self.df = pd.read_csv(csv_path)
        self.audio_dir = Path(audio_dir)
        self.sample_rate = sample_rate
        self.duration = duration
        self.max_length = sample_rate * duration

    def load_audio(self, filename):
        filepath = self.audio_dir / filename
        try:
            audio, sr = librosa.load(filepath, sr=self.sample_rate, duration=self.duration)
            if len(audio) < self.max_length:
                audio = np.pad(audio, (0, self.max_length - len(audio)))
            else:
                audio = audio[:self.max_length]
            return audio
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            return None

    def audio_to_melspectrogram(self, audio, n_mels=64, n_fft=1024, hop_length=512):
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db


class SimpleAugmentation:
    @staticmethod
    def add_noise(audio, noise_factor=0.005):
        noise = np.random.randn(len(audio))
        return audio + noise_factor * noise

    @staticmethod
    def time_shift(audio, shift_max=0.2):
        shift = int(np.random.uniform(-shift_max, shift_max) * len(audio))
        return np.roll(audio, shift)

    @staticmethod
    def change_volume(audio, gain_range=(0.8, 1.2)):
        gain = np.random.uniform(*gain_range)
        return audio * gain


class FastSpectrogramGenerator:
    def __init__(self, dataset, target_column='species', min_samples_per_class=20):
        self.dataset = dataset
        self.target_column = target_column

        class_counts = dataset.df[target_column].value_counts()
        valid_classes = class_counts[class_counts >= min_samples_per_class].index
        self.df = dataset.df[dataset.df[target_column].isin(valid_classes)].copy()

        self.label_encoder = LabelEncoder()
        self.df['label'] = self.label_encoder.fit_transform(self.df[target_column])
        self.num_classes = len(self.label_encoder.classes_)

        print(f"Classes: {self.num_classes}, Samples: {len(self.df)}")

        self.class_weights = self._calculate_class_weights()

    def _calculate_class_weights(self):
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(self.df['label']),
            y=self.df['label']
        )
        return dict(enumerate(class_weights))

    def generate_spectrograms(self, augment=False, augment_factor=1):
        spectrograms = []
        labels = []

        print(f"Generating spectrograms...")
        total = len(self.df) * (1 + augment_factor if augment else 1)

        for idx, row in self.df.iterrows():
            audio = self.dataset.load_audio(row['filename'])
            if audio is None:
                continue

            mel_spec = self.dataset.audio_to_melspectrogram(audio)
            spectrograms.append(mel_spec)
            labels.append(row['label'])

            if augment:
                for _ in range(augment_factor):
                    aug_audio = audio.copy()
                    if np.random.random() > 0.5:
                        aug_audio = SimpleAugmentation.add_noise(aug_audio)
                    if np.random.random() > 0.5:
                        aug_audio = SimpleAugmentation.time_shift(aug_audio)
                    if np.random.random() > 0.5:
                        aug_audio = SimpleAugmentation.change_volume(aug_audio)

                    mel_spec = self.dataset.audio_to_melspectrogram(aug_audio)
                    spectrograms.append(mel_spec)
                    labels.append(row['label'])

            if len(spectrograms) % 100 == 0:
                print(f"Progress: {len(spectrograms)}/{total}")

        if spectrograms:
            widths = [s.shape[1] for s in spectrograms]
            target_width = max(set(widths), key=widths.count)

            normalized_specs = []
            for spec in spectrograms:
                if spec.shape[1] < target_width:
                    padded = np.pad(spec, ((0, 0), (0, target_width - spec.shape[1])), mode='constant')
                    normalized_specs.append(padded)
                elif spec.shape[1] > target_width:
                    normalized_specs.append(spec[:, :target_width])
                else:
                    normalized_specs.append(spec)

            X = np.array(normalized_specs)
        else:
            X = np.array(spectrograms)

        y = np.array(labels)
        X = X[..., np.newaxis]

        print(f"Final shape: {X.shape}")
        return X, y

def build_lightweight_cnn(input_shape, num_classes):
    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # Block 1
        layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 3
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # Output
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model

def train_fast(model, train_data, val_data, class_weights=None, epochs=30, batch_size=16):
    X_train, y_train = train_data
    X_val, y_val = val_data

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            'best_model_fast.keras',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    return history


def plot_training_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Validation')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    # Loss
    axes[1].plot(history.history['loss'], label='Train')
    axes[1].plot(history.history['val_loss'], label='Validation')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print("\n✓ Training plots saved as 'training_history.png'")
    plt.show()


def plot_confusion_matrix(model, X_test, y_test, label_encoder, top_n=10):
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)

    # Get top N most common classes in test set
    unique, counts = np.unique(y_test, return_counts=True)
    top_classes_idx = unique[np.argsort(counts)[-top_n:]][::-1]

    mask = np.isin(y_test, top_classes_idx)
    y_test_filtered = y_test[mask]
    y_pred_filtered = y_pred_classes[mask]

    cm = confusion_matrix(y_test_filtered, y_pred_filtered, labels=top_classes_idx)

    class_names = label_encoder.inverse_transform(top_classes_idx)

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Count'}
    )
    plt.title(f'Confusion Matrix - Top {top_n} Classes', fontsize=14, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    print("✓ Confusion matrix saved as 'confusion_matrix.png'")
    plt.show()

    print("\nPer-class accuracy (top classes):")
    print("-" * 40)
    for i, class_idx in enumerate(top_classes_idx):
        class_name = label_encoder.inverse_transform([class_idx])[0]
        class_acc = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
        print(f"{class_name:20s}: {class_acc:.2%} ({cm[i, i]}/{cm[i].sum()})")
    print("-" * 40)


def run_fast_pipeline(dataset, use_augmentation=True, cache_dir='./cache'):
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, 'fast_spectrograms.pkl')

    generator = FastSpectrogramGenerator(
        dataset,
        target_column='species',
        min_samples_per_class=20
    )

    if os.path.exists(cache_file):
        print(f"Loading from cache...")
        with open(cache_file, 'rb') as f:
            data = pickle.load(f)
            X_train, y_train = data['train']
            X_val, y_val = data['val']
            X_test, y_test = data['test']
            generator.label_encoder = data['label_encoder']
            generator.num_classes = data['num_classes']
            generator.class_weights = data['class_weights']
        print("Cache loaded!")
    else:
        print("Generating spectrograms...")

        # Split data
        train_df, temp_df = train_test_split(
            generator.df, test_size=0.3, random_state=42,
            stratify=generator.df['label']
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.5, random_state=42,
            stratify=temp_df['label']
        )

        generator.df = train_df
        X_train, y_train = generator.generate_spectrograms(
            augment=use_augmentation,
            augment_factor=1
        )

        generator.df = val_df
        X_val, y_val = generator.generate_spectrograms(augment=False)

        generator.df = test_df
        X_test, y_test = generator.generate_spectrograms(augment=False)

        print("Saving to cache...")
        with open(cache_file, 'wb') as f:
            pickle.dump({
                'train': (X_train, y_train),
                'val': (X_val, y_val),
                'test': (X_test, y_test),
                'label_encoder': generator.label_encoder,
                'num_classes': generator.num_classes,
                'class_weights': generator.class_weights
            }, f)

    model = build_lightweight_cnn(X_train.shape[1:], generator.num_classes)
    model.summary()

    print("\nStarting training...")
    history = train_fast(
        model,
        (X_train, y_train),
        (X_val, y_val),
        class_weights=generator.class_weights,
        epochs=30,
        batch_size=16
    )

    plot_training_history(history)

    # Evaluate
    print("\n" + "=" * 60)
    print("EVALUATING ON TEST SET")
    print("=" * 60)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
    print(f"\n{'=' * 60}")
    print(f"FINAL RESULTS")
    print(f"{'=' * 60}")
    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"{'=' * 60}\n")

    print("Generating confusion matrix...")
    plot_confusion_matrix(model, X_test, y_test, generator.label_encoder)

    model.save('bird_classifier_fast.keras')
    print(f"✓ Model saved as 'bird_classifier_fast.keras'")

    with open('label_encoder_fast.pkl', 'wb') as f:
        pickle.dump(generator.label_encoder, f)
    print(f"✓ Label encoder saved as 'label_encoder_fast.pkl'")

    with open('training_summary.txt', 'w') as f:
        f.write("Bird Song Classification - Training Summary\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Number of classes: {generator.num_classes}\n")
        f.write(f"Training samples: {len(X_train)}\n")
        f.write(f"Validation samples: {len(X_val)}\n")
        f.write(f"Test samples: {len(X_test)}\n\n")
        f.write(f"Epochs trained: {len(history.history['loss'])}\n")
        f.write(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}\n\n")
        f.write(f"Final Test Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)\n")
        f.write(f"Final Test Loss: {test_loss:.4f}\n")

    print(f"✓ Training summary saved as 'training_summary.txt'\n")

    return model, history, generator


if __name__ == "__main__":
    print("CPU-OPTIMIZED VERSION")
    print("=" * 50)

    dataset = BirdSongDataset(
        csv_path='bird_songs_metadata.csv',
        audio_dir='wavfiles/',
        sample_rate=16000,
        duration=3
    )

    model, history, generator = run_fast_pipeline(
        dataset,
        use_augmentation=True
    )

    print("\nTraining complete!")