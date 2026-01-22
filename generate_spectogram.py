# def generate_spectogram(file_audio, identifier):
#     audio_data, sample_rate = librosa.load(path_to_wav + file_audio)
#     spec_mel = librosa.feature.melspectrogram(y=audio_data, sr=sample_rate)
#     spec_mel = librosa.power_to_db(spec_mel, ref=np.max)
#     figure, axis = plt.subplots(figsize=(15, 5))
#     axis.set_title("Mel Spectrogram")
#     plt.suptitle(identifier)
#     librosa.display.specshow(spec_mel, x_axis='time', y_axis='log', ax=axis)
#     return ipd.Audio(path_to_wav + file_audio, rate=sample_rate)