import torch

from chatterbox.models.s3gen.utils.mel import mel_spectrogram


def test_mel_spectrogram_with_different_settings():
    waveform = torch.linspace(-1, 1, 4096)
    first = mel_spectrogram(waveform, num_mels=80)
    second = mel_spectrogram(waveform, num_mels=40, win_size=960)
    assert second.shape[1] == 40
    torch.testing.assert_close(mel_spectrogram(waveform, num_mels=80), first)
