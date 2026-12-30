"""Play audio on the default speaker."""

from varsistant.domain import AudioChunk


def play(audio: AudioChunk) -> None:
    """Return when the sound has finished."""
    import sounddevice  # needs an audio system, so load it only when playing

    sounddevice.play(audio.samples, audio.sample_rate)
    sounddevice.wait()
