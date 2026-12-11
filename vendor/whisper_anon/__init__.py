# torchaudio >= 2.9 removed list_audio_backends(); shim it so speechbrain 1.0.3 can import.
import torchaudio as _ta
if not hasattr(_ta, "list_audio_backends"):
    _ta.list_audio_backends = lambda: []
