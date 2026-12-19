"""Speaker embedding backend.

Default: SpeechBrain ECAPA-TDNN (public model, no Hugging Face token needed).
Any object with `embed(waveform: np.ndarray) -> np.ndarray` can be used instead
(this is how the unit tests run without downloading a model).
"""
import numpy as np


class SpeechBrainEmbedder:
    MODEL = "speechbrain/spkrec-ecapa-voxceleb"

    def __init__(self, savedir: str = "models_cache/spkrec-ecapa-voxceleb"):
        import torch

        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:  # older SpeechBrain
            from speechbrain.pretrained import EncoderClassifier

        self._torch = torch
        kwargs = dict(source=self.MODEL, savedir=savedir, run_opts={"device": "cpu"})
        # Windows without Developer Mode cannot create symlinks -> copy files instead.
        try:
            from speechbrain.utils.fetching import LocalStrategy

            kwargs["local_strategy"] = LocalStrategy.COPY
        except Exception:
            pass
        try:
            self._model = EncoderClassifier.from_hparams(**kwargs)
        except TypeError:
            kwargs.pop("local_strategy", None)
            self._model = EncoderClassifier.from_hparams(**kwargs)

    def embed(self, waveform: np.ndarray) -> np.ndarray:
        tensor = self._torch.from_numpy(np.asarray(waveform, dtype=np.float32)).unsqueeze(0)
        with self._torch.no_grad():
            emb = self._model.encode_batch(tensor)
        return emb.squeeze().cpu().numpy().astype(np.float32)
