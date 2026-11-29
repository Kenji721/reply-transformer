"""Preview greedy reply bytes from a saved smoke checkpoint."""
import torch

from .config import EOS, WINDOW
from .models import Decoder


@torch.inference_mode()
def preview(checkpoint, prompt, limit=32):
    model = Decoder().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    ids = list(prompt)
    generated = []
    for _ in range(min(limit, WINDOW - len(ids) + 1)):
        scores = model(torch.tensor([ids]))[0, -1]
        token = int(scores.argmax())
        if token == EOS:
            break
        ids.append(token)
        generated.append(token)
    return bytes(generated)
