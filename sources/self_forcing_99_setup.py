"""Load the pinned upstream Wan modules without importing unrelated training packages."""
import os
from pathlib import Path
import sys
import types

ROOT = Path(os.environ.get("TIDEKV_ROOT", "/home/ws/work/kv_video_exp"))
SOURCE = ROOT / "src/self_forcing99"
RUN = ROOT / "runs/self_forcing99"
PROMPTS = [
    "A quiet coastal road at dusk, camera gliding steadily forward past pine trees.",
    "A quiet coastal road at dusk, camera turning left toward the ocean and waves.",
]


def configure():
    os.chdir(RUN / "stage")
    sys.path.insert(0, str(SOURCE))
    for name in ("wan", "wan.modules"):
        package = types.ModuleType(name)
        package.__path__ = [str(SOURCE.joinpath(*name.split(".")))]
        sys.modules[name] = package


def encode():
    configure()
    import torch
    from utils.wan_wrapper import WanTextEncoder
    torch.set_num_threads(4)
    with torch.inference_mode():
        encoder = WanTextEncoder().to(device="cuda", dtype=torch.bfloat16).eval()
        embeddings = encoder(PROMPTS)["prompt_embeds"].cpu()
        assert embeddings.isfinite().all() and not torch.equal(embeddings[0], embeddings[1])
        torch.save(embeddings, RUN / "context.pt")
        print("encoded", tuple(embeddings.shape), flush=True)


if __name__ == "__main__":
    encode()
