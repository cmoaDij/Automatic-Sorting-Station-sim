"""Load SAM model/processor pairs; caller owns prompts and acceptance thresholds."""

from calibrated_scene_reconstruction.core.environment import setting
from calibrated_scene_reconstruction.core.paths import ROOT


def load_sam3(device="cuda", *, local_files_only=False, **model_options):
    from transformers import Sam3Model, Sam3Processor

    local_model = ROOT / ".tools" / "checkpoints" / "sam3"
    default_model = str(local_model) if local_model.is_dir() else "facebook/sam3"
    source = setting("SAM3_MODEL", default_model)
    model = Sam3Model.from_pretrained(source, local_files_only=local_files_only, **model_options).to(device).eval()
    processor = Sam3Processor.from_pretrained(source, local_files_only=local_files_only)
    return model, processor
