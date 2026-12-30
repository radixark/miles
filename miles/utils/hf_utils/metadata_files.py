import logging
import shutil
from pathlib import Path

from transformers.utils.hub import CHAT_TEMPLATE_DIR

from miles.utils.hf_utils.config import HF_EXPORT_COMPLETE_MARKER

logger = logging.getLogger(__name__)

_HF_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")


def _is_hf_metadata_file(path: Path) -> bool:
    # Only the destination writer can certify completion or index its shards.
    if path.name == HF_EXPORT_COMPLETE_MARKER:
        return False
    return path.is_file() and path.suffix not in _HF_WEIGHT_SUFFIXES and not path.name.endswith(".index.json")


def copy_hf_metadata_files(hf_checkpoint: str, destination: Path) -> None:
    """Copy the config, tokenizer and other non-weight files of ``hf_checkpoint`` next to exported weights."""
    base_checkpoint = Path(hf_checkpoint)
    if not base_checkpoint.is_dir():
        logger.warning(f"hf_checkpoint {hf_checkpoint} is not a local dir; metadata not copied to {destination}")
        return
    for meta_file in base_checkpoint.iterdir():
        if _is_hf_metadata_file(meta_file):
            shutil.copy2(meta_file, destination / meta_file.name)

    # Transformers keeps the default template at the root and named templates in a subdirectory.
    templates = base_checkpoint / CHAT_TEMPLATE_DIR
    if templates.is_dir():
        for template in templates.iterdir():
            if template.suffix == ".jinja" and template.is_file():
                (destination / CHAT_TEMPLATE_DIR).mkdir(exist_ok=True)
                shutil.copy2(template, destination / CHAT_TEMPLATE_DIR / template.name)
