"""Read and write the JSON files exchanged with the grader."""
from pathlib import Path

from pydantic import BaseModel

from .models import RagDataset, StudentSearchResults


def load_dataset(path: Path) -> RagDataset:
    """Load a question dataset (answered or not).

    Raises:
        OSError: if the file cannot be read.
        ValueError: if the JSON is malformed or has the wrong schema.
    """
    return RagDataset.model_validate_json(path.read_text(encoding="utf-8"))


def load_student_results(path: Path) -> StudentSearchResults:
    """Load a ``StudentSearchResults`` JSON file."""
    return StudentSearchResults.model_validate_json(
        path.read_text(encoding="utf-8")
    )


def save_model(model: BaseModel, directory: Path, filename: str) -> Path:
    """Write ``model`` as indented JSON and return the output path."""
    directory.mkdir(parents=True, exist_ok=True)
    out_path = directory / filename
    out_path.write_text(model.model_dump_json(indent=2), encoding="utf-8")
    return out_path
