"""Read text spans back from the raw corpus files."""
from collections import OrderedDict
from pathlib import Path

from .models import MinimalSource


def read_text(path: Path) -> str:
    """Read a corpus file exactly as the indexer does.

    The same decoding (UTF-8, undecodable bytes replaced, universal
    newlines) must be used everywhere, otherwise character offsets
    would not line up with the indexed chunks.
    """
    return path.read_text(encoding="utf-8", errors="replace")


class TextReader:
    """Return the text of a :class:`MinimalSource`, caching whole files."""

    def __init__(self, root: Path = Path("."), max_files: int = 128) -> None:
        """``root`` is the directory the ``file_path`` values refer to."""
        self.root = root
        self.max_files = max_files
        self._files: "OrderedDict[str, str]" = OrderedDict()

    def _file_text(self, file_path: str) -> str:
        """Whole-file text, with a small LRU cache."""
        cached = self._files.get(file_path)
        if cached is not None:
            self._files.move_to_end(file_path)
            return cached
        text = read_text(self.root / file_path)
        self._files[file_path] = text
        if len(self._files) > self.max_files:
            self._files.popitem(last=False)
        return text

    def read(self, source: MinimalSource) -> str:
        """Text covered by ``source`` ([first, last) character range).

        Raises:
            OSError: if the file cannot be read.
        """
        text = self._file_text(source.file_path)
        return text[source.first_character_index:
                    source.last_character_index]
