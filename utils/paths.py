"""
Repository path constants.

Centralises the location of shared resources so that every notebook can load datasets
from the same place, whatever the folder it is executed from.
"""

from pathlib import Path

#: Absolute path of the repository root (the parent of the ``utils`` package).
REPO_ROOT: Path = Path(__file__).resolve().parent.parent

#: Shared dataset directory. torchvision datasets (MNIST, CIFAR-10) are downloaded here
#: automatically; it is git-ignored.
DATA_DIR: Path = REPO_ROOT / "data"
