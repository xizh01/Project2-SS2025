"""This module adds the repository path to the system path, enabling imports from different folders."""

from pathlib import Path
import sys


REPOSITORY_DIRECTORY: str = "projekt2ss25"


# Get current working directory
cwd = Path.cwd()

# Build the repository path
repository_path = Path()
for folder in cwd.parts:
    repository_path /= folder
    if folder == REPOSITORY_DIRECTORY:
        break

# Convert repository_path to a string and append it to the system path
sys.path.append(str(repository_path))

REPOSITORY_PATH: Path = repository_path
