"""This module adds the repository path to the system path, enabling imports from different folders."""

from pathlib import Path
import sys


# Get current working directory
cwd = Path.cwd()
REPOSITORY_PATH: Path = (cwd / ".." / "..").absolute()

# Convert repository_path to a string and append it to the system path
sys.path.append(str(REPOSITORY_PATH))
