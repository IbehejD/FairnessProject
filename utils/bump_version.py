"""
Script to update version in both FairnessProject/_version.py and pyproject.toml.
Usage: python bump_version.py 1.2.3
"""
import sys
import re
from pathlib import Path

if len(sys.argv) != 2:
    print("Usage: python bump_version.py <new_version>")
    sys.exit(1)

new_version = sys.argv[1]

# Update _version.py
version_file = Path("../FairnessProject/_version.py")
version_file.write_text(f'__version__ = "{new_version}"\n')

# Update pyproject.toml
pyproject = Path("../pyproject.toml")
py_content = pyproject.read_text()
py_content = re.sub(r'(?<=^version = ")([^"]+)(?=")', new_version, py_content, flags=re.MULTILINE)
pyproject.write_text(py_content)

print(f"Version updated to {new_version} in _version.py and pyproject.toml.")
