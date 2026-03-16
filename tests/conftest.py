"""Shared pytest fixtures and configuration."""
import sys
from pathlib import Path

# Make the project root importable when running tests without installing
sys.path.insert(0, str(Path(__file__).parent.parent))
