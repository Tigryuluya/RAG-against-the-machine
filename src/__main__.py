import fire
from .wrapper.cli import RagCLI

"""
Application entry point.

Initializes the command-line interface using Google's Fire
library and exposes RagCLI commands to the user.
"""

if __name__ == "__main__":
    fire.Fire(RagCLI)
