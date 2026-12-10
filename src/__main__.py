import fire
from .wrapper.cli import RagCLI

if __name__ == "__main__":
    """
        This is the starting point for launching the program.
        I use Google's Fire library to avoid having -
        to implement my own parsing system.
        This library reads the flags provided by the user and -
        searches for them in the RagCLI class,
        and if a method name matches a user-provided flag,
        it calls that method.
    """
    fire.Fire(RagCLI)
