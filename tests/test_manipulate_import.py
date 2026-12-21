import subprocess
import sys


def test_manipulate_import_without_six():
    """Import Manipulate in a fresh interpreter with six unavailable."""
    subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['six'] = None; import cellconstructor.Manipulate"],
        check=True,
    )
