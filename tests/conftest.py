import os

# The suite is meant to run on CPU in under a minute. Hiding the GPU has to happen
# before torch is imported, which is why it lives at the top of conftest.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def data_dir() -> str:
    """The repo's dataset folder, so tests reuse the download instead of repeating it."""
    return str(REPO_ROOT / "data")
