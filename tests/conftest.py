
import pytest
from pathlib import Path

from tests.helpers import create_synthetic_dataset, make_synthetic_metadata


@pytest.fixture
def tmp_data(tmp_path):
    return create_synthetic_dataset(tmp_path, n=10, image_size=64)


@pytest.fixture
def sample_metadata():
    return make_synthetic_metadata(n=10)
