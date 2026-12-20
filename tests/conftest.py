import os
import shutil

os.environ["VOICEFORGE_DATABASE_URL"] = "sqlite:////tmp/test_voiceforge.db"
os.environ["VOICEFORGE_DATA_ROOT"] = "./test_data"

import pytest
from fastapi.testclient import TestClient

from voiceforge.api import app
from voiceforge.db import Base, engine


@pytest.fixture(autouse=True)
def clean_state():
    shutil.rmtree("test_data", ignore_errors=True)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)
    shutil.rmtree("test_data", ignore_errors=True)


@pytest.fixture
def client():
    with TestClient(app) as value:
        yield value

