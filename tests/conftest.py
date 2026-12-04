import pytest

from cipher import data
from cipher.server import open_db


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "test.duckdb"
    data.build_database(path)
    return path


@pytest.fixture(scope="session")
def con(db_path):
    return open_db(db_path)
