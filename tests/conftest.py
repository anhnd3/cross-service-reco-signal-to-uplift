import pytest

from csr.modules.adoption.synthetic import generate


@pytest.fixture(scope="session")
def events():
    return generate(n_users=400, n_days=212, seed=3)
