"""G3a: the CLI must refuse anything that touches the locked test before the pre-registration tag exists."""
import pytest
from typer.testing import CliRunner

from csr.cli import app
from csr.modules.adoption.index import prereg_frozen

pytestmark = pytest.mark.skipif(prereg_frozen(__import__("pathlib").Path(__file__).resolve().parents[2]),
                                reason="a1-prereg exists: the guard is open by design")
runner = CliRunner()


@pytest.mark.parametrize("args", [
    ["adoption", "samples", "--split", "test"],
    ["adoption", "samples", "--split", "train,val,gap"],
    ["adoption", "features", "--split", "test"],
    ["adoption", "samples", "--scope", "full"],
    ["adoption", "index", "--scope", "full"],
    ["adoption", "run", "--split", "test"],
])
def test_locked_test_commands_are_refused(args):
    res = runner.invoke(app, args)
    assert res.exit_code != 0
    assert "a1-prereg" in res.output
