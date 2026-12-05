import pytest

from tiny_rec import cli
from tiny_rec.simulation import DOCS, READER, behavior, event, stream, uncertainty


def test_separate_streams_and_behavior_worlds():
    a, b = stream(42, "future"), stream(42, "future")
    assert behavior(READER, True, a) == behavior(READER, True, b)
    assert stream(42, "history").random() != stream(42, "future").random()
    for domain in (READER, DOCS):
        confident = behavior(domain, True, stream(42))
        uninterested = behavior(domain, False, stream(42))
        assert confident.hidden_probability > uninterested.hidden_probability
        assert not event("v", "doc", "open", 0).get("hidden_probability")


def test_actor_effect_has_assigned_user_denominator():
    result = uncertainty([0, 1, 3], [1, 1, 2], stream(3))
    assert result["difference"] == 0.0
    assert result["ci95"][0] < 0 < result["ci95"][1]
    assert result["actors_per_arm"] == [3, 3]


def test_missing_simulation_extra_explains_install_before_creating_output(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        cli, "find_spec", lambda name: None if name == "matplotlib" else True
    )
    output = tmp_path / "replay"
    with pytest.raises(SystemExit) as error:
        cli.main(["simulate", "--output", str(output)])
    assert error.value.code == 2
    assert "uv run --extra simulation tiny-rec simulate" in capsys.readouterr().err
    assert not output.exists()
