"""Offline checks for evidence cards and guarded PR refreshes."""

import importlib.util
import json
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

SPEC = importlib.util.spec_from_file_location(
    "evidence_cards", Path(__file__).resolve().parents[1] / "scripts/generate_evidence_cards.py"
)
cards = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cards)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    prs = [{"repo": "owner/repo", "number": 1, "title": 'Fix & < > " \''}]
    facts = {
        "checked": "2026-11-29",
        "tiles": [{"live": True, "label": "pull requests"}] + [{"value": str(i), "label": "a fact"}
                                     for i in range(3)],
    }
    results = {
        "title": "Results",
        "subtitle": "A measured comparison",
        "rows": [{
            "project": "project", "metric": "cost", "mine": 0.0819, "base": 0.0735,
            "mine_label": "my method", "base_label": "plain rule", "unit": "%",
            "higher_is_better": False, "caveat": "Small sample & limited evidence",
        }],
    }
    for name, value in [("prs", prs), ("facts", facts), ("results", results)]:
        (data / f"{name}.json").write_text(json.dumps(value))
    monkeypatch.setattr(cards, "DATA_DIR", str(data))
    monkeypatch.setattr(cards, "OUT_DIR", str(tmp_path / "assets"))
    return data, tmp_path / "assets"


def test_owner_and_denylist():
    def item(repo):
        return {
            "repository_url": f"https://api.github.com/repos/{repo}",
            "number": 7, "title": "fix", "pull_request": {"merged_at": None},
            "closed_at": "2026-11-29", "html_url": "https://github.com/pr/7",
        }

    result = cards.upstream_prs([item(repo) for repo in [
        "shaikn6/mine", "SHAIKN6/also-mine", next(iter(cards.DENYLIST)), "upstream/project"
    ]])
    assert [pr["repo"] for pr in result] == ["upstream/project"]
    assert result[0]["merged"] == "2026-11-29"


@pytest.mark.parametrize("count, refreshed, message", [
    (1, [], "zero"), (2, [{"repo": "upstream/project"}], "dropped"),
])
def test_refresh_guards(workspace, monkeypatch, capsys, count, refreshed, message):
    data, output = workspace
    path = data / "prs.json"
    path.write_text(json.dumps([{"repo": "upstream/project"}] * count))
    before = path.read_bytes()
    monkeypatch.setattr(cards, "fetch_prs", lambda: refreshed)
    assert cards.main(["--fetch"]) != 0
    assert message in capsys.readouterr().err
    assert path.read_bytes() == before
    assert not output.exists()


@pytest.mark.parametrize("error", [ValueError("Invalid JSON"), OSError("HTTP failed")])
def test_fetch_errors_preserve_files(workspace, monkeypatch, error):
    data, output = workspace
    before = (data / "prs.json").read_bytes()

    def fail():
        raise error

    monkeypatch.setattr(cards, "fetch_prs", fail)
    assert cards.main(["--fetch"]) == 1
    assert (data / "prs.json").read_bytes() == before
    assert not output.exists()


@pytest.mark.parametrize("mine, base, higher, expected", [
    (2, 1, True, "mine won"), (1, 2, True, "baseline won"),
    (1, 2, False, "mine won"), (2, 1, False, "baseline won"),
    (1, 1, True, "tie"),
])
def test_winner(mine, base, higher, expected):
    assert cards.winner({"mine": mine, "base": base, "higher_is_better": higher}) == expected


def test_outputs_and_escaping(workspace, monkeypatch):
    _, output = workspace

    def forbidden():
        pytest.fail("offline mode attempted a fetch")

    monkeypatch.setattr(cards, "fetch_prs", forbidden)
    assert cards.main([]) == 0
    assert {path.name for path in output.iterdir()} == {
        "evidence-dark.svg", "evidence-light.svg", "ticker-dark.svg", "ticker-light.svg",
        "results-dark.svg", "results-light.svg",
    }
    for path in output.iterdir():
        svg = path.read_text()
        root = ET.fromstring(svg)
        assert root.attrib["role"] == "img"
        assert "NaN" not in svg and "None" not in svg
        if path.name.startswith("ticker"):
            assert "1 pull requests, 1 repositories" in svg
            assert 'Fix & < > " \'' in ''.join(root.itertext())
            assert "&amp;" in svg and "&lt;" in svg and "&gt;" in svg
            assert "&quot;" in svg and "&#x27;" in svg
        if path.name.startswith("results"):
            assert "baseline won" in svg
            assert "0.0819%" in svg
        assert "prefers-reduced-motion" in svg


def test_decimal_values_are_preserved():
    assert cards.format_value(Decimal("0.760")) == "0.760"
    assert cards.format_value(Decimal("0.0819"), "%") == "0.0819%"
