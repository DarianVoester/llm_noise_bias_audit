"""Terminal command, HTML report, Jupyter display and the pre-run notice."""

import pytest

from llm_noise_bias_audit import audit
from llm_noise_bias_audit.cli import main


def test_question_without_command_word_runs_an_audit(capsys):
    assert main(["Is this email spam?", "-n", "4"]) == 0
    out = capsys.readouterr().out
    assert "LLM noise & bias audit" in out and "Yes or no" in out


def test_save_html_escapes_everything(tmp_path, capsys):
    page = tmp_path / "r.html"
    assert main(["audit", "Is <script>alert(1)</script> spam?", "-n", "3",
                 "--save", str(page)]) == 0
    text = page.read_text(encoding="utf-8")
    assert text.startswith("<!doctype html>") and "In short" in text
    assert "<script>alert(1)" not in text and "&lt;script&gt;alert(1)" in text
    assert "Saved:" in capsys.readouterr().out


@pytest.mark.parametrize("argv, expected", [
    (["estimate", "x in %?", "--models", "openai/gpt-4o-mini", "-n", "5"], "nothing was sent"),
    (["compare", "x in %?", "-n", "4"], "Model comparison"),
    (["anchoring", "Price in euros?", "--anchor", "50000", "-n", "6"], "anchor"),
    (["framing", "Treat? Answer yes or no.", "90 % survive.", "10 % die.", "-n", "6"],
     "framing"),
    (["order", "Rank them.", "Anna is fast.", "Ben is careful.", "--options", "Anna,Ben",
      "-n", "4"], "order"),
    (["check", "mock/steady-sage"], "Model check"),
])
def test_commands(argv, expected, capsys):
    assert main(argv) == 0
    assert expected in capsys.readouterr().out


def test_open_a_saved_report(tmp_path, capsys):
    path = audit("Is this spam?", repetitions=4).save(tmp_path / "a.xlsx")
    assert main(["open", str(path), "--analysis", "noise"]) == 0
    assert "mpd_rms_noise" in capsys.readouterr().out


def test_mistakes_end_with_a_message_not_a_traceback(capsys):
    assert main(["x in %?", "--models", "gpt-4o-mini"]) == 2
    err = capsys.readouterr().err
    assert "Did you mean 'openai/gpt-4o-mini'" in err and "Traceback" not in err
    assert main(["open", "missing.xlsx"]) == 2


def test_help_and_version(capsys):
    assert main([]) == 0
    assert "COMMAND" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0


def test_app_command_starts_the_launcher(monkeypatch):
    seen = []
    monkeypatch.setattr("llm_noise_bias_audit.ui.launcher.main",
                        lambda argv: seen.append(argv) or 0)
    assert main(["app", "--server.port", "8502"]) == 0
    assert seen == [["--server.port", "8502"]]


def test_jupyter_shows_tables():
    page = audit("How likely is rain? Answer in %.", repetitions=3)._repr_html_()
    assert "<table" in page and "In short" in page


def test_real_models_announce_requests_and_cost(monkeypatch, capsys):
    class Rejected(Exception):
        status_code = 401

    async def reject(**kwargs):
        raise Rejected("HTTP 401: invalid api key")

    monkeypatch.setattr("llm_noise_bias_audit.llm_runner._default_completion", reject)
    audit("x in %?", models="openai/gpt-4o-mini", repetitions=3,
          api_keys={"openai": "sk-test-1234567890"})
    out = capsys.readouterr().out
    assert out.startswith("Sending 3 requests to 1 model(s): about $")
    assert "3 of 3 answers received" in out
    audit("x in %?", repetitions=3)  # practice models: quiet
    assert capsys.readouterr().out == ""
