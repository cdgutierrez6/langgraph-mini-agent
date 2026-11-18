import pytest

from mini_agent.cli import EXIT_ERROR, EXIT_OK, EXIT_PENDING, main


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in (
        "ANTHROPIC_MODEL",
        "ANTHROPIC_API_KEY",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "MINI_AGENT_DB",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # a stray .env or .mini_agent folder must never leak between tests


def demo(*extra, db):
    return main(
        ["ask", "--demo", "--scenario", "ticket", "--db", str(db), "--thread", "t1", *extra]
    )


def test_demo_approved_opens_the_ticket_and_prints_the_trace(tmp_path, capsys):
    assert demo("--approve", db=tmp_path / "c.sqlite") == EXIT_OK
    out = capsys.readouterr().out
    assert "Approval required before running:" in out
    assert "open_incident_ticket(" in out
    assert "I opened a high-severity ticket for VH-102" in out
    assert "--- trace ---" in out and "agent.run" in out and "node approval" in out


def test_demo_rejected_does_not_open_the_ticket(tmp_path, capsys):
    assert demo("--reject", db=tmp_path / "c.sqlite") == EXIT_OK
    assert "I did not open a ticket" in capsys.readouterr().out


def test_without_a_decision_and_without_a_terminal_the_run_pauses_then_resumes(tmp_path, capsys):
    db = tmp_path / "c.sqlite"
    assert demo(db=db) == EXIT_PENDING
    out = capsys.readouterr().out
    assert "Paused" in out and "mini-agent resume --thread t1 --demo --scenario ticket" in out

    # A second invocation (a new process in real life) resumes from the SQLite checkpoint.
    code = main(
        ["resume", "--demo", "--scenario", "ticket", "--db", str(db), "--thread", "t1", "--approve"]
    )
    assert code == EXIT_OK
    assert "I opened a high-severity ticket" in capsys.readouterr().out


@pytest.fixture
def at_a_terminal(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)


def answer(monkeypatch, value):
    def fake_input(prompt=""):
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr("builtins.input", fake_input)


@pytest.mark.parametrize(
    ("typed", "outcome"), [("y", "I opened a high-severity"), ("YES", "I opened a high-severity")]
)
def test_typing_yes_at_the_prompt_approves(
    tmp_path, capsys, monkeypatch, at_a_terminal, typed, outcome
):
    answer(monkeypatch, typed)
    assert demo(db=tmp_path / "c.sqlite") == EXIT_OK
    assert outcome in capsys.readouterr().out


@pytest.mark.parametrize("typed", ["n", "", "maybe", "no"])
def test_anything_but_yes_at_the_prompt_rejects(
    tmp_path, capsys, monkeypatch, at_a_terminal, typed
):
    answer(monkeypatch, typed)
    assert demo(db=tmp_path / "c.sqlite") == EXIT_OK
    assert "I did not open a ticket" in capsys.readouterr().out


@pytest.mark.parametrize("closed", [EOFError(), KeyboardInterrupt()])
def test_a_closed_terminal_or_ctrl_c_leaves_the_run_paused_instead_of_crashing(
    tmp_path, capsys, monkeypatch, at_a_terminal, closed
):
    answer(monkeypatch, closed)
    db = tmp_path / "c.sqlite"
    assert demo(db=db) == EXIT_PENDING
    assert "Paused" in capsys.readouterr().out
    # ...and it really is resumable afterwards.
    code = main(
        ["resume", "--demo", "--scenario", "ticket", "--db", str(db), "--thread", "t1", "--approve"]
    )
    assert code == EXIT_OK


def test_no_trace_flag_hides_the_tree(tmp_path, capsys):
    assert demo("--approve", "--no-trace", db=tmp_path / "c.sqlite") == EXIT_OK
    assert "--- trace ---" not in capsys.readouterr().out


def test_read_scenario_needs_no_approval(tmp_path, capsys):
    code = main(["ask", "--demo", "--scenario", "read", "--db", str(tmp_path / "c.sqlite")])
    assert code == EXIT_OK
    out = capsys.readouterr().out
    assert "Approval required" not in out and "VH-101 is moving normally" in out


def test_resume_on_a_thread_that_is_not_paused_is_an_error(tmp_path, capsys):
    code = main(
        ["resume", "--demo", "--db", str(tmp_path / "c.sqlite"), "--thread", "nobody", "--approve"]
    )
    assert code == EXIT_ERROR
    assert "not waiting for approval" in capsys.readouterr().err


def test_a_live_run_without_a_model_id_explains_what_to_set(tmp_path, capsys):
    code = main(["ask", "hello", "--db", str(tmp_path / "c.sqlite")])
    assert code == EXIT_ERROR
    assert "ANTHROPIC_MODEL" in capsys.readouterr().err


def test_a_live_run_without_a_message_is_an_error(tmp_path, capsys):
    assert main(["ask", "--db", str(tmp_path / "c.sqlite")]) == EXIT_ERROR
    assert "message is required" in capsys.readouterr().err


def test_approve_and_reject_are_mutually_exclusive(tmp_path):
    with pytest.raises(SystemExit):
        demo("--approve", "--reject", db=tmp_path / "c.sqlite")
