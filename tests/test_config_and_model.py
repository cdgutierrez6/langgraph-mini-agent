import pytest

from mini_agent import ConfigError, load_settings
from mini_agent.config import DEFAULT_DB_PATH, DEFAULT_MAX_STEPS
from mini_agent.model import build_live_model
from mini_agent.scripted_model import ScriptedChatModel, say


def test_defaults_when_the_environment_is_empty():
    s = load_settings({})
    assert (s.model, s.max_steps, s.db_path, s.trace_content) == (
        None,
        DEFAULT_MAX_STEPS,
        DEFAULT_DB_PATH,
        False,
    )


def test_values_come_from_the_environment():
    s = load_settings(
        {
            "ANTHROPIC_MODEL": "some-model-id",
            "MINI_AGENT_MAX_STEPS": "9",
            "MINI_AGENT_DB": "x.sqlite",
            "MINI_AGENT_TRACE_CONTENT": "TRUE",
        }
    )
    assert (s.model, s.max_steps, s.db_path, s.trace_content) == (
        "some-model-id",
        9,
        "x.sqlite",
        True,
    )


@pytest.mark.parametrize("raw", ["abc", "0", "-3", ""])
def test_an_invalid_step_budget_is_a_config_error(raw):
    with pytest.raises(ConfigError, match="MINI_AGENT_MAX_STEPS"):
        load_settings({"MINI_AGENT_MAX_STEPS": raw})


def test_the_live_model_id_is_required_and_never_defaulted():
    with pytest.raises(ConfigError, match="ANTHROPIC_MODEL"):
        build_live_model(load_settings({}))


def test_the_live_model_is_built_from_the_configured_id(monkeypatch):
    monkeypatch.setenv(
        "ANTHROPIC_API_KEY", "test-key-not-real"
    )  # construction does not call the network
    model = build_live_model(load_settings({"ANTHROPIC_MODEL": "configured-model-id"}))
    assert model.model == "configured-model-id"
    assert model.max_retries == 2


def test_the_scripted_model_is_stateless_so_a_new_instance_continues_the_thread():
    script = [say("first"), say("second")]
    from langchain_core.messages import AIMessage, HumanMessage

    history = [HumanMessage("q"), AIMessage("first"), HumanMessage("q2")]
    assert ScriptedChatModel(script=script).invoke(history).content == "second"
