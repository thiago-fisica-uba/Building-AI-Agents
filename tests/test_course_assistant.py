"""Offline tests of the voice assistant of class 1.

No model is called. `StubSession` replaces the Live API connection, which allows the test to read the
configuration that ADK would send when a live session is opened.
"""

import asyncio
import contextlib
import sys
from pathlib import Path

import pytest
from google.adk.agents.live_request_queue import LiveRequestQueue
from google.adk.runners import InMemoryRunner
from google.genai import live, types

sys.path.insert(0, str(Path(__file__).parents[1] / "Class-1-Fundamentals-and-Prompting"))

from course_assistant_agent import agent  # noqa: E402

AUDIO = b"\x00\x01" * 8


class StubSession:
    """Live session that answers with one fixed audio fragment and ends the turn."""

    session_id = "stub"

    async def receive(self):
        yield types.LiveServerMessage(
            server_content=types.LiveServerContent(
                model_turn=types.Content(
                    role="model",
                    parts=[types.Part(inline_data=types.Blob(data=AUDIO, mime_type="audio/pcm;rate=24000"))],
                )
            )
        )
        yield types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True))
        await asyncio.Event().wait()  # A real connection stays open.

    async def send_client_content(self, **kwargs) -> None:
        pass

    async def send_realtime_input(self, **kwargs) -> None:
        pass

    async def close(self) -> None:
        pass


@pytest.fixture
def live_run(monkeypatch):
    """Open a live session against the stub. Return the model, the configuration and the events."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    captured = {}

    @contextlib.asynccontextmanager
    async def connect(self, *, model, config=None):
        captured.update(model=model, config=config)
        yield StubSession()

    monkeypatch.setattr(live.AsyncLive, "connect", connect)

    async def run():
        runner = InMemoryRunner(agent=agent.root_agent, app_name="test")
        session = await runner.session_service.create_session(app_name="test", user_id="student")
        queue = LiveRequestQueue()
        queue.send_content(types.Content(role="user", parts=[types.Part(text="When is class 3?")]))
        events = []
        stream = runner.run_live(user_id="student", session_id=session.id, live_request_queue=queue)
        async with contextlib.aclosing(stream):
            async for event in stream:
                events.append(event)
                if event.turn_complete:
                    break
        return events

    events = asyncio.run(asyncio.wait_for(run(), timeout=30))
    return captured["model"], captured["config"], events


def test_schedule_covers_the_week_of_the_course():
    days = [day for day, _ in agent.CLASSES]
    assert [day.isoformat() for day in days] == [f"2026-07-{number}" for number in range(27, 32)]
    schedule = agent.format_schedule(agent.CLASSES)
    assert '- Class 1: Monday 27 July 2026, "Agents: Foundations and Language Models"' in schedule
    assert "- Class 5: Friday 31 July 2026" in schedule


def test_instruction_has_no_placeholder_for_adk_to_fill():
    # ADK replaces {name} in an instruction with a value of the session state.
    assert "{" not in agent.INSTRUCTION
    assert agent.format_schedule(agent.CLASSES) in agent.INSTRUCTION


def test_live_session_receives_voice_modality_and_instruction(live_run):
    model, config, _ = live_run
    assert model == agent.LIVE_MODEL
    assert config.response_modalities == [types.Modality.AUDIO]
    assert config.speech_config.voice_config.prebuilt_voice_config.voice_name == agent.VOICE
    assert config.speech_config.language_code is None
    assert agent.INSTRUCTION in config.system_instruction.parts[0].text


def test_audio_of_the_model_reaches_the_caller(live_run):
    _, _, events = live_run
    parts = [part for event in events if event.content for part in event.content.parts]
    assert any(part.inline_data and part.inline_data.data == AUDIO for part in parts)
