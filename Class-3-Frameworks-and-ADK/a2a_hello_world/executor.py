"""Bridge between the A2A server and the photon logic."""

from dataclasses import asdict

from a2a.helpers import (
    get_message_text,
    new_data_part,
    new_task_from_user_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Message, Role, Task

from .photon import UNITS, Photon, photon_from, read_quantity

REPORT_ARTIFACT = "report"
VALUES_ARTIFACT = "values"


def user_texts(task: Task, message: Message) -> list[str]:
    """Return the user's messages of a task in order, ending with `message`."""
    earlier = [
        item
        for item in task.history
        if item.role == Role.ROLE_USER and item.message_id != message.message_id
    ]
    return [get_message_text(item) for item in (*earlier, message)]


def report_lines(photon: Photon) -> list[str]:
    """Format one line per quantity, to six significant figures."""
    return [
        f"wavelength: {photon.wavelength_nm:.6g} nm",
        f"frequency: {photon.frequency_thz:.6g} THz",
        f"energy: {photon.energy_ev:.6g} eV",
    ]


class PhotonExecutor(AgentExecutor):
    """Runs one turn of a photon-conversion task.

    States: submitted, working, then completed; or input-required while the value
    or the unit is missing; or rejected when the quantity has no physical meaning.
    """

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Process the incoming message and publish the task updates."""
        message = context.message
        if message is None:
            raise ValueError("the request carries no message")

        task = context.current_task
        if task is None:
            # The protocol requires the task itself to be the first event.
            task = new_task_from_user_message(message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()

        def status_message(text: str) -> Message:
            return updater.new_agent_message([new_text_part(text)])

        try:
            value, unit = read_quantity(user_texts(task, message))
            if value is None:
                await updater.requires_input(status_message("Which value?"))
                return
            if unit is None:
                units = ", ".join(UNITS)
                await updater.requires_input(
                    status_message(f"In which unit is {value:g}? Options: {units}.")
                )
                return
            photon = photon_from(value, unit)
        except ValueError as error:
            await updater.reject(status_message(f"Rejected: {error}."))
            return

        # The report is one artifact sent in chunks: a streaming client receives
        # each line as it is produced, a blocking client receives it assembled.
        lines = report_lines(photon)
        for index, line in enumerate(lines):
            await updater.add_artifact(
                [new_text_part(line, media_type="text/plain")],
                artifact_id=f"{task.id}-{REPORT_ARTIFACT}",
                name=REPORT_ARTIFACT,
                append=index > 0,
                last_chunk=index == len(lines) - 1,
            )
        # The same numbers at full precision, for a program rather than a person.
        await updater.add_artifact(
            [new_data_part(asdict(photon), media_type="application/json")],
            artifact_id=f"{task.id}-{VALUES_ARTIFACT}",
            name=VALUES_ARTIFACT,
            last_chunk=True,
        )
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancel a task, typically one that is waiting for the user."""
        task = context.current_task
        if task is None:
            raise ValueError("there is no task to cancel")
        await TaskUpdater(event_queue, task.id, task.context_id).cancel()
