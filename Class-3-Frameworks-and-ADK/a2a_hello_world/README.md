# A minimal A2A agent: photon converter

An agent that speaks the Agent-to-Agent (A2A) protocol without any language model.
It receives the wavelength, frequency or energy of a photon in vacuum and returns all
three quantities, using $E = h\nu$ and $c = \lambda\nu$ with the exact SI constants.
Since the answer is deterministic, everything the client sees that is not a number
belongs to the protocol.

## How it is built

| File | Content |
| --- | --- |
| `photon.py` | The physics and the reading of a quantity from text. It knows nothing about A2A. |
| `executor.py` | `PhotonExecutor`, which turns a message into task updates and artifacts. |
| `server.py` | The agent card and the web application (JSON-RPC over HTTP). |
| `client.py` | A client with a blocking call, a streaming call and a two-turn task. |

The agent card is published at `/.well-known/agent-card.json`. It states what the agent
does, the address of its endpoint (`/`) and that it supports streaming. The client needs
only the base address, because it reads the rest from the card.

Each request opens a task:

```mermaid
stateDiagram-v2
    [*] --> submitted
    submitted --> working
    working --> completed: value and unit known
    working --> input_required: value or unit missing
    working --> rejected: not a physical quantity
    input_required --> working: next message
    input_required --> canceled: cancel request
```

The result consists of two artifacts. `report` is text, sent in one chunk per quantity;
a streaming client receives the lines one at a time and a blocking client receives them
together. `values` holds the same numbers as JSON at full precision, for a program that
would otherwise have to parse the text.

## How to run it

```bash
pip install "a2a-sdk[http-server]==1.4.1" uvicorn
cd Class-3-Frameworks-and-ADK
python -m a2a_hello_world.server
```

In a second terminal, from the same folder:

```bash
python -m a2a_hello_world.client "What is the energy of a 532 nm photon?"
```

Output of the client:

```text
Blocking call: What is the energy of a 532 nm photon?
state: TASK_STATE_COMPLETED
wavelength: 532 nm
frequency: 563.52 THz
energy: 2.33053 eV

Streaming call: What is the energy of a 532 nm photon?
task       TASK_STATE_SUBMITTED
status     TASK_STATE_WORKING
artifact   report: wavelength: 532 nm
artifact   report: frequency: 563.52 THz
artifact   report: energy: 2.33053 eV
artifact   values: (structured data)
status     TASK_STATE_COMPLETED

Two-turn task: 500, then THz
state: TASK_STATE_INPUT_REQUIRED
agent: In which unit is 500? Options: nm, um, GHz, THz, eV, keV.
state: TASK_STATE_COMPLETED
wavelength: 599.585 nm
frequency: 500 THz
energy: 2.06783 eV
```

Other queries: `"1.55 um"`, `"13.6 eV"`, `"2.45 GHz"`, `"400 nm and 700 nm"` (rejected, one
quantity per request). The accepted units are nm, um, GHz, THz, eV and keV.

## References

- [A2A protocol specification](https://a2a-protocol.org/latest/specification/)
