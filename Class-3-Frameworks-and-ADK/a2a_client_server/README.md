# An ADK agent as an A2A server, and two clients

An agent that explains Google's Agent Development Kit (ADK) and its construction
patterns is exposed over the Agent-to-Agent (A2A) protocol. Two clients then consume it:
one written with the A2A SDK, which any program could use, and one written with ADK,
where the remote agent takes the place of a local one.

```mermaid
flowchart LR
    S[client.py: A2A SDK] -->|A2A over HTTP| R[server.py: to_a2a]
    D[client.py: RemoteA2aAgent] -->|A2A over HTTP| R
    R --> E[agent.py: adk_patterns_expert] --> G[Gemini]
```

## How it is built

- `agent.py` defines `root_agent`, an ordinary ADK agent without any reference to A2A.
- `server.py` passes it to `to_a2a`, which derives the agent card from the name and
  description of the agent and returns a web application. The host and port must be given
  to `to_a2a` as well as to the web server, because the card advertises them.
- `client.py` fetches the card from `/.well-known/agent-card.json` and sends the question
  to the address found in it. `ask_with_sdk` reads the answer from the artifacts of the
  finished task. `ask_with_adk` runs a `RemoteA2aAgent` in a local runner; in a larger
  system that object would be one of the `sub_agents` of a coordinator.

A failure of the remote agent is not an HTTP error: the reply arrives normally, with a task
in the state `failed`. Both functions check for this and raise `RemoteAgentError`.

## How to run it

```bash
pip install "google-adk[a2a]==2.17.1" python-dotenv
cd Class-3-Frameworks-and-ADK
echo "GOOGLE_API_KEY=<your key>" > a2a_client_server/.env
python -m a2a_client_server.server
```

In a second terminal, from the same folder:

```bash
python -m a2a_client_server.client "When is a workflow better than a coordinator agent?"
```

The agent can also be used without A2A, with `adk run a2a_client_server` or
`adk web a2a_client_server`.

Example queries:

- What is the supervisor and workers pattern in ADK?
- What is the difference between MCP and A2A?
- How do I expose an existing agent so that another team can use it?

The server listens only on the local machine and does not authenticate its callers.

## References

- [ADK: exposing an agent over A2A](https://adk.dev/a2a/quickstart-exposing/)
- [ADK: consuming a remote agent](https://adk.dev/a2a/quickstart-consuming/)
