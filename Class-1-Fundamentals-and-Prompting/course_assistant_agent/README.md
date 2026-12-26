# Course assistant agent

A voice assistant that answers questions about the course: the title and date of each class, and how the course is
assessed. The student speaks and the agent replies with speech over the Gemini Live API.

```mermaid
flowchart LR
    student[Student] -- audio --> web[ADK web interface]
    web -- bidirectional stream --> model[gemini-3.8-live]
    model -- audio --> web --> student
    instruction[Schedule and assessment rules] --> model
```

## How it is built

- `agent.py` defines `root_agent`, a single ADK agent without tools. The information it needs is small and fixed, so it is
  written in the instruction, together with the order to say so when a question falls outside it.
- The schedule is stored as dates and the weekdays are computed from them.
- The voice (`Aoede`) is set on the `Gemini` model object. ADK does not forward the speech settings of
  `generate_content_config` to a live session.
- Native audio models choose the language by themselves and take no language code. The instruction fixes it to English.

## How to run it

Requirements: Python 3.11 or later, `pip install google-adk` and a Gemini API key. Create the file
`course_assistant_agent/.env`:

```
GOOGLE_API_KEY=<key>
```

Start the web interface from the folder that contains the agent:

```bash
cd Class-1-Fundamentals-and-Prompting
adk web
```

Open http://localhost:8000, select `course_assistant_agent` and press the microphone button. The model serves only live
sessions, so the agent cannot be used with `adk run`, which sends ordinary text requests.

## Example queries

- "When is the class about Google ADK?"
- "How do I pass the course?"
- "What is the topic of the last class?"
- "Which room is the class in?" This is not in the instruction, so the agent should say that it does not know.

## Tests

`tests/test_course_assistant.py` checks the schedule and opens a live session against a stub connection to verify the
configuration that would be sent to the API. It needs `pytest` but no key, and is run from the root of the repository:

```bash
python -m pytest tests/test_course_assistant.py
```
