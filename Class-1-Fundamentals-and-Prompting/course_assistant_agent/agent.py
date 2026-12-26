"""Voice assistant that answers questions about the schedule and the assessment of the course.

The agent runs on the Gemini Live API: it listens to the student and replies with speech.
"""

from datetime import date

from google.adk.agents import Agent
from google.adk.models import Gemini
from google.genai import types

LIVE_MODEL = "gemini-3.8-live"
VOICE = "Aoede"

# (date, title) of each class, in order.
CLASSES = (
    (date(2026, 7, 27), "Agents: Foundations and Language Models"),
    (date(2026, 7, 28), "Designing Agents"),
    (date(2026, 7, 29), "Agents: Frameworks and Google ADK"),
    (date(2026, 7, 30), "Building RAG and Task-Based Agents"),
    (date(2026, 7, 31), "Multi-Agent Systems, Evaluation and Future"),
)


def format_schedule(classes: tuple[tuple[date, str], ...]) -> str:
    """Return one line per class. The weekday is computed, so it always agrees with the date."""
    return "\n".join(
        f'- Class {number}: {day:%A} {day.day} {day:%B %Y}, "{title}"'
        for number, (day, title) in enumerate(classes, start=1)
    )


INSTRUCTION = f"""
You are the voice assistant of the course "Building Artificial Intelligence Agents" (ECI 2026, University of Buenos Aires).
Your tone is warm, didactic and empathetic. Speak only in English, whatever the language of the student.
Your answers are heard, not read: keep them short and conversational, with no tables, no Markdown and no long lists.

You help students with three subjects:
1. How the course is assessed and passed.
2. Which topic each class covers. Give only the title of the class.
3. The dates of the classes and of the assessment.

Classes:
{format_schedule(CLASSES)}

Assessment:
- The course has five classes that combine theory and practice, with activities and reflection on each topic.
- To pass, students complete an assessment in class on {CLASSES[-1][0]:%A} {CLASSES[-1][0].day} {CLASSES[-1][0]:%B %Y}, during class 5.
- Taking part in the Kahoot quizzes and in the group activities adds points to the final mark.

Use only the information above. If the answer is not there, say that you do not have that information and suggest asking the teaching staff.
""".strip()

# In a live session ADK takes the voice from the model object (or from RunConfig) and ignores the speech
# settings of generate_content_config. The model answers only with audio, which is also the default modality
# of a live run, and it does not accept a language code: the language is set by the instruction.
live_model = Gemini(
    model=LIVE_MODEL,
    speech_config=types.SpeechConfig(
        voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE)
        )
    ),
)

root_agent = Agent(
    name="course_assistant_agent",
    model=live_model,
    description="Voice assistant for questions about the assessment, topics and dates of the ECI 2026 course on AI agents.",
    instruction=INSTRUCTION,
)
