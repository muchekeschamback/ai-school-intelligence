import asyncio
import time
from pathlib import Path

from tetherto.qvac_sdk import (
    Client,
    completion,
    load_model,
    unload_model,
)

from tetherto.qvac_sdk.models import LLAMA_3_2_1B_INST_Q4_0

from school_tools import execute_tool
from intent_router import recognize_intent


SYSTEM_PROMPT = """
You select school data tools.

Return exactly one line.
Do not explain or calculate anything.

Available commands:

count_students
subject_average|subject
top_students|number
students_below|subject|threshold
unsupported

Subjects:
mathematics, english, computer_science

Examples:

How many students are enrolled?
count_students

Who is the best student?
top_students|1

Who are the top three students?
top_students|3

What is the average English score?
subject_average|english

Which students scored below 40 in Mathematics?
students_below|mathematics|40

What is the capital of Kenya?
unsupported
""".strip()


def parse_tool_request(text):
    parts = [
        part.strip()
        for part in text.strip().split("|")
    ]

    tool = parts[0]

    if tool == "count_students" and len(parts) == 1:
        return tool, {}

    if tool == "subject_average" and len(parts) == 2:
        return tool, {
            "subject": parts[1],
        }

    if tool == "top_students" and len(parts) == 2:
        return tool, {
            "limit": int(parts[1]),
        }

    if tool == "students_below" and len(parts) == 3:
        return tool, {
            "subject": parts[1],
            "threshold": int(parts[2]),
        }

    if tool == "unsupported" and len(parts) == 1:
        return tool, {}

    raise ValueError("Invalid AI tool request.")


def describe_request(tool, arguments):
    if tool == "count_students":
        return "Count all students in the dataset."

    if tool == "subject_average":
        subject = arguments["subject"].replace("_", " ")
        return f"Calculate the overall average in {subject}."

    if tool == "top_students":
        return (
            f"Find the top {arguments['limit']} students "
            "by overall average."
        )

    if tool == "students_below":
        subject = arguments["subject"].replace("_", " ")
        return (
            f"Find students scoring below "
            f"{arguments['threshold']}% in {subject}."
        )

    raise ValueError("Unsupported operation.")


def format_result(tool, data):
    if tool == "count_students":
        return (
            f"There are {data['total_students']} "
            "students in the school dataset."
        )

    if tool == "subject_average":
        subject = data["subject"].replace("_", " ").title()

        if data["average"] is None:
            return "No student records are available."

        return (
            f"The average score in {subject} "
            f"is {data['average']:.2f}%."
        )

    if tool == "top_students":
        if not data["students"]:
            return "No student records are available."

        lines = ["Highest-performing students:"]

        for position, student in enumerate(
            data["students"], start=1
        ):
            lines.append(
                f"{position}. {student['name']} "
                f"({student['class']}) - "
                f"{student['average']:.2f}%"
            )

        return "\n".join(lines)

    if tool == "students_below":
        subject = data["subject"].replace("_", " ").title()
        threshold = data["threshold"]
        students = data["students"]

        lines = [
            f"{len(students)} student(s) scored below "
            f"{threshold}% in {subject}."
        ]

        for student in students[:20]:
            lines.append(
                f"- {student['name']}: "
                f"{student['score']}%"
            )

        if len(students) > 20:
            lines.append(
                f"Showing 20 of {len(students)} students."
            )

        return "\n".join(lines)

    raise ValueError("Unsupported result format.")


async def select_with_ai(transport, model_id, question):
    run = completion(
        transport,
        model_id=model_id,
        history=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        stream=False,
    )

    result = await run.final

    return parse_tool_request(result.content_text)


async def main():
    project_dir = Path(__file__).resolve().parent.parent
    runtime_dir = project_dir / "data" / "private" / "qvac"

    print("Starting school intelligence agent...", flush=True)

    async with Client(home_dir=str(runtime_dir)) as client:
        transport = client.transport

        print("Loading language model...", flush=True)

        model_id = await load_model(
            transport,
            model_src=LLAMA_3_2_1B_INST_Q4_0,
        )

        print("\n" + "=" * 50)
        print("AI SCHOOL INTELLIGENCE AGENT")
        print("=" * 50)
        print("Hybrid intent recognition enabled.")
        print("Ask questions about school records.")
        print("Type /q to exit.")

        try:
            while True:
                question = input("\nYou: ").strip()

                if question.lower() in {"exit", "quit", "/q"}:
                    break

                if not question:
                    continue

                start = time.perf_counter()

                try:
                    request = recognize_intent(question)

                    if request is not None:
                        tool, arguments = request
                        route = "Deterministic"

                    else:
                        print(
                            "Interpreting question with QVAC...",
                            flush=True,
                        )

                        tool, arguments = await select_with_ai(
                            transport,
                            model_id,
                            question,
                        )

                        route = "AI-assisted"

                    if tool == "unsupported":
                        print(
                            "\nAI: This question is outside "
                            "the supported school data tools."
                        )
                        continue

                    print(f"\nRouting method: {route}")
                    print(f"Tool selected: {tool}")
                    print(
                        "Interpreted request:",
                        describe_request(tool, arguments),
                    )

                    if route == "AI-assisted":
                        confirmation = input(
                            "Execute this request? [y/N]: "
                        ).strip().lower()

                        if confirmation not in {"y", "yes"}:
                            print("Request cancelled.")
                            continue

                    data = execute_tool(tool, arguments)

                    print("\nAI:", format_result(tool, data))
                    print(
                        "\nSource: Configured student dataset"
                    )

                except (ValueError, TypeError, OSError) as error:
                    print(
                        "\nUnable to process the request:",
                        error,
                    )

                finally:
                    elapsed = time.perf_counter() - start
                    print(f"\nResponse time: {elapsed:.3f}s")

        finally:
            await unload_model(transport, model_id)
            print("\nModel unloaded successfully.")

    print("Agent closed successfully.")


if __name__ == "__main__":
    asyncio.run(main())