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


SYSTEM_PROMPT = (
    "You are an AI School Intelligence Assistant. "
    "Provide accurate and concise answers. "
    "Prefer answers of one or two sentences. "
    "Never invent school records or statistics. "
    "If you do not know something, say so."
)

MAX_HISTORY_MESSAGES = 4


async def main():
    project_dir = Path(__file__).resolve().parent.parent
    runtime_dir = project_dir / "data" / "private" / "qvac"

    conversation_history = []

    print("Starting AI assistant...", flush=True)

    async with Client(home_dir=str(runtime_dir)) as client:
        transport = client.transport

        print("Loading language model...", flush=True)

        model_id = await load_model(
            transport,
            model_src=LLAMA_3_2_1B_INST_Q4_0,
        )

        print("\n" + "=" * 50)
        print("AI SCHOOL INTELLIGENCE ASSISTANT")
        print("=" * 50)
        print("Conversation memory enabled.")
        print("Type '/clear' to clear conversation memory.")
        print("Type 'exit', 'quit' or '/q' to close.")

        try:
            while True:
                question = input("\nYou: ").strip()

                if question.lower() in {"exit", "quit", "/q"}:
                    break

                if question.lower() == "/clear":
                    conversation_history.clear()
                    print("Conversation memory cleared.")
                    continue

                if not question:
                    continue

                messages = [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    *conversation_history,
                    {
                        "role": "user",
                        "content": question,
                    },
                ]

                start = time.perf_counter()

                run = completion(
                    transport,
                    model_id=model_id,
                    history=messages,
                )

                print("\nAI: ", end="", flush=True)

                response_parts = []

                async for event in run.events:
                    if event.type == "contentDelta":
                        print(event.text, end="", flush=True)
                        response_parts.append(event.text)

                await run.final

                answer = "".join(response_parts)

                conversation_history.extend([
                    {
                        "role": "user",
                        "content": question,
                    },
                    {
                        "role": "assistant",
                        "content": answer,
                    },
                ])

                conversation_history = conversation_history[
                    -MAX_HISTORY_MESSAGES:
                ]

                elapsed = time.perf_counter() - start

                print(f"\n\nResponse time: {elapsed:.2f}s")
                print(
                    f"Messages in memory: "
                    f"{len(conversation_history)}"
                )

        finally:
            await unload_model(transport, model_id)
            print("\nModel unloaded successfully.")

    print("AI assistant closed successfully.")


if __name__ == "__main__":
    asyncio.run(main())