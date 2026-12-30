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


async def main():
    project_dir = Path(__file__).resolve().parent.parent
    runtime_dir = project_dir / "data" / "private" / "qvac"

    print("Starting QVAC...", flush=True)

    async with Client(home_dir=str(runtime_dir)) as client:
        transport = client.transport

        print("Loading Llama 3.2 1B...", flush=True)

        model_id = await load_model(
            transport,
            model_src=LLAMA_3_2_1B_INST_Q4_0,
            on_progress=lambda p: print(
                f"Download progress: {p.percentage:.1f}%",
                flush=True,
            ),
        )

        print("\nModel loaded successfully.")

        try:
            question = "Explain the purpose of education in one sentence."

            print("\nQuestion:", question)
            print("\nAI response: ", end="", flush=True)

            start = time.perf_counter()

            run = completion(
                transport,
                model_id=model_id,
                history=[
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
            )

            async for event in run.events:
                if event.type == "contentDelta":
                    print(event.text, end="", flush=True)

            await run.final

            print(
                f"\n\nInference time: "
                f"{time.perf_counter() - start:.2f} seconds"
            )

        finally:
            await unload_model(transport, model_id)
            print("Model unloaded successfully.")

    print("QVAC closed successfully.")


if __name__ == "__main__":
    asyncio.run(main())