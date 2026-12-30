import asyncio
from pathlib import Path

from tetherto.qvac_sdk import Client, model_registry_list


async def main():
    project_dir = Path(__file__).resolve().parent.parent
    runtime_dir = project_dir / "data" / "private" / "qvac"

    print("Connecting to QVAC...", flush=True)

    async with Client(home_dir=str(runtime_dir)) as client:
        print("Retrieving available models...", flush=True)

        models = await model_registry_list(client.transport)

        print(f"\nTotal models available: {len(models)}")

        for model in models:
            print("-" * 60)
            print(model.model_dump_json(indent=2))

    print("\nModel discovery completed.")


if __name__ == "__main__":
    asyncio.run(main())