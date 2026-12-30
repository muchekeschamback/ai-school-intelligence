import asyncio
from pathlib import Path

from tetherto.qvac_sdk import (
    Client,
    get_runtime_capabilities,
    get_system_resources,
    GetRuntimeCapabilitiesRequest,
    GetSystemResourcesRequest,
)


async def main():
    project_dir = Path(__file__).resolve().parent.parent
    runtime_dir = project_dir / "data" / "private" / "qvac"

    runtime_dir.mkdir(parents=True, exist_ok=True)

    print("Starting QVAC runtime...", flush=True)

    async with Client(home_dir=str(runtime_dir)) as client:
        print("QVAC runtime connected successfully.")

        print("\n=== SYSTEM RESOURCES ===")

        resources = await get_system_resources(
            client.transport,
            GetSystemResourcesRequest(),
        )

        print(resources)

        print("\n=== RUNTIME CAPABILITIES ===")

        capabilities = await get_runtime_capabilities(
            client.transport,
            GetRuntimeCapabilitiesRequest(),
        )

        print(capabilities)

    print("\nQVAC client closed successfully.")


if __name__ == "__main__":
    asyncio.run(main())