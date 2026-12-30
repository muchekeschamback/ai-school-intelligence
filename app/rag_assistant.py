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

from document_retriever import DocumentRetriever


SYSTEM_PROMPT = """
You are a school policy evidence selector.

Copy the sentence from the supplied evidence
that best answers the question.

Copy it exactly.
Do not paraphrase.
Do not add explanations.
Do not invent information.
""".strip()


MIN_RELEVANCE_SCORE = 2
MAX_EVIDENCE_CHARS = 600


def validate_answer(answer, evidence):
    answer = answer.strip().strip('"').strip()

    if not answer:
        return False

    if len(answer) < 15:
        return False

    return answer == evidence.strip()


async def answer_policy_question(
    transport,
    model_id,
    question,
    retriever,
):
    results = retriever.search(
        question,
        limit=1,
    )

    if (
        not results
        or results[0]["score"] < MIN_RELEVANCE_SCORE
    ):
        return {
            "answer": (
                "No sufficiently relevant evidence "
                "was found in the available documents."
            ),
            "source": None,
            "evidence": None,
            "method": "No evidence",
        }

    evidence = results[0]

    passage = evidence["text"]

    if len(passage) > MAX_EVIDENCE_CHARS:
        return {
            "answer": passage,
            "source": evidence["source"],
            "chunk_id": evidence["chunk_id"],
            "evidence": passage,
            "relevance_score": evidence["score"],
            "method": "Direct evidence",
        }

    prompt = (
        f"Evidence:\n{passage}\n\n"
        f"Question:\n{question}\n\n"
        "Copy the relevant evidence exactly."
    )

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
                "content": prompt,
            },
        ],
        stream=False,
    )

    result = await run.final

    generated_answer = result.content_text.strip()

    if validate_answer(generated_answer, passage):
        answer = passage
        method = "AI-selected evidence"

    else:
        answer = passage
        method = "Direct evidence fallback"

    return {
        "answer": answer,
        "source": evidence["source"],
        "chunk_id": evidence["chunk_id"],
        "evidence": passage,
        "relevance_score": evidence["score"],
        "method": method,
    }


async def main():
    project_dir = Path(__file__).resolve().parent.parent

    runtime_dir = (
        project_dir / "data" / "private" / "qvac"
    )

    retriever = DocumentRetriever()

    print("Starting school policy assistant...", flush=True)

    async with Client(home_dir=str(runtime_dir)) as client:
        transport = client.transport

        print("Loading language model...", flush=True)

        model_id = await load_model(
            transport,
            model_src=LLAMA_3_2_1B_INST_Q4_0,
        )

        print("\n" + "=" * 50)
        print("SCHOOL POLICY RAG ASSISTANT")
        print("=" * 50)
        print("Evidence validation enabled.")
        print("Ask questions about school policies.")
        print("Type /q to exit.")

        try:
            while True:
                question = input("\nYou: ").strip()

                if question.lower() in {
                    "exit", "quit", "/q"
                }:
                    break

                if not question:
                    continue

                if len(question) > 500:
                    print("Please enter a shorter question.")
                    continue

                start = time.perf_counter()

                print(
                    "Retrieving relevant evidence...",
                    flush=True,
                )

                try:
                    result = await answer_policy_question(
                        transport,
                        model_id,
                        question,
                        retriever,
                    )

                    print(
                        "\nAnswer:",
                        result["answer"],
                    )

                    print(
                        "\nAnswer method:",
                        result["method"],
                    )

                    if result["source"]:
                        print(
                            "Source:",
                            result["source"],
                        )

                        print(
                            "Chunk:",
                            result["chunk_id"],
                        )

                        print(
                            "Relevance score:",
                            result["relevance_score"],
                        )

                except (ValueError, TypeError, OSError) as error:
                    print(
                        "\nUnable to process question:",
                        error,
                    )

                finally:
                    elapsed = time.perf_counter() - start

                    print(
                        f"\nResponse time: {elapsed:.3f}s"
                    )

        finally:
            await unload_model(transport, model_id)
            print("\nModel unloaded successfully.")

    print("Policy assistant closed successfully.")


if __name__ == "__main__":
    asyncio.run(main())