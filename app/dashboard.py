import asyncio
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from tetherto.qvac_sdk import (
    Client,
    load_model,
    unload_model,
)

from tetherto.qvac_sdk.models import LLAMA_3_2_1B_INST_Q4_0

from school_data import SchoolData, SUBJECTS
from school_tools import execute_tool
from intent_router import recognize_intent

from school_agent import (
    select_with_ai,
    describe_request,
    format_result,
)

from document_retriever import DocumentRetriever
from rag_assistant import answer_policy_question


PROJECT_DIR = Path(__file__).resolve().parent.parent

RUNTIME_DIR = (
    PROJECT_DIR / "data" / "private" / "qvac"
)


st.set_page_config(
    page_title="AI School Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


school = SchoolData()
retriever = DocumentRetriever()


async def run_ai_operation(operation, *args):
    async with Client(
        home_dir=str(RUNTIME_DIR)
    ) as client:

        transport = client.transport

        model_id = await load_model(
            transport,
            model_src=LLAMA_3_2_1B_INST_Q4_0,
        )

        try:
            return await operation(
                transport,
                model_id,
                *args,
            )

        finally:
            await unload_model(
                transport,
                model_id,
            )


def show_analytics_result(tool, arguments):
    start = time.perf_counter()

    data = execute_tool(
        tool,
        arguments,
    )

    answer = format_result(
        tool,
        data,
    )

    st.subheader("Answer")
    st.text(answer)

    st.caption(
        f"Source: {school.dataset_path.name}"
    )

    st.caption(
        f"Tool: {tool}"
    )

    st.caption(
        f"Execution time: "
        f"{time.perf_counter() - start:.3f}s"
    )

    if "students" in data and data["students"]:
        st.dataframe(
            pd.DataFrame(data["students"][:20]),
            hide_index=True,
        )

    with st.expander("Structured tool result"):
        st.json(data)


with st.sidebar:
    st.title("🎓 School Intelligence")

    st.caption(
        "Local AI-powered institutional assistant"
    )

    page = st.radio(
        "Navigation",
        [
            "School Analytics",
            "Policy Assistant",
            "About the System",
        ],
    )

    st.divider()

    st.subheader("System configuration")

    st.write("**AI provider:** QVAC")
    st.write("**Model:** Llama 3.2 1B")
    st.write("**Inference:** Local CPU")
    st.write("**Data source:** CSV")

    st.caption(
        f"Dataset: {school.dataset_path.name}"
    )

    st.divider()

    st.caption(
        "Portfolio MVP | Local demonstration"
    )


st.title("AI School Intelligence Assistant")

st.caption(
    "School analytics, controlled AI tools "
    "and evidence-based document assistance."
)

st.warning(
    "Demonstration system. Do not expose this "
    "application publicly or use sensitive student "
    "records without appropriate access controls."
)


if page == "School Analytics":

    st.header("School Performance Overview")

    try:
        students = school.load_students()

        if students:
            df = pd.DataFrame(students)

            df["average"] = df[
                list(SUBJECTS)
            ].mean(axis=1).round(2)

            overall_average = df[
                list(SUBJECTS)
            ].mean().mean()

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Students",
                len(df),
            )

            col2.metric(
                "Overall Average",
                f"{overall_average:.2f}%",
            )

            col3.metric(
                "Classes",
                df["class"].nunique(),
            )

            col4.metric(
                "Highest Average",
                f"{df['average'].max():.2f}%",
            )

            st.subheader("Subject Performance")

            subject_averages = (
                df[list(SUBJECTS)]
                .mean()
                .round(2)
            )

            subject_averages.index = [
                subject.replace("_", " ").title()
                for subject in subject_averages.index
            ]

            chart_data = (
                subject_averages
                .rename("Average Score")
                .to_frame()
            )

            st.bar_chart(chart_data)

            with st.expander("View student records"):
                st.dataframe(
                    df,
                    hide_index=True,
                )

        else:
            st.info(
                "The configured dataset is empty."
            )

    except (ValueError, OSError) as error:
        st.error(f"Dataset error: {error}")

    st.divider()

    st.header("Ask Your School Data")

    st.caption(
        "Ask about student population, subject "
        "averages, rankings or low performance."
    )

    question = st.text_input(
        "Your question",
        placeholder=(
            "Who are the top three students?"
        ),
        max_chars=500,
        key="analytics_question",
    )

    use_ai = st.checkbox(
        "Enable experimental AI-assisted routing",
        value=True,
    )

    if st.button(
        "Ask Assistant",
        type="primary",
        key="ask_analytics",
    ):
        st.session_state.pop(
            "pending_tool",
            None,
        )

        st.session_state.pop(
            "analytics_result",
            None,
        )

        if not question.strip():
            st.warning("Enter a question first.")

        else:
            try:
                request = recognize_intent(
                    question
                )

                if request is not None:
                    tool, arguments = request

                    st.session_state[
                        "analytics_result"
                    ] = (
                        tool,
                        arguments,
                        "Deterministic routing",
                    )

                elif use_ai:
                    with st.spinner(
                        "Interpreting question "
                        "with QVAC..."
                    ):
                        tool, arguments = asyncio.run(
                            run_ai_operation(
                                select_with_ai,
                                question,
                            )
                        )

                    if tool == "unsupported":
                        st.info(
                            "This question is outside "
                            "the supported school tools."
                        )

                    else:
                        st.session_state[
                            "pending_tool"
                        ] = (
                            tool,
                            arguments,
                        )

                else:
                    st.info(
                        "Question not recognized. "
                        "Try rephrasing it or enable "
                        "AI-assisted routing."
                    )

            except Exception:
                st.error(
                    "Unable to interpret the question. "
                    "Please try rephrasing it."
                )

    if "pending_tool" in st.session_state:
        tool, arguments = st.session_state[
            "pending_tool"
        ]

        st.subheader("Confirm AI Interpretation")

        st.warning(
            describe_request(
                tool,
                arguments,
            )
        )

        st.caption(
            "Verify that this operation matches "
            "your original question."
        )

        confirm_col, cancel_col = st.columns(2)

        if confirm_col.button(
            "Confirm and Execute"
        ):
            st.session_state[
                "analytics_result"
            ] = (
                tool,
                arguments,
                "AI-assisted routing",
            )

            del st.session_state["pending_tool"]

            st.rerun()

        if cancel_col.button("Cancel"):
            del st.session_state["pending_tool"]
            st.rerun()

    if "analytics_result" in st.session_state:
        tool, arguments, route = st.session_state[
            "analytics_result"
        ]

        st.info(f"Routing method: {route}")

        try:
            st.caption(
                describe_request(
                    tool,
                    arguments,
                )
            )

            show_analytics_result(
                tool,
                arguments,
            )

        except (ValueError, TypeError, OSError) as error:
            st.error(
                f"Unable to execute request: {error}"
            )


elif page == "Policy Assistant":

    st.header("School Policy Assistant")

    st.caption(
        "Retrieve information from institutional "
        "documents with traceable sources."
    )

    documents = sorted(
        retriever.knowledge_dir.glob("*.txt")
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Knowledge Documents",
        len(documents),
    )

    col2.metric(
        "Document Chunks",
        len(retriever.load_documents()),
    )

    with st.expander("Available documents"):
        for document in documents:
            st.text(document.name)

    question = st.text_input(
        "Ask a policy question",
        placeholder=(
            "What is the minimum examination "
            "pass mark?"
        ),
        max_chars=500,
        key="policy_question",
    )

    mode = st.radio(
        "Answer method",
        [
            "Direct evidence (Fast)",
            "AI-assisted RAG (Experimental)",
        ],
        horizontal=True,
    )

    if st.button(
        "Search Policies",
        type="primary",
    ):
        st.session_state.pop(
            "policy_result",
            None,
        )

        if not question.strip():
            st.warning("Enter a question first.")

        else:
            start = time.perf_counter()

            try:
                if mode == "Direct evidence (Fast)":

                    results = retriever.search(
                        question,
                        limit=1,
                    )

                    if (
                        not results
                        or results[0]["score"] < 2
                    ):
                        result = {
                            "answer": (
                                "No sufficiently relevant "
                                "evidence was found."
                            ),
                            "source": None,
                            "method": "No evidence",
                        }

                    else:
                        evidence = results[0]

                        result = {
                            "answer": evidence["text"],
                            "source": evidence["source"],
                            "chunk_id": evidence["chunk_id"],
                            "evidence": evidence["text"],
                            "relevance_score": evidence["score"],
                            "method": "Direct evidence",
                        }

                else:
                    with st.spinner(
                        "Retrieving evidence and "
                        "running local AI..."
                    ):
                        result = asyncio.run(
                            run_ai_operation(
                                answer_policy_question,
                                question,
                                retriever,
                            )
                        )

                result["elapsed"] = (
                    time.perf_counter() - start
                )

                st.session_state[
                    "policy_result"
                ] = result

            except Exception:
                st.error(
                    "Unable to process the policy "
                    "question."
                )

    if "policy_result" in st.session_state:
        result = st.session_state["policy_result"]

        st.subheader("Answer")

        if result["source"]:
            st.text(result["answer"])

            st.caption(
                f"Source: {result['source']} | "
                f"Chunk: {result['chunk_id']}"
            )

            st.caption(
                f"Relevance score: "
                f"{result['relevance_score']}"
            )

            with st.expander(
                "View original evidence",
                expanded=True,
            ):
                st.text(result["evidence"])

        else:
            st.info(result["answer"])

        st.caption(
            f"Method: {result['method']}"
        )

        st.caption(
            f"Response time: "
            f"{result['elapsed']:.3f}s"
        )


else:

    st.header("About the System")

    st.markdown("""
### Project Overview

AI School Intelligence Assistant is a local-first
application demonstrating practical AI engineering
for educational institutions.

### Core Capabilities

- Dynamic CSV data ingestion and validation.
- Student performance analytics.
- Natural language intent recognition.
- AI-assisted tool selection.
- Controlled Python function execution.
- Document chunking and keyword retrieval.
- Retrieval-augmented generation experiments.
- Evidence validation and fallback.
- Source attribution.

### Technology Stack

- Python
- QVAC SDK
- Llama 3.2 1B
- Streamlit
- Pandas
- Pytest for automated testing

### Architecture

User interface → Intent recognition →
Validated tools or document retrieval →
Verified data or evidence → User response.

### Current Limitations

- AI tool selection remains experimental.
- Deterministic routing supports limited patterns.
- Retrieval uses keyword matching.
- Policy answers use extractive evidence.
- CSV datasets require a defined structure.
- No authentication or institutional access controls.
- Not intended for production deployment.

### Data Privacy

Inference runs locally. Demonstration datasets
and fictional policy documents are used for
portfolio purposes.
""")