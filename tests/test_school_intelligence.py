import asyncio
from types import SimpleNamespace

import pytest

import school_tools
import rag_assistant

from school_data import SchoolData
from school_tools import execute_tool
from intent_router import recognize_intent
from document_retriever import DocumentRetriever
from rag_assistant import validate_answer
from school_agent import parse_tool_request


CSV_HEADER = (
    "student_id,name,class,"
    "mathematics,english,computer_science\n"
)


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "students.csv"

    path.write_text(
        CSV_HEADER
        + "ST001,Alice,Form 1,90,80,85\n"
        + "ST002,Brian,Form 1,60,70,75\n"
        + "ST003,Carol,Form 2,30,50,65\n",
        encoding="utf-8",
    )

    return path


@pytest.fixture
def school(dataset):
    return SchoolData(dataset)


@pytest.fixture
def configured_tools(monkeypatch, school):
    monkeypatch.setattr(
        school_tools,
        "school",
        school,
    )


@pytest.fixture
def retriever(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()

    (knowledge / "examination_policy.txt").write_text(
        "The minimum examination pass mark is 50%.\n\n"
        "Students require 75% class attendance "
        "to qualify for examinations.",
        encoding="utf-8",
    )

    (knowledge / "ict_policy.txt").write_text(
        "Students must not share their "
        "institutional account passwords.",
        encoding="utf-8",
    )

    return DocumentRetriever(knowledge)


# ==========================================
# SCHOOL DATA PROCESSING
# ==========================================


def test_student_count(school):
    assert school.count_students() == 3


def test_mathematics_average(school):
    assert school.subject_average(
        "mathematics"
    ) == 60.0


def test_english_average(school):
    assert school.subject_average(
        "english"
    ) == pytest.approx(66.67)


def test_top_student(school):
    result = school.top_students(1)

    assert len(result) == 1
    assert result[0]["name"] == "Alice"
    assert result[0]["average"] == 85.0


def test_student_ranking(school):
    result = school.top_students(3)

    assert [
        student["name"]
        for student in result
    ] == ["Alice", "Brian", "Carol"]


def test_students_below_threshold(school):
    result = school.students_below(
        "mathematics",
        50,
    )

    assert len(result) == 1
    assert result[0]["name"] == "Carol"
    assert result[0]["score"] == 30


def test_threshold_is_exclusive(school):
    result = school.students_below(
        "mathematics",
        60,
    )

    assert len(result) == 1
    assert result[0]["name"] == "Carol"


def test_unsupported_subject(school):
    with pytest.raises(ValueError):
        school.subject_average("physics")


def test_empty_dataset(tmp_path):
    path = tmp_path / "empty.csv"

    path.write_text(
        CSV_HEADER,
        encoding="utf-8",
    )

    school = SchoolData(path)

    assert school.count_students() == 0
    assert school.subject_average(
        "mathematics"
    ) is None

    assert school.top_students() == []


# ==========================================
# DATASET VALIDATION
# ==========================================


@pytest.mark.parametrize(
    "invalid_score",
    ["-1", "101", "abc", ""],
)
def test_invalid_scores(tmp_path, invalid_score):
    path = tmp_path / "invalid.csv"

    path.write_text(
        CSV_HEADER
        + f"ST001,Alice,Form 1,"
        f"{invalid_score},80,85\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        SchoolData(path).load_students()


def test_duplicate_student_ids(tmp_path):
    path = tmp_path / "duplicates.csv"

    path.write_text(
        CSV_HEADER
        + "ST001,Alice,Form 1,90,80,85\n"
        + "ST001,Brian,Form 1,60,70,75\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Duplicate student ID",
    ):
        SchoolData(path).load_students()


def test_missing_columns(tmp_path):
    path = tmp_path / "missing.csv"

    path.write_text(
        "student_id,name\nST001,Alice\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Missing columns",
    ):
        SchoolData(path).load_students()


def test_missing_student_name(tmp_path):
    path = tmp_path / "missing_name.csv"

    path.write_text(
        CSV_HEADER
        + "ST001,,Form 1,90,80,85\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        SchoolData(path).load_students()


def test_dataset_environment_override(
    monkeypatch,
    dataset,
):
    monkeypatch.setenv(
        "SCHOOL_DATASET_PATH",
        str(dataset),
    )

    school = SchoolData()

    assert school.dataset_path == dataset.resolve()
    assert school.count_students() == 3


def test_dataset_changes_are_loaded(school, dataset):
    assert school.count_students() == 3

    with dataset.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            "ST004,David,Form 2,70,80,90\n"
        )

    assert school.count_students() == 4


# ==========================================
# CONTROLLED TOOL EXECUTION
# ==========================================


def test_count_tool(configured_tools):
    result = execute_tool(
        "count_students",
        {},
    )

    assert result == {"total_students": 3}


def test_average_tool(configured_tools):
    result = execute_tool(
        "subject_average",
        {"subject": "mathematics"},
    )

    assert result["average"] == 60.0


def test_top_students_tool(configured_tools):
    result = execute_tool(
        "top_students",
        {"limit": 1},
    )

    assert result["students"][0]["name"] == "Alice"


def test_students_below_tool(configured_tools):
    result = execute_tool(
        "students_below",
        {
            "subject": "mathematics",
            "threshold": 50,
        },
    )

    assert len(result["students"]) == 1


def test_unknown_tool_rejected(configured_tools):
    with pytest.raises(ValueError):
        execute_tool("delete_students", {})


def test_unexpected_arguments(configured_tools):
    with pytest.raises(ValueError):
        execute_tool(
            "count_students",
            {"unexpected": True},
        )


def test_missing_tool_arguments(configured_tools):
    with pytest.raises(ValueError):
        execute_tool("subject_average", {})


@pytest.mark.parametrize(
    "limit",
    [0, -1, 21, True, "three"],
)
def test_invalid_ranking_limit(
    configured_tools,
    limit,
):
    with pytest.raises(ValueError):
        execute_tool(
            "top_students",
            {"limit": limit},
        )


@pytest.mark.parametrize(
    "threshold",
    [-1, 101, True, "50"],
)
def test_invalid_threshold(
    configured_tools,
    threshold,
):
    with pytest.raises(ValueError):
        execute_tool(
            "students_below",
            {
                "subject": "mathematics",
                "threshold": threshold,
            },
        )


# ==========================================
# INTENT RECOGNITION
# ==========================================


@pytest.mark.parametrize(
    "question,expected",
    [
        (
            "How many students are enrolled?",
            ("count_students", {}),
        ),
        (
            "What is the mean score in English?",
            (
                "subject_average",
                {"subject": "english"},
            ),
        ),
        (
            "Who are the top three students?",
            (
                "top_students",
                {"limit": 3},
            ),
        ),
        (
            "Who scored below 50 in Mathematics?",
            (
                "students_below",
                {
                    "subject": "mathematics",
                    "threshold": 50,
                },
            ),
        ),
        (
            "What is the capital of France?",
            None,
        ),
        (
            "How many students are in Form 1?",
            None,
        ),
    ],
)
def test_intent_recognition(question, expected):
    assert recognize_intent(question) == expected


# ==========================================
# DOCUMENT RETRIEVAL
# ==========================================


def test_document_retrieval(retriever):
    results = retriever.search(
        "What is the minimum examination pass mark?"
    )

    assert results

    assert (
        results[0]["source"]
        == "examination_policy.txt"
    )

    assert "50%" in results[0]["text"]


def test_password_policy_retrieval(retriever):
    results = retriever.search(
        "Can students share passwords?"
    )

    assert results[0]["source"] == "ict_policy.txt"
    assert "must not share" in results[0]["text"]


def test_unrelated_document_question(retriever):
    assert retriever.search(
        "What is the capital of France?"
    ) == []


def test_empty_document_question(retriever):
    assert retriever.search("") == []


def test_document_retrieval_limit(retriever):
    with pytest.raises(ValueError):
        retriever.search(
            "examination policy",
            limit=0,
        )


# ==========================================
# AI OUTPUT VALIDATION
# ==========================================


def test_valid_evidence_answer():
    evidence = (
        "The minimum examination pass mark is 50%."
    )

    assert validate_answer(evidence, evidence)


def test_fabricated_answer_rejected():
    assert not validate_answer(
        "The minimum examination pass mark is 90%.",
        "The minimum examination pass mark is 50%.",
    )


def test_empty_ai_answer_rejected():
    assert not validate_answer(
        "",
        "Students must not share passwords.",
    )


# ==========================================
# AI TOOL REQUEST PARSING
# ==========================================


@pytest.mark.parametrize(
    "command,expected",
    [
        (
            "count_students",
            ("count_students", {}),
        ),
        (
            "subject_average|english",
            (
                "subject_average",
                {"subject": "english"},
            ),
        ),
        (
            "top_students|3",
            ("top_students", {"limit": 3}),
        ),
        (
            "students_below|mathematics|50",
            (
                "students_below",
                {
                    "subject": "mathematics",
                    "threshold": 50,
                },
            ),
        ),
        (
            "unsupported",
            ("unsupported", {}),
        ),
    ],
)
def test_valid_ai_commands(command, expected):
    assert parse_tool_request(command) == expected


@pytest.mark.parametrize(
    "command",
    [
        "delete_students",
        "top_students|abc",
        "count_students|unexpected",
        "students_below|mathematics",
        "",
    ],
)
def test_invalid_ai_commands(command):
    with pytest.raises(ValueError):
        parse_tool_request(command)


# ==========================================
# RAG PIPELINE WITH SIMULATED MODEL OUTPUT
# ==========================================


@pytest.mark.parametrize(
    "model_answer,expected_method",
    [
        (
            "The minimum examination pass mark is 50%.",
            "AI-selected evidence",
        ),
        (
            "The minimum examination pass mark is 90%.",
            "Direct evidence fallback",
        ),
    ],
)
def test_rag_evidence_validation(
    monkeypatch,
    retriever,
    model_answer,
    expected_method,
):
    async def fake_final():
        return SimpleNamespace(
            content_text=model_answer
        )

    def fake_completion(*args, **kwargs):
        return SimpleNamespace(
            final=fake_final()
        )

    monkeypatch.setattr(
        rag_assistant,
        "completion",
        fake_completion,
    )

    result = asyncio.run(
        rag_assistant.answer_policy_question(
            None,
            "test-model",
            "What is the minimum examination pass mark?",
            retriever,
        )
    )

    assert result["answer"] == (
        "The minimum examination pass mark is 50%."
    )

    assert result["method"] == expected_method
    assert result["source"] == "examination_policy.txt"


def test_rag_rejects_unrelated_question(
    monkeypatch,
    retriever,
):
    def unexpected_completion(*args, **kwargs):
        pytest.fail(
            "Model should not run without evidence."
        )

    monkeypatch.setattr(
        rag_assistant,
        "completion",
        unexpected_completion,
    )

    result = asyncio.run(
        rag_assistant.answer_policy_question(
            None,
            "test-model",
            "What is the capital of France?",
            retriever,
        )
    )

    assert result["source"] is None
    assert result["method"] == "No evidence"