import re

SUBJECT_ALIASES = {
    "mathematics": ("mathematics", "maths", "math"),
    "english": ("english",),
    "computer_science": (
        "computer science",
        "computer_science",
        "computing",
    ),
}

NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

def find_subject(question):
    matches = []

    for subject, aliases in SUBJECT_ALIASES.items():
        for alias in aliases:
            if re.search(
                rf"\b{re.escape(alias)}\b",
                question,
            ):
                matches.append(subject)
                break

    if len(matches) == 1:
        return matches[0]

    return None

def recognize_intent(question):
    question = question.lower().strip()
    question = re.sub(r"\s+", " ", question)

    subject = find_subject(question)

    # Students below a specified threshold.
    threshold = re.search(
        r"\b(?:below|less than|under)\s+(\d+)\b",
        question,
    )

    if threshold and subject:
        return (
            "students_below",
            {
                "subject": subject,
                "threshold": int(threshold.group(1)),
            },
        )

    # Average subject performance.
    if subject and re.search(
        r"\b(?:average|mean)\b",
        question,
    ):
        return (
            "subject_average",
            {"subject": subject},
        )

    # Overall highest-performing students.
    if subject is None and re.search(
        r"\b(?:top|best|highest.performing)\b",
        question,
    ) and re.search(r"\bstudents?\b", question):

        limit = 1

        number = re.search(r"\b(\d+)\b", question)

        if number:
            limit = int(number.group(1))
        else:
            for word, value in NUMBER_WORDS.items():
                if re.search(rf"\b{word}\b", question):
                    limit = value
                    break

        return (
            "top_students",
            {"limit": limit},
        )

    # Total student population.
    population_patterns = (
        r"\btotal student population\b",
        r"\bstudent population\b",
        r"\bhow many students\b",
        r"\btotal number of students\b",
        r"\bcount (?:all )?students\b",
        r"\btotal students\b",
    )

    # Avoid interpreting filtered counts as total counts.
    qualifiers = (
        r"\b(?:below|above|under|less|more|passed|failed|"
        r"form|class|grade|male|female|except|without)\b"
    )

    if subject is None and not re.search(
        qualifiers,
        question,
    ):
        for pattern in population_patterns:
            if re.search(pattern, question):
                return "count_students", {}

    # No reliable deterministic match.
    # The caller may request an AI-assisted proposal.
    return None

if __name__ == "__main__":
    questions = [
        "What is our total student population?",
        "Show me the two highest-performing students.",
        "What is the mean score in English?",
        "Who scored less than 60 in Mathematics?",
        "Who is the president of Kenya?",
    ]

    for question in questions:
        print(f"\nQuestion: {question}")
        print("Recognized intent:", recognize_intent(question))