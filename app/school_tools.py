import json

from school_data import SchoolData, SUBJECTS


school = SchoolData()


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "count_students",
            "description": (
                "Get the total number of students "
                "in the school dataset."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "subject_average",
            "description": (
                "Calculate the average score for a subject."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "enum": list(SUBJECTS),
                    },
                },
                "required": ["subject"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top_students",
            "description": (
                "Find the highest-performing students "
                "based on their overall average scores."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                    },
                },
                "required": ["limit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "students_below",
            "description": (
                "Find students scoring below a specified "
                "threshold in a subject."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "enum": list(SUBJECTS),
                    },
                    "threshold": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                    },
                },
                "required": ["subject", "threshold"],
            },
        },
    },
]


def execute_tool(name, arguments):
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object.")

    if name == "count_students":
        if arguments:
            raise ValueError("Unexpected arguments.")

        return {
            "total_students": school.count_students(),
        }

    if name == "subject_average":
        if set(arguments) != {"subject"}:
            raise ValueError("Invalid arguments.")

        subject = arguments["subject"]

        return {
            "subject": subject,
            "average": school.subject_average(subject),
        }

    if name == "top_students":
        if set(arguments) != {"limit"}:
            raise ValueError("Invalid arguments.")

        limit = arguments["limit"]

        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("Limit must be between 1 and 20.")

        return {
            "students": school.top_students(limit),
        }

    if name == "students_below":
        if set(arguments) != {"subject", "threshold"}:
            raise ValueError("Invalid arguments.")

        subject = arguments["subject"]
        threshold = arguments["threshold"]

        if (
            type(threshold) is not int
            or not 0 <= threshold <= 100
        ):
            raise ValueError("Invalid threshold.")

        return {
            "subject": subject,
            "threshold": threshold,
            "students": school.students_below(
                subject,
                threshold,
            ),
        }

    raise ValueError(f"Unknown tool: {name}")


if __name__ == "__main__":
    test_calls = [
        ("count_students", {}),
        ("subject_average", {"subject": "mathematics"}),
        ("top_students", {"limit": 1}),
        (
            "students_below",
            {
                "subject": "mathematics",
                "threshold": 50,
            },
        ),
    ]

    for name, arguments in test_calls:
        print(f"\n=== TOOL: {name} ===")

        result = execute_tool(name, arguments)

        print(json.dumps(result, indent=2))