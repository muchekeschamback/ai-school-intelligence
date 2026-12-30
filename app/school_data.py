import csv
import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent

DEFAULT_DATASET = PROJECT_DIR / "data" / "students.csv"

SUBJECTS = (
    "mathematics",
    "english",
    "computer_science",
)

REQUIRED_COLUMNS = {
    "student_id",
    "name",
    "class",
    *SUBJECTS,
}


class SchoolData:
    def __init__(self, dataset_path=None):
        if dataset_path is None:
            dataset_path = (
                os.environ.get("SCHOOL_DATASET_PATH")
                or DEFAULT_DATASET
            )

        self.dataset_path = Path(
            dataset_path
        ).expanduser().resolve()

    def load_students(self):
        students = []
        seen_ids = set()

        with self.dataset_path.open(
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            columns = set(reader.fieldnames or [])

            if not REQUIRED_COLUMNS.issubset(columns):
                missing = REQUIRED_COLUMNS - columns

                raise ValueError(
                    f"Missing columns: {sorted(missing)}"
                )

            for line_number, row in enumerate(
                reader,
                start=2,
            ):
                student = {}

                for field in (
                    "student_id",
                    "name",
                    "class",
                ):
                    value = (row.get(field) or "").strip()

                    if not value:
                        raise ValueError(
                            f"Row {line_number}: "
                            f"missing {field}"
                        )

                    student[field] = value

                student_id = student["student_id"]

                if student_id in seen_ids:
                    raise ValueError(
                        f"Duplicate student ID: {student_id}"
                    )

                seen_ids.add(student_id)

                for subject in SUBJECTS:
                    try:
                        score = int(row[subject])

                    except (ValueError, TypeError):
                        raise ValueError(
                            f"Row {line_number}: "
                            f"invalid {subject}"
                        ) from None

                    if not 0 <= score <= 100:
                        raise ValueError(
                            f"Row {line_number}: "
                            f"{subject} must be between "
                            "0 and 100"
                        )

                    student[subject] = score

                students.append(student)

        return students

    def count_students(self):
        return len(self.load_students())

    def subject_average(self, subject):
        self.validate_subject(subject)

        students = self.load_students()

        if not students:
            return None

        return round(
            sum(
                student[subject]
                for student in students
            ) / len(students),
            2,
        )

    def top_students(self, limit=3):
        students = self.load_students()
        results = []

        for student in students:
            average = sum(
                student[subject]
                for subject in SUBJECTS
            ) / len(SUBJECTS)

            results.append({
                "student_id": student["student_id"],
                "name": student["name"],
                "class": student["class"],
                "average": round(average, 2),
            })

        results.sort(
            key=lambda student: student["average"],
            reverse=True,
        )

        return results[:limit]

    def students_below(self, subject, threshold=50):
        self.validate_subject(subject)

        if not 0 <= threshold <= 100:
            raise ValueError(
                "Threshold must be between 0 and 100."
            )

        return [
            {
                "student_id": student["student_id"],
                "name": student["name"],
                "score": student[subject],
            }
            for student in self.load_students()
            if student[subject] < threshold
        ]

    @staticmethod
    def validate_subject(subject):
        if subject not in SUBJECTS:
            raise ValueError(
                f"Unsupported subject: {subject}"
            )


if __name__ == "__main__":
    school = SchoolData()

    print("=== SCHOOL DATA ANALYSIS ===")
    print(f"Dataset: {school.dataset_path}")

    print("\nTotal students:")
    print(school.count_students())

    print("\nMathematics average:")
    print(school.subject_average("mathematics"))

    print("\nTop three students:")

    for student in school.top_students():
        print(student)

    print("\nStudents below 50 in Mathematics:")

    for student in school.students_below("mathematics"):
        print(student)