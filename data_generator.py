import pandas as pd
import numpy as np
import random

def generate_student_dataset(n_students=200, seed=42):
    """Generate a realistic student performance dataset."""
    np.random.seed(seed)
    random.seed(seed)

    student_ids = [f"STU{str(i).zfill(4)}" for i in range(1, n_students + 1)]
    names_first = ["Aarav","Aditi","Arjun","Ananya","Bhavya","Chetan","Deepika","Dhruv",
                   "Esha","Farhan","Gauri","Harish","Isha","Jay","Kavya","Lakshmi","Manish",
                   "Nisha","Om","Priya","Rahul","Riya","Sanjay","Tanvi","Uday","Vandana",
                   "Vikram","Yamini","Zara","Anika","Rohan","Sneha","Kiran","Vivek","Meera",
                   "Arun","Pooja","Nikhil","Divya","Suresh","Anjali","Ramesh","Sunita","Rajesh"]
    names_last = ["Sharma","Patel","Singh","Kumar","Gupta","Verma","Nair","Reddy","Iyer",
                  "Joshi","Mehta","Shah","Kapoor","Malhotra","Chopra","Agarwal","Bhat","Das",
                  "Ghosh","Roy","Mukherjee","Banerjee","Chatterjee","Pillai","Menon","Rao"]

    departments = ["Computer Science","Electronics","Mechanical","Civil","Chemical","Biotechnology"]
    genders = ["Male","Female","Other"]
    study_styles = ["Visual","Auditory","Reading/Writing","Kinesthetic"]
    extra_curricular = ["Sports","Music","Debate","None","Art","Coding Club","Drama"]

    # Generate base attributes
    dept = np.random.choice(departments, n_students)
    gender = np.random.choice(genders, n_students, p=[0.48, 0.48, 0.04])
    semester = np.random.randint(1, 9, n_students)
    age = np.random.randint(18, 24, n_students)

    # Generate correlated features
    study_hours = np.clip(np.random.normal(4, 2, n_students), 0.5, 12)
    attendance = np.clip(np.random.normal(78, 15, n_students), 30, 100)
    assignment_completion = np.clip(attendance/100 * np.random.normal(0.9, 0.1, n_students), 0.1, 1.0) * 100
    participation = np.clip(np.random.normal(6, 2, n_students), 1, 10)
    prev_gpa = np.clip(np.random.normal(7.0, 1.5, n_students), 3.0, 10.0)
    project_score = np.clip(np.random.normal(70, 15, n_students), 20, 100)

    # Subject scores (6 subjects)
    subjects = ["Mathematics","Physics","Chemistry","Programming","English","Statistics"]
    subject_scores = {}
    for subj in subjects:
        base = prev_gpa * 9 + np.random.normal(0, 8, n_students)
        study_boost = study_hours * 1.5
        attend_boost = (attendance - 75) * 0.2
        scores = np.clip(base + study_boost + attend_boost + np.random.normal(0, 5, n_students), 20, 100)
        subject_scores[f"{subj}_Score"] = scores.round(1)

    # Calculate overall performance
    avg_subject = np.mean([subject_scores[f"{s}_Score"] for s in subjects], axis=0)
    final_score = (
        avg_subject * 0.4 +
        attendance * 0.15 +
        assignment_completion * 0.15 +
        project_score * 0.15 +
        prev_gpa * 4 * 0.15 +
        np.random.normal(0, 3, n_students)
    )
    final_score = np.clip(final_score, 20, 100)

    # Grade
    grades = []
    for s in final_score:
        if s >= 90: grades.append("A+")
        elif s >= 80: grades.append("A")
        elif s >= 70: grades.append("B")
        elif s >= 60: grades.append("C")
        elif s >= 50: grades.append("D")
        else: grades.append("F")

    # Risk level
    risk = []
    for i in range(n_students):
        score = 0
        if attendance[i] < 60: score += 3
        elif attendance[i] < 75: score += 1
        if final_score[i] < 50: score += 3
        elif final_score[i] < 60: score += 1
        if study_hours[i] < 2: score += 2
        if assignment_completion[i] < 60: score += 2
        if score >= 5: risk.append("High")
        elif score >= 2: risk.append("Medium")
        else: risk.append("Low")

    df = pd.DataFrame({
        "Student_ID": student_ids,
        "Name": [f"{random.choice(names_first)} {random.choice(names_last)}" for _ in range(n_students)],
        "Age": age,
        "Gender": gender,
        "Department": dept,
        "Semester": semester,
        "Study_Style": np.random.choice(study_styles, n_students),
        "Extra_Curricular": np.random.choice(extra_curricular, n_students),
        "Attendance_Percentage": attendance.round(1),
        "Study_Hours_Per_Day": study_hours.round(1),
        "Assignment_Completion_Rate": assignment_completion.round(1),
        "Participation_Level": participation.round(1),
        "Previous_GPA": prev_gpa.round(2),
        "Project_Score": project_score.round(1),
        **subject_scores,
        "Final_Score": final_score.round(1),
        "Grade": grades,
        "Risk_Level": risk,
    })

    return df

if __name__ == "__main__":
    df = generate_student_dataset(200)
    df.to_csv("sample_student_data.csv", index=False)
    print(f"Generated {len(df)} student records")
    print(df.head())
    print(df.dtypes)
