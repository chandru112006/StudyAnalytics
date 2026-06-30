import pandas as pd
import numpy as np
from datetime import datetime, timedelta

SUBJECT_COLS = ["Mathematics_Score","Physics_Score","Chemistry_Score",
                "Programming_Score","English_Score","Statistics_Score"]

SUBJECT_DISPLAY = {
    "Mathematics_Score": "Mathematics",
    "Physics_Score": "Physics",
    "Chemistry_Score": "Chemistry",
    "Programming_Score": "Programming",
    "English_Score": "English",
    "Statistics_Score": "Statistics",
}

SUBJECT_RESOURCES = {
    "Mathematics": {
        "weak": ["Khan Academy (khanacademy.org)", "Paul's Online Math Notes", "MIT OpenCourseWare 18.01"],
        "topics": ["Calculus basics", "Linear Algebra", "Differential Equations", "Probability"],
        "tips": ["Practice 20 problems daily", "Focus on formula derivation not just memorization",
                 "Use visualization tools like Desmos", "Study proofs to understand the why"]
    },
    "Physics": {
        "weak": ["HyperPhysics (hyperphysics.phy-astr.gsu.edu)", "MIT OpenCourseWare Physics",
                 "Khan Academy Physics", "The Feynman Lectures (feynmanlectures.caltech.edu)"],
        "topics": ["Newton's Laws", "Electromagnetism", "Thermodynamics", "Quantum basics"],
        "tips": ["Draw free body diagrams", "Link formulas to physical intuition",
                 "Practice numerical problems", "Watch physics demonstration videos"]
    },
    "Chemistry": {
        "weak": ["LibreTexts Chemistry", "Khan Academy Chemistry", "MIT OpenCourseWare 5.111",
                 "NIST WebBook (webbook.nist.gov)"],
        "topics": ["Periodic trends", "Chemical bonding", "Reaction mechanisms", "Stoichiometry"],
        "tips": ["Use flashcards for periodic table", "Practice balancing equations daily",
                 "Draw molecular structures", "Review lab procedures regularly"]
    },
    "Programming": {
        "weak": ["freeCodeCamp (freecodecamp.org)", "CS50 by Harvard (cs50.harvard.edu)",
                 "GeeksForGeeks", "LeetCode (for practice)", "Python Docs"],
        "topics": ["Data structures", "Algorithms", "OOP concepts", "Debugging strategies"],
        "tips": ["Code daily even if briefly", "Read others' code on GitHub",
                 "Build small projects", "Use rubber duck debugging"]
    },
    "English": {
        "weak": ["Purdue OWL Writing Lab", "BBC Learning English", "Coursera Academic English",
                 "Project Gutenberg for reading"],
        "topics": ["Essay structure", "Grammar fundamentals", "Technical writing", "Comprehension"],
        "tips": ["Read 30 minutes daily", "Write a journal entry each day",
                 "Practice past exam papers", "Use Grammarly for feedback"]
    },
    "Statistics": {
        "weak": ["StatQuest YouTube", "Khan Academy Statistics", "OpenIntro Statistics (free textbook)",
                 "R for Statistics (free)"],
        "topics": ["Probability distributions", "Hypothesis testing", "Regression analysis", "Sampling"],
        "tips": ["Use real datasets from Kaggle", "Implement formulas in Python/R",
                 "Understand p-values conceptually", "Practice with SPSS/R or Python scipy"]
    }
}

def analyze_student_performance(student_data: dict) -> dict:
    """Analyze a student's performance and return insights."""
    scores = {k: v for k, v in student_data.items() if k in SUBJECT_COLS}
    subject_display = {SUBJECT_DISPLAY[k]: v for k, v in scores.items() if k in SUBJECT_DISPLAY}

    avg_score = np.mean(list(scores.values())) if scores else 0
    attendance = student_data.get("Attendance_Percentage", 0)
    study_hours = student_data.get("Study_Hours_Per_Day", 0)
    assignment_rate = student_data.get("Assignment_Completion_Rate", 0)
    participation = student_data.get("Participation_Level", 0)
    prev_gpa = student_data.get("Previous_GPA", 0)

    # Identify weak and strong subjects
    if subject_display:
        sorted_subjects = sorted(subject_display.items(), key=lambda x: x[1])
        weak_subjects = [s for s, sc in sorted_subjects if sc < 60]
        moderate_subjects = [s for s, sc in sorted_subjects if 60 <= sc < 75]
        strong_subjects = [s for s, sc in sorted_subjects if sc >= 75]
    else:
        weak_subjects, moderate_subjects, strong_subjects = [], [], []

    # Risk indicators
    risks = []
    if attendance < 60:
        risks.append({"level": "CRITICAL", "message": f"Attendance at {attendance:.1f}% — far below required 75%. Immediate action needed."})
    elif attendance < 75:
        risks.append({"level": "HIGH", "message": f"Attendance at {attendance:.1f}% — below the minimum threshold of 75%."})

    if avg_score < 50:
        risks.append({"level": "CRITICAL", "message": f"Average score of {avg_score:.1f}% indicates risk of failing."})
    elif avg_score < 60:
        risks.append({"level": "HIGH", "message": f"Average score of {avg_score:.1f}% requires significant improvement."})

    if study_hours < 2:
        risks.append({"level": "MEDIUM", "message": f"Only {study_hours:.1f} hours of study per day. Minimum 3-4 hours recommended."})

    if assignment_rate < 60:
        risks.append({"level": "HIGH", "message": f"Assignment completion at {assignment_rate:.1f}% — impacting internal assessment marks."})

    if len(weak_subjects) >= 3:
        risks.append({"level": "HIGH", "message": f"Struggling in {len(weak_subjects)} subjects: {', '.join(weak_subjects)}."})

    # Strengths
    strengths = []
    if attendance >= 90:
        strengths.append("Excellent attendance — keeping up this consistency is key.")
    if study_hours >= 6:
        strengths.append(f"Strong study discipline with {study_hours:.1f} hours/day.")
    if assignment_rate >= 90:
        strengths.append(f"Outstanding assignment completion rate of {assignment_rate:.1f}%.")
    if strong_subjects:
        strengths.append(f"Performing well in: {', '.join(strong_subjects)}.")

    return {
        "avg_score": round(avg_score, 1),
        "subject_scores": subject_display,
        "weak_subjects": weak_subjects,
        "moderate_subjects": moderate_subjects,
        "strong_subjects": strong_subjects,
        "risks": risks,
        "strengths": strengths,
        "attendance": attendance,
        "study_hours": study_hours,
        "assignment_rate": assignment_rate,
        "participation": participation,
        "prev_gpa": prev_gpa,
    }

def generate_study_plan(student_data: dict, exam_days: int = 30) -> dict:
    """Generate a personalized study plan."""
    analysis = analyze_student_performance(student_data)
    subjects = list(SUBJECT_DISPLAY.values())
    subject_scores = analysis["subject_scores"]

    # Allocate daily study time based on weakness
    total_study = max(4, analysis["study_hours"] + 1)  # Recommend at least 1hr more
    allocation = {}
    for subj in subjects:
        sc = subject_scores.get(subj, 70)
        if sc < 50:
            weight = 3.0
        elif sc < 65:
            weight = 2.0
        elif sc < 75:
            weight = 1.5
        else:
            weight = 1.0
        allocation[subj] = weight

    total_weight = sum(allocation.values())
    daily_schedule = {k: round((v / total_weight) * total_study, 1) for k, v in allocation.items()}

    # Weekly plan
    days_of_week = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    weekly_plan = {}
    subject_cycle = sorted(subjects, key=lambda s: subject_scores.get(s, 70))  # weakest first

    for i, day in enumerate(days_of_week):
        if day == "Sunday":
            weekly_plan[day] = {"focus": "Review & Rest", "activities": [
                "Review notes from the week (1.5 hrs)",
                "Mock test on any one subject (1 hr)",
                "Rest and light reading (0.5 hrs)"
            ]}
        elif day == "Saturday":
            weekly_plan[day] = {"focus": "Practice & Projects", "activities": [
                "Work on assignments/projects (2 hrs)",
                "Group study or peer discussion (1 hr)",
                "Solve previous year papers (1 hr)",
                "Revise the weakest subject (1 hr)"
            ]}
        else:
            primary_subj = subject_cycle[i % len(subject_cycle)]
            secondary_subj = subject_cycle[(i + 1) % len(subject_cycle)]
            hrs_p = daily_schedule.get(primary_subj, 1.5)
            hrs_s = daily_schedule.get(secondary_subj, 1.0)
            weekly_plan[day] = {
                "focus": primary_subj,
                "activities": [
                    f"**{primary_subj}**: Concept study ({hrs_p} hrs)",
                    f"**{secondary_subj}**: Problem solving ({hrs_s} hrs)",
                    "Quick review of previous day's notes (0.5 hrs)",
                    "Assignment/homework time (0.5 hrs)"
                ]
            }

    # Subject-wise recommendations
    subject_recommendations = {}
    for subj in subjects:
        sc = subject_scores.get(subj, 70)
        res_key = subj
        resources = SUBJECT_RESOURCES.get(res_key, {})
        tips = resources.get("tips", [])
        topics = resources.get("topics", [])
        weak_res = resources.get("weak", [])

        if sc < 50:
            priority = "🔴 Critical"
            strategy = f"Dedicate extra time daily. Start from fundamentals. Seek teacher/peer help immediately."
        elif sc < 65:
            priority = "🟠 High"
            strategy = f"Focus on concept clarity. Practice with worked examples. Attempt past papers."
        elif sc < 75:
            priority = "🟡 Medium"
            strategy = f"Solidify understanding and address gaps. Aim for consistent practice."
        else:
            priority = "🟢 Maintain"
            strategy = f"Maintain performance. Do regular revision and stretch for higher marks."

        subject_recommendations[subj] = {
            "score": sc,
            "priority": priority,
            "strategy": strategy,
            "daily_hours": daily_schedule.get(subj, 1.0),
            "key_topics": topics[:3],
            "resources": weak_res[:3],
            "study_tips": tips[:3],
        }

    # Exam strategy
    if exam_days <= 7:
        exam_strategy = {
            "phase": "Final Sprint 🚀",
            "plan": [
                "Focus ONLY on high-weightage topics",
                "Practice 2-3 full past papers per day",
                "Do formula/concept flashcard revision",
                "Get 7-8 hours sleep — do not pull all-nighters",
                "Avoid new topics; consolidate existing knowledge"
            ]
        }
    elif exam_days <= 14:
        exam_strategy = {
            "phase": "Intensive Preparation 📖",
            "plan": [
                "Complete all syllabus topics, especially weak areas",
                "Solve one full-length mock test every other day",
                "Group study for difficult concepts",
                "Create summary notes/mind maps for each subject",
                "Reduce screen time and maintain healthy routine"
            ]
        }
    elif exam_days <= 30:
        exam_strategy = {
            "phase": "Active Revision 📝",
            "plan": [
                "Complete any pending assignments immediately",
                "Revise each subject once over the next 2 weeks",
                "Identify key weak topics and target them systematically",
                "Start attempting chapter-wise practice problems",
                "Attend all classes and labs consistently"
            ]
        }
    else:
        exam_strategy = {
            "phase": "Foundation Building 🏗️",
            "plan": [
                "Build strong conceptual foundations in all subjects",
                "Establish consistent daily study habits",
                "Complete all assignments on time",
                "Engage actively in class participation",
                "Form or join a study group"
            ]
        }

    # Performance improvement tips
    improvement_tips = []
    if analysis["attendance"] < 75:
        improvement_tips.append("📅 **Boost Attendance**: Attend every class. Even 1 additional class per week adds up significantly.")
    if analysis["study_hours"] < 4:
        improvement_tips.append("⏰ **Increase Study Time**: Add 30 mins each week until you reach 4-5 hours/day.")
    if analysis["assignment_rate"] < 80:
        improvement_tips.append("📝 **Assignment Discipline**: Set phone reminders for all submission deadlines.")
    if analysis["participation"] < 5:
        improvement_tips.append("🙋 **Class Participation**: Ask at least one question per class. Active learning boosts retention.")
    improvement_tips.append("🍎 **Health & Focus**: 7-8 hrs sleep, daily exercise, and meditation improve study effectiveness by 30%+.")
    improvement_tips.append("📱 **Digital Detox**: Use Pomodoro technique — 25 min focused study, 5 min break.")
    improvement_tips.append("🤝 **Peer Learning**: Teaching concepts to others is the fastest way to master them.")

    return {
        "analysis": analysis,
        "daily_schedule": daily_schedule,
        "weekly_plan": weekly_plan,
        "subject_recommendations": subject_recommendations,
        "exam_strategy": exam_strategy,
        "improvement_tips": improvement_tips,
        "total_daily_hours": total_study,
        "exam_days": exam_days,
    }

def generate_performance_report(student_row: pd.Series, predicted_score: float = None) -> str:
    """Generate a text performance report for a student."""
    name = student_row.get("Name", "Student")
    student_id = student_row.get("Student_ID", "N/A")
    dept = student_row.get("Department", "N/A")
    semester = student_row.get("Semester", "N/A")
    attendance = student_row.get("Attendance_Percentage", 0)
    study_hours = student_row.get("Study_Hours_Per_Day", 0)
    final = student_row.get("Final_Score", 0)
    grade = student_row.get("Grade", "N/A")
    risk = student_row.get("Risk_Level", "N/A")

    report = f"""
STUDENT PERFORMANCE REPORT
===========================
Name         : {name}
Student ID   : {student_id}
Department   : {dept}
Semester     : {semester}

ACADEMIC SUMMARY
-----------------
Current Score    : {final:.1f} / 100
Current Grade    : {grade}
Attendance       : {attendance:.1f}%
Study Hours/Day  : {study_hours:.1f} hrs
Risk Level       : {risk}
"""
    if predicted_score is not None:
        report += f"Predicted Score  : {predicted_score:.1f} / 100\n"

    return report
