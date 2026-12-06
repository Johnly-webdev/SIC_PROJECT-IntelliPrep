import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

subjects = ["Operating Systems", "Data Structures & Algorithms", "Computer Networks", "DBMS", "Generative AI & ML"]
resource_types = ["Past Year Question Bank", "Revision Notes", "Video Lecture", "Mock Test", "Formula Cheat Sheet"]

topics_by_subject = {
    "Operating Systems": ["CPU Scheduling", "Deadlocks & Banker's Algorithm", "Page Replacement", "Semaphores & Synchronization", "Virtual Memory"],
    "Data Structures & Algorithms": ["Dynamic Programming", "Graph Traversals", "Binary Search Trees", "Greedy Algorithms", "Sorting & Hashing"],
    "Computer Networks": ["IP Subnetting", "TCP/IP & OSI Model", "Routing Protocols (RIP/OSPF)", "DHCP & DNS", "Network Security"],
    "DBMS": ["Normalization (1NF-BCNF)", "SQL Joins & Subqueries", "ACID & Transactions", "Indexing & B+ Trees", "ER Modeling"],
    "Generative AI & ML": ["Transformers & Attention", "RAG Pipelines", "CNN Fine-Tuning", "Prompt Engineering", "Evaluation Metrics"]
}

rows = []
for i in range(1, 201):
    subj = random.choice(subjects)
    topic = random.choice(topics_by_subject[subj])
    rtype = random.choice(resource_types)
    
    freq = random.randint(1, 10)
    time_mins = random.choice([10, 15, 20, 30, 45, 60, 90, 120, 180])
    diff = random.randint(1, 5)
    rating = round(random.uniform(3.2, 5.0), 1)
    
    time_str = f"{time_mins} mins" if random.random() < 0.25 else str(time_mins)
    if random.random() < 0.05:
        rating = np.nan
    if random.random() < 0.05:
        freq = np.nan

    rows.append({
        "resource_id": f"RES-{i:03d}",
        "title": f"{topic} - {rtype}",
        "subject": subj,
        "type": rtype,
        "exam_frequency": freq,
        "est_time_mins": time_str,
        "difficulty": diff,
        "user_rating": rating
    })

df = pd.DataFrame(rows)
df.to_csv("data/study_resources.csv", index=False)
print("✅ Success! Created data/study_resources.csv with", len(df), "rows.")
