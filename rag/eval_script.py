import csv
import json
import sys
import os

# Ensure the current directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from services.retrieval_service import query_chunks
from services.global_corpus_service import sync_global_corpus

csv_path = r"d:\Semesters\Semester-8\Gen-AI\Project\LawIntel\rag_evaluation_dataset_complex.csv"

# First sync the global corpus to ensure documents are processed
print("Syncing global corpus...")
sync_global_corpus()
print("Global corpus synced.")

# Read the CSV
rows = []
with open(csv_path, mode='r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    if 'retrieved_chunks' not in fieldnames:
        fieldnames.append('retrieved_chunks')
    for row in reader:
        rows.append(row)

# Process queries
for i, row in enumerate(rows):
    query = row['Query']
    print(f"Processing query {i+1}/{len(rows)}...")
    
    # Use the RAG pipeline to get chunks
    try:
        result = query_chunks(query, n_results=12, top_k=3)
        # Get top 3 chunks text
        top_chunks = [chunk.text for chunk in result.final_chunks[:3]]
        
        # Store as JSON string array
        row['retrieved_chunks'] = json.dumps(top_chunks)
    except Exception as e:
        print(f"Error processing query {i+1}: {e}")
        row['retrieved_chunks'] = json.dumps([])

# Write back to the CSV
with open(csv_path, mode='w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("Evaluation completed successfully.")
