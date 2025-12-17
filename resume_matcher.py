import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load resumes
resume_texts = []
resume_files = os.listdir("resumes")

for file in resume_files:
    with open(f"resumes/{file}", "r", encoding="utf-8") as f:
        resume_texts.append(f.read())

# Load job description
with open("job_description.txt", "r", encoding="utf-8") as f:
    job_description = f.read()

# Convert text to TF-IDF vectors
vectorizer = TfidfVectorizer(stop_words="english")
vectors = vectorizer.fit_transform([job_description] + resume_texts)

# Calculate similarity
similarity_scores = cosine_similarity(vectors[0:1], vectors[1:])[0]
print("Resume Matching Scores:\n")
for i, score in enumerate(similarity_scores):
    print(f"{resume_files[i]} → Match Score: {score:.2f}")