import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords

# Load dataset
df = pd.read_csv(r"C:\Users\USER\Downloads\fake_job_postings.csv.zip")


# Drop unnecessary columns
df = df[['title', 'location', 'department', 'company_profile', 'description', 'requirements', 'benefits', 'employment_type', 'required_experience', 'required_education', 'industry', 'function', 'fraudulent']]

# Combine text columns
df['text'] = df['title'].fillna('') + " " + df['company_profile'].fillna('') + " " + df['description'].fillna('') + " " + df['requirements'].fillna('')

# Text preprocessing
stop_words = set(stopwords.words("english"))
def clean_text(text):
    text = re.sub(r'\W', ' ', text)
    text = text.lower()
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

df['clean_text'] = df['text'].apply(clean_text)

# Save cleaned file
df[['clean_text', 'fraudulent']].to_csv("cleaned_jobs.csv", index=False)
print("Cleaned data saved.")
