import re
import spacy
import pandas as pd
import numpy as np

nlp = spacy.load("en_core_web_lg")

class JobPreprocessor:
    def __init__(self, tech_gazetteer):
        self.tech_gazetteer = [t.lower() for t in tech_gazetteer]
        
    def clean_text(self, text):
        text = re.sub(r'http\S+\s*', ' ', text)
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip().lower()
        return text

    def extract_required_experience(self, text):
        pattern = r'(\d+)(?:\s*-\s*\d+)?\s*(?:\+|plus)?\s*(?:years?|yrs)\s*(?:of\s+)?(?:experience|exp)'
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return float(matches[0])
        return 0.0

    def extract_required_stack(self, text):
        cleaned = self.clean_text(text)
        doc = nlp(cleaned)
        tokens = [token.text for token in doc]
        found_stack = set()
        for tech in self.tech_gazetteer:
            if tech in tokens:
                found_stack.add(tech)
        return " ".join(list(found_stack))

    def process(self, dataframe):
        processed_data = []
        if 'job_title' in dataframe.columns:
            title_col = 'job_title'
        elif 'Role' in dataframe.columns:
            title_col = 'Role'
        else:
            title_col = 'company_name'
        for index, row in dataframe.iterrows():
            job_title = self.clean_text(str(row.get(title_col, '')))
            desc_text = str(row.get('job_description_text',
                           row.get('company_description',
                           row.get('Job_Description', ''))))
            
            req_stack = self.extract_required_stack(desc_text)
            req_exp = self.extract_required_experience(desc_text)
            
            processed_data.append({
                'id': index,
                'job_title': job_title,
                'required_stack': req_stack,
                'required_experience_years': req_exp,
                'raw_text': desc_text
            })
        return pd.DataFrame(processed_data)