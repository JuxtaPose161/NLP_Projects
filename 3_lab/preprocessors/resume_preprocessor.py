import re
import spacy
import pandas as pd
import numpy as np

nlp = spacy.load("en_core_web_lg")

class ResumePreprocessor:
    def __init__(self, tech_gazetteer):
        self.tech_gazetteer = [t.lower() for t in tech_gazetteer]
        
    def clean_text(self, text):
        text = re.sub(r'http\S+\s*', ' ', text)
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip().lower()
        return text

    def extract_project_section(self, text):
        project_pattern = r'(?i)(?:projects?|portfolio)(.*?)(?:education|experience|skills|hobbies|interests|$)'
        match = re.search(project_pattern, text, re.DOTALL)
        if match:
            return match.group(1)
        return "" 

    def extract_project_experience(self, project_text):
        total_years = 0.0
        year_pattern = r'(\d+)\s*(?:-|to)?\s*(?:\d+)?\s*(?:years?|yrs)'
        month_pattern = r'(\d+)\s*(?:-|to)?\s*(?:\d+)?\s*months?'
        for m in re.findall(year_pattern, project_text, re.IGNORECASE):
            total_years += float(m)
        for m in re.findall(month_pattern, project_text, re.IGNORECASE):
            total_years += float(m) / 12.0
        return total_years if total_years > 0 else 0.5

    def extract_project_stack(self, project_text):
        cleaned_text = self.clean_text(project_text)
        doc = nlp(cleaned_text)
        tokens = [token.text for token in doc]
        found_stack = set()
        for tech in self.tech_gazetteer:
            if tech in tokens:
                found_stack.add(tech)
        return " ".join(list(found_stack))

    def process(self, dataframe):
        processed_data = []
        for index, row in dataframe.iterrows():
            job_title = self.clean_text(str(row.get('Category', '')))
            full_text = str(row.get('Resume', ''))
            
            project_block = self.extract_project_section(full_text)
            if not project_block.strip():
                project_block = full_text 
                
            project_stack = self.extract_project_stack(project_block)
            project_exp = self.extract_project_experience(project_block)
            
            processed_data.append({
                'id': index,
                'job_title': job_title,
                'project_stack': project_stack,
                'project_experience_years': project_exp,
                'raw_text': full_text
            })
        return pd.DataFrame(processed_data)