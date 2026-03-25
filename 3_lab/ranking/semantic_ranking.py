import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cdist

class SemanticRankingPipeline:
    def __init__(self, weights=(0.3, 0.5, 0.2), model_name='all-MiniLM-L6-v2'):
        self.w_title, self.w_stack, self.w_exp = weights
        self.model = SentenceTransformer(model_name)

    def calculate_experience_score(self, req_exp, res_exp):
        if req_exp == 0:
            return 1.0
        if res_exp >= req_exp:
            return 1.0
        return max(0.0, res_exp / req_exp)

    def compute_cosine_similarity(self, vec1, vec2):
        return float(1.0 - cdist([vec1], [vec2], metric='cosine')[0, 0])

    def rank(self, target_job_dict, df_resumes):
        
        job_title_emb = self.model.encode(target_job_dict['job_title'])
        job_stack_emb = self.model.encode(target_job_dict['required_stack'])

        resume_titles = df_resumes['job_title'].tolist()
        resume_stacks = df_resumes['project_stack'].tolist()

        resume_titles_emb = self.model.encode(resume_titles)
        resume_stacks_emb = self.model.encode(resume_stacks)

        scores = []
        for idx in range(len(df_resumes)):
            res_title_vec = resume_titles_emb[idx]
            res_stack_vec = resume_stacks_emb[idx]
            
            sim_title = self.compute_cosine_similarity(job_title_emb, res_title_vec)
            sim_stack = self.compute_cosine_similarity(job_stack_emb, res_stack_vec)

            req_e = target_job_dict['required_experience_years']
            res_e = df_resumes.iloc[idx]['project_experience_years']
            sim_exp = self.calculate_experience_score(req_e, res_e)
            
            final_score = (self.w_title * sim_title) + \
                          (self.w_stack * sim_stack) + \
                          (self.w_exp * sim_exp)
            
            scores.append({
                'resume_id': df_resumes.iloc[idx]['id'],
                'title_sim': sim_title,
                'stack_sim': sim_stack,
                'exp_sim': sim_exp,
                'final_score': final_score
            })
            
        result_df = pd.DataFrame(scores)
        return result_df.sort_values(by='final_score', ascending=False)