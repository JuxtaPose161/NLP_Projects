import pandas as pd


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class TFIDFRankingPipeline:
    def __init__(self, weights=(0.3, 0.5, 0.2)):
        self.w_title, self.w_stack, self.w_exp = weights
        self.vectorizer_title = TfidfVectorizer(stop_words='english')
        self.vectorizer_stack = TfidfVectorizer(stop_words='english')

    def calculate_experience_score(self, req_exp, res_exp):
        if req_exp == 0:
            return 1.0
        if res_exp >= req_exp:
            return 1.0
        return max(0.0, res_exp / req_exp)

    def rank(self, target_job_dict, df_resumes):
        all_titles = [target_job_dict['job_title']] + df_resumes['job_title'].tolist()
        all_stacks = [target_job_dict['required_stack']] + df_resumes['project_stack'].tolist()

        tfidf_titles = self.vectorizer_title.fit_transform(all_titles)
        tfidf_stacks = self.vectorizer_stack.fit_transform(all_stacks)

        job_title_vec = tfidf_titles[0:1]
        resume_titles_vec = tfidf_titles[1:]

        job_stack_vec = tfidf_stacks[0:1]
        resume_stacks_vec = tfidf_stacks[1:]

        sim_titles = cosine_similarity(job_title_vec, resume_titles_vec).flatten()
        sim_stacks = cosine_similarity(job_stack_vec, resume_stacks_vec).flatten()

        scores = []
        for idx in range(len(df_resumes)):
            req_e = target_job_dict['required_experience_years']
            res_e = df_resumes.iloc[idx]['project_experience_years']
            
            sim_exp = self.calculate_experience_score(req_e, res_e)
            
            final_score = (self.w_title * sim_titles[idx]) + \
                          (self.w_stack * sim_stacks[idx]) + \
                          (self.w_exp * sim_exp)
            
            scores.append({
                'resume_id': df_resumes.iloc[idx]['id'],
                'title_sim': sim_titles[idx],
                'stack_sim': sim_stacks[idx],
                'exp_sim': sim_exp,
                'final_score': final_score
            })
            
        result_df = pd.DataFrame(scores)
        return result_df.sort_values(by='final_score', ascending=False)