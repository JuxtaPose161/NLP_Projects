"""
End-to-end Resume Ranking Pipeline orchestrator.

Wires together:
  - ResumePreprocessor  (preprocessors/resume_preprocessor.py)
  - JobPreprocessor     (preprocessors/job_preprocessor.py)
  - TFIDFRankingPipeline (ranking/tf-idf_ranking.py) — loaded via importlib
  - SemanticRankingPipeline (ranking/semantic_ranking.py)
  - BoWRankingPipeline  (pipelines/bow_ranking.py)
"""

import os
import sys
import importlib.util

import pandas as pd

# Allow imports from the 3_lab root regardless of working directory
_LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from preprocessors.resume_preprocessor import ResumePreprocessor
from preprocessors.job_preprocessor import JobPreprocessor
from ranking.semantic_ranking import SemanticRankingPipeline
from pipelines.bow_ranking import BoWRankingPipeline

# tf-idf_ranking.py has a hyphen — cannot be imported with a normal import statement
_tfidf_spec = importlib.util.spec_from_file_location(
    'tfidf_ranking',
    os.path.join(_LAB_DIR, 'ranking', 'tf-idf_ranking.py')
)
_tfidf_mod = importlib.util.module_from_spec(_tfidf_spec)
_tfidf_spec.loader.exec_module(_tfidf_mod)
TFIDFRankingPipeline = _tfidf_mod.TFIDFRankingPipeline


class ResumeRankingPipeline:
    """
    End-to-end pipeline that preprocesses raw DataFrames and ranks resumes
    using three independent methods: TF-IDF, Bag-of-Words, and Semantic.

    Parameters
    ----------
    tech_gazetteer : list[str]
        List of technology keywords to extract from resume and job text.
    weights : tuple
        (title_weight, stack_weight, experience_weight). Must sum to 1.0.
    semantic_model : str
        HuggingFace model name for SentenceTransformer.
    """

    def __init__(self,
                 tech_gazetteer,
                 weights=(0.3, 0.5, 0.2),
                 semantic_model='all-MiniLM-L6-v2'):
        self.resume_prep = ResumePreprocessor(tech_gazetteer)
        self.job_prep    = JobPreprocessor(tech_gazetteer)
        self.tfidf       = TFIDFRankingPipeline(weights=weights)
        self.semantic    = SemanticRankingPipeline(weights=weights,
                                                   model_name=semantic_model)
        self.bow         = BoWRankingPipeline(weights=weights)

    def preprocess(self, df_resumes_raw, df_jobs_raw):
        """
        Preprocess raw resume and job DataFrames.

        Parameters
        ----------
        df_resumes_raw : pd.DataFrame
            Must have columns 'Category' and 'Resume'.
        df_jobs_raw : pd.DataFrame
            Must have columns 'job_title'/'Role' and
            'job_description_text'/'Job_Description'.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            (df_resumes_processed, df_jobs_processed)
        """
        df_res = self.resume_prep.process(df_resumes_raw)
        df_job = self.job_prep.process(df_jobs_raw)
        return df_res, df_job

    def rank_all(self, target_job_dict, df_resumes_processed, top_n=20):
        """
        Run all three ranking methods on the same target job.

        Parameters
        ----------
        target_job_dict : dict
            One row from df_jobs_processed converted to dict, with keys:
            'job_title', 'required_stack', 'required_experience_years'.
        df_resumes_processed : pd.DataFrame
            Output of preprocess().
        top_n : int
            Number of top candidates to include in per-method results.

        Returns
        -------
        dict with keys:
            'tfidf'      — top-N ranked DataFrame from TF-IDF
            'bow'        — top-N ranked DataFrame from BoW
            'semantic'   — top-N ranked DataFrame from Semantic
            'comparison' — merged DataFrame with all three scores per resume
        """
        tfidf_res    = self.tfidf.rank(target_job_dict, df_resumes_processed)
        bow_res      = self.bow.rank(target_job_dict, df_resumes_processed)
        semantic_res = self.semantic.rank(target_job_dict, df_resumes_processed)

        def add_method_cols(df, method):
            df = df.copy().reset_index(drop=True)
            df[f'{method}_rank']  = range(1, len(df) + 1)
            df[f'{method}_score'] = df['final_score']
            return df[['resume_id', f'{method}_score', f'{method}_rank']]

        tfidf_r    = add_method_cols(tfidf_res,    'tfidf')
        bow_r      = add_method_cols(bow_res,      'bow')
        semantic_r = add_method_cols(semantic_res, 'semantic')

        comparison = (
            tfidf_r
            .merge(bow_r,      on='resume_id', how='outer')
            .merge(semantic_r, on='resume_id', how='outer')
        )

        meta = df_resumes_processed[['id', 'job_title']].rename(
            columns={'id': 'resume_id', 'job_title': 'category'})
        comparison = comparison.merge(meta, on='resume_id', how='left')

        return {
            'tfidf':      tfidf_res.head(top_n),
            'bow':        bow_res.head(top_n),
            'semantic':   semantic_res.head(top_n),
            'comparison': comparison,
        }
