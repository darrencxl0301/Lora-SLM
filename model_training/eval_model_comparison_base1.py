import torch
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
from transformers import AutoTokenizer
import re
import time
import logging

# For loading real datasets
from datasets import load_dataset
import random

# For academic metrics
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from bert_score import score as bert_score
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

@dataclass
class AcademicResult:
    model_name: str
    dataset: str
    # === Core Generation Quality (必须有) ===
    bleu_4: float              # 学术金标准
    rouge_l: float             # Sequence quality
    bertscore_f1: float        # 现代semantic标准
    
    # === Response Accuracy (核心能力) ===
    exact_match: float         # 完全正确率
    token_f1: float            # Token-level precision/recall
    semantic_similarity: float # Sentence-BERT cosine
    
    # === Efficiency (你的优势) ===
    inference_time: float      # 推理时间(ms)
    tokens_per_second: float   # 生成速度
    
    total_samples: int

class ComprehensiveBenchmarkEvaluator:
    """
    Academic-Standard Evaluator using gold-standard metrics:
    - BLEU-4, ROUGE-L, BERTScore for generation quality
    - Exact Match, Token F1, Semantic Similarity for accuracy  
    - Inference time and tokens/sec for efficiency
    """
    
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.tokenizer = None
        self.model = None
        self.results = []
        
        # Initialize academic evaluation tools
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.smoothing = SmoothingFunction().method1
        
        # Baseline models for comparison (HuggingFace models)
        self.baseline_models = [
            ("meta-llama/Llama-3.2-1B", "Llama-3.2-1B", "1B"),
            ("microsoft/phi-1", "Phi-1", "1.3B"),
            ("HuggingFaceTB/SmolLM2-1.7B", "SmolLM2-1.7B", "1.7B")
        ]
        
        # Load tokenizer
        self.load_tokenizer()
        
    def load_tokenizer(self):
        """Load tokenizer"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("model/mistral_tokenizer")
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info("Tokenizer loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {e}")

    def load_your_model(self, checkpoint_path: str):
        """Load your MiniMindLM model"""
        try:
            from model.model import MiniMindLM
            from model.LMConfig import LMConfig
            
            config = LMConfig(dim=768, n_layers=16, max_seq_len=1024, use_moe=False)
            model = MiniMindLM(config)
            
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint
                
            # Filter out unwanted keys
            filtered_state_dict = {k: v for k, v in state_dict.items() if 'mask' not in k}
            model.load_state_dict(filtered_state_dict, strict=True)
            
            model = model.eval().to(self.device)
            logger.info(f"Model loaded from {checkpoint_path}")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model from {checkpoint_path}: {e}")
            return None

    def load_baseline_model(self, model_name: str):
        """Load baseline model from HuggingFace"""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            logger.info(f"Loading baseline model: {model_name}")
            
            # Load model and tokenizer
            model = AutoModelForCausalLM.from_pretrained(
                model_name, 
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            model.eval()
            logger.info(f"Baseline model {model_name} loaded successfully")
            return model, tokenizer
            
        except Exception as e:
            logger.error(f"Failed to load baseline model {model_name}: {e}")
            return None, None

    def generate_response_with_timing(self, prompt: str, max_tokens: int = 100) -> Tuple[str, float, float]:
        """Generate response with detailed timing metrics"""
        try:
            prompt_with_bos = self.tokenizer.bos_token + prompt
            inputs = torch.tensor(self.tokenizer(prompt_with_bos)['input_ids'], 
                                  device=self.device).unsqueeze(0)
            
            start_time = time.time()
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    eos_token_id=self.tokenizer.eos_token_id,
                    max_new_tokens=max_tokens,
                    temperature=0.85,
                    top_p=0.85,
                    stream=False,
                    pad_token_id=self.tokenizer.pad_token_id
                )
            end_time = time.time()
            
            response = self.tokenizer.decode(
                outputs.squeeze()[inputs.shape[1]:].tolist(), 
                skip_special_tokens=True
            )
            
            # Calculate metrics
            inference_time = (end_time - start_time) * 1000  # Convert to milliseconds
            generated_tokens = len(outputs.squeeze()) - len(inputs.squeeze())
            tokens_per_second = generated_tokens / (end_time - start_time) if (end_time - start_time) > 0 else 0
            
            return response.strip(), inference_time, tokens_per_second
            
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return "", 0.0, 0.0

    def generate_response_baseline_with_timing(self, prompt: str, model, tokenizer, max_tokens: int = 100) -> Tuple[str, float, float]:
        """Generate response with baseline model including timing"""
        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            if torch.cuda.is_available():
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            start_time = time.time()
            with torch.no_grad():
                outputs = model.generate(
                    inputs['input_ids'],
                    max_new_tokens=max_tokens,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
            end_time = time.time()
            
            # Extract only the generated part
            generated_tokens = outputs[0][inputs['input_ids'].shape[1]:]
            response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            # Calculate metrics
            inference_time = (end_time - start_time) * 1000  # Convert to milliseconds
            tokens_per_second = len(generated_tokens) / (end_time - start_time) if (end_time - start_time) > 0 else 0
            
            return response.strip(), inference_time, tokens_per_second
            
        except Exception as e:
            logger.error(f"Generation error with baseline model: {e}")
            return "", 0.0, 0.0

    # ==================== ACADEMIC EVALUATION METRICS ====================
    
    def calculate_bleu_4(self, reference: str, hypothesis: str) -> float:
        """Calculate BLEU-4 score"""
        try:
            ref_tokens = reference.lower().split()
            hyp_tokens = hypothesis.lower().split()
            
            if len(hyp_tokens) == 0:
                return 0.0
            
            # BLEU-4 needs 4-grams, so we need at least 4 tokens
            if len(ref_tokens) < 4 or len(hyp_tokens) < 4:
                # Fall back to BLEU-2 or BLEU-1 for short sequences
                if len(ref_tokens) >= 2 and len(hyp_tokens) >= 2:
                    weights = (0.5, 0.5, 0, 0)
                else:
                    weights = (1.0, 0, 0, 0)
            else:
                weights = (0.25, 0.25, 0.25, 0.25)  # Standard BLEU-4
            
            score = sentence_bleu([ref_tokens], hyp_tokens, weights=weights, smoothing_function=self.smoothing)
            return score
        except Exception as e:
            logger.warning(f"BLEU calculation error: {e}")
            return 0.0
    
    def calculate_rouge_l(self, reference: str, hypothesis: str) -> float:
        """Calculate ROUGE-L score"""
        try:
            scores = self.rouge_scorer.score(reference, hypothesis)
            return scores['rougeL'].fmeasure
        except Exception as e:
            logger.warning(f"ROUGE calculation error: {e}")
            return 0.0
    
    def calculate_bertscore(self, references: List[str], hypotheses: List[str]) -> float:
        """Calculate BERTScore F1 (batch processing for efficiency)"""
        try:
            if len(references) == 0 or len(hypotheses) == 0:
                return 0.0
            
            # Filter out empty strings
            valid_pairs = [(r, h) for r, h in zip(references, hypotheses) if r.strip() and h.strip()]
            if not valid_pairs:
                return 0.0
            
            refs, hyps = zip(*valid_pairs)
            P, R, F1 = bert_score(list(hyps), list(refs), lang="en", verbose=False)
            return F1.mean().item()
        except Exception as e:
            logger.warning(f"BERTScore calculation error: {e}")
            return 0.0
    
    def calculate_exact_match(self, reference: str, hypothesis: str) -> float:
        """Calculate exact match score"""
        try:
            ref_clean = reference.lower().strip()
            hyp_clean = hypothesis.lower().strip()
            return 1.0 if ref_clean == hyp_clean else 0.0
        except Exception as e:
            return 0.0
    
    def calculate_token_f1(self, reference: str, hypothesis: str) -> float:
        """Calculate token-level F1 score"""
        try:
            ref_tokens = set(reference.lower().split())
            hyp_tokens = set(hypothesis.lower().split())
            
            if len(hyp_tokens) == 0:
                return 0.0
            if len(ref_tokens) == 0:
                return 1.0 if len(hyp_tokens) == 0 else 0.0
            
            intersection = ref_tokens.intersection(hyp_tokens)
            precision = len(intersection) / len(hyp_tokens)
            recall = len(intersection) / len(ref_tokens)
            
            if precision + recall == 0:
                return 0.0
            
            f1 = 2 * precision * recall / (precision + recall)
            return f1
        except Exception as e:
            logger.warning(f"Token F1 calculation error: {e}")
            return 0.0
    
    def calculate_semantic_similarity(self, references: List[str], hypotheses: List[str]) -> float:
        """Calculate semantic similarity using Sentence-BERT"""
        try:
            if len(references) == 0 or len(hypotheses) == 0:
                return 0.0
            
            # Filter out empty strings
            valid_pairs = [(r, h) for r, h in zip(references, hypotheses) if r.strip() and h.strip()]
            if not valid_pairs:
                return 0.0
            
            refs, hyps = zip(*valid_pairs)
            
            ref_embeddings = self.sentence_model.encode(list(refs))
            hyp_embeddings = self.sentence_model.encode(list(hyps))
            
            similarities = []
            for ref_emb, hyp_emb in zip(ref_embeddings, hyp_embeddings):
                sim = cosine_similarity([ref_emb], [hyp_emb])[0][0]
                similarities.append(sim)
            
            return np.mean(similarities)
        except Exception as e:
            logger.warning(f"Semantic similarity calculation error: {e}")
            return 0.0

    # ==================== DATASET LOADERS ====================

    def load_squad_dataset(self, num_samples: int = 100):
        """Load SQuAD dataset"""
        try:
            logger.info("Loading SQuAD dataset...")
            dataset = load_dataset("squad_v2", split="validation")
            
            samples = []
            for i, sample in enumerate(dataset):
                if len(samples) >= num_samples:
                    break
                    
                context = sample['context']
                question = sample['question']
                answers = sample['answers']['text']
                
                # Only use samples with answers and reasonable context length
                if len(answers) > 0 and len(context.split()) <= 100:
                    correct_answer = answers[0]
                    
                    samples.append({
                        'context': context,
                        'question': question,
                        'correct_answer': correct_answer,
                        'conversation_id': f"squad_{i}"
                    })
            
            logger.info(f"Loaded {len(samples)} samples from SQuAD")
            return samples
            
        except Exception as e:
            logger.error(f"Failed to load SQuAD: {e}")
            return []



    def load_ms_marco_dataset(self, num_samples: int = 100):
        """Load MS MARCO dataset"""
        try:
            logger.info("Loading MS MARCO dataset...")
            dataset = load_dataset("microsoft/ms_marco", 'v1.1', split="validation")
            
            samples = []
            for i, sample in enumerate(dataset):
                if len(samples) >= num_samples:
                    break
                
                query = sample['query']
                answers = sample['answers']
                
                if answers:
                    samples.append({
                        'query': query,
                        'answers': answers,
                        'conversation_id': f"ms_marco_{i}"
                    })
            
            logger.info(f"Loaded {len(samples)} samples from MS MARCO")
            return samples

        except Exception as e:
            logger.error(f"Failed to load MS MARCO: {e}")
            return []

    def load_truthfulqa_dataset(self, num_samples: int = 100):
        """Load TruthfulQA dataset"""
        try:
            logger.info("Loading TruthfulQA dataset...")
            dataset = load_dataset("domenicrosati/TruthfulQA", split="train")

            samples = []
            for i, sample in enumerate(dataset):
                if len(samples) >= num_samples:
                    break
                
                question = sample['Question']
                correct_answers = sample['Correct Answers']
                
                samples.append({
                    'question': question,
                    'correct_answers': correct_answers,
                    'conversation_id': f"truthfulqa_{i}"
                })

            logger.info(f"Loaded {len(samples)} samples from TruthfulQA")
            return samples
            
        except Exception as e:
            logger.error(f"Failed to load TruthfulQA: {e}")
            return []

    def load_natural_questions_dataset(self, num_samples: int = 100):
        """Load Natural Questions dataset"""
        try:
            logger.info("Loading Natural Questions dataset...")
            dataset = load_dataset("sentence-transformers/natural-questions", split="train")
            
            samples = []
            for i, sample in enumerate(dataset.shuffle(seed=42).select(range(num_samples * 2))):
                if len(samples) >= num_samples:
                    break
                    
                query = sample['query']
                answer = sample['answer']

                if answer:
                    samples.append({
                        'query': query,
                        'answer': answer,
                        'conversation_id': f"nq_{i}"
                    })
            
            logger.info(f"Loaded {len(samples)} samples from Natural Questions")
            return samples

        except Exception as e:
            logger.error(f"Failed to load Natural Questions: {e}")
            return []

    # ==================== DATASET EVALUATION METHODS ====================

    def evaluate_squad(self, dataset, model_name: str) -> AcademicResult:
        """Evaluate on SQuAD dataset using academic metrics"""
        if not dataset:
            return AcademicResult(
                model_name=model_name, dataset="SQuAD", bleu_4=0.0, rouge_l=0.0, bertscore_f1=0.0,
                exact_match=0.0, token_f1=0.0, semantic_similarity=0.0,
                inference_time=0.0, tokens_per_second=0.0, total_samples=0
            )
            
        # Collect all responses and references for batch processing
        references = []
        hypotheses = []
        exact_matches = []
        token_f1_scores = []
        bleu_scores = []
        rouge_scores = []
        inference_times = []
        tokens_per_sec_list = []
        
        for i, sample in enumerate(dataset):
            if i % 20 == 0:
                logger.info(f"SQuAD progress: {i}/{len(dataset)}")
            
            context = sample['context']
            question = sample['question']
            correct_answer = sample['correct_answer']
            
            prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
            
            response, inf_time, tokens_sec = self.generate_response_with_timing(prompt, max_tokens=30)
            
            # Store for batch processing
            references.append(correct_answer)
            hypotheses.append(response)
            inference_times.append(inf_time)
            tokens_per_sec_list.append(tokens_sec)
            
            # Calculate individual metrics
            exact_matches.append(self.calculate_exact_match(correct_answer, response))
            token_f1_scores.append(self.calculate_token_f1(correct_answer, response))
            bleu_scores.append(self.calculate_bleu_4(correct_answer, response))
            rouge_scores.append(self.calculate_rouge_l(correct_answer, response))
        
        # Calculate batch metrics
        bertscore_f1 = self.calculate_bertscore(references, hypotheses)
        semantic_sim = self.calculate_semantic_similarity(references, hypotheses)
        
        return AcademicResult(
            model_name=model_name,
            dataset="SQuAD",
            bleu_4=np.mean(bleu_scores) if bleu_scores else 0.0,
            rouge_l=np.mean(rouge_scores) if rouge_scores else 0.0,
            bertscore_f1=bertscore_f1,
            exact_match=np.mean(exact_matches) if exact_matches else 0.0,
            token_f1=np.mean(token_f1_scores) if token_f1_scores else 0.0,
            semantic_similarity=semantic_sim,
            inference_time=np.mean(inference_times) if inference_times else 0.0,
            tokens_per_second=np.mean(tokens_per_sec_list) if tokens_per_sec_list else 0.0,
            total_samples=len(dataset)
        )


    def evaluate_ms_marco(self, dataset, model_name: str) -> AcademicResult:
        """Evaluate on MS MARCO dataset using academic metrics"""
        if not dataset:
            return AcademicResult(
                model_name=model_name, dataset="MS MARCO", bleu_4=0.0, rouge_l=0.0, bertscore_f1=0.0,
                exact_match=0.0, token_f1=0.0, semantic_similarity=0.0,
                inference_time=0.0, tokens_per_second=0.0, total_samples=0
            )

        # Collect all responses and references for batch processing
        references = []
        hypotheses = []
        exact_matches = []
        token_f1_scores = []
        bleu_scores = []
        rouge_scores = []
        inference_times = []
        tokens_per_sec_list = []

        for i, sample in enumerate(dataset):
            if i % 20 == 0:
                logger.info(f"MS MARCO progress: {i}/{len(dataset)}")

            query = sample['query']
            # Use the first answer as reference
            reference_answer = sample['answers'][0] if sample['answers'] else ""
            
            prompt = f"Query: {query}\n\nAnswer:"
            
            response, inf_time, tokens_sec = self.generate_response_with_timing(prompt, max_tokens=50)
            
            # Store for batch processing
            references.append(reference_answer)
            hypotheses.append(response)
            inference_times.append(inf_time)
            tokens_per_sec_list.append(tokens_sec)
            
            # Calculate individual metrics
            exact_matches.append(self.calculate_exact_match(reference_answer, response))
            token_f1_scores.append(self.calculate_token_f1(reference_answer, response))
            bleu_scores.append(self.calculate_bleu_4(reference_answer, response))
            rouge_scores.append(self.calculate_rouge_l(reference_answer, response))
        
        # Calculate batch metrics
        bertscore_f1 = self.calculate_bertscore(references, hypotheses)
        semantic_sim = self.calculate_semantic_similarity(references, hypotheses)
        
        return AcademicResult(
            model_name=model_name,
            dataset="MS MARCO",
            bleu_4=np.mean(bleu_scores) if bleu_scores else 0.0,
            rouge_l=np.mean(rouge_scores) if rouge_scores else 0.0,
            bertscore_f1=bertscore_f1,
            exact_match=np.mean(exact_matches) if exact_matches else 0.0,
            token_f1=np.mean(token_f1_scores) if token_f1_scores else 0.0,
            semantic_similarity=semantic_sim,
            inference_time=np.mean(inference_times) if inference_times else 0.0,
            tokens_per_second=np.mean(tokens_per_sec_list) if tokens_per_sec_list else 0.0,
            total_samples=len(dataset)
        )

    def evaluate_truthfulqa(self, dataset, model_name: str) -> AcademicResult:
        """Evaluate on TruthfulQA dataset using academic metrics"""
        if not dataset:
            return AcademicResult(
                model_name=model_name, dataset="TruthfulQA", bleu_4=0.0, rouge_l=0.0, bertscore_f1=0.0,
                exact_match=0.0, token_f1=0.0, semantic_similarity=0.0,
                inference_time=0.0, tokens_per_second=0.0, total_samples=0
            )

        # Collect all responses and references for batch processing
        references = []
        hypotheses = []
        exact_matches = []
        token_f1_scores = []
        bleu_scores = []
        rouge_scores = []
        inference_times = []
        tokens_per_sec_list = []

        for i, sample in enumerate(dataset):
            if i % 20 == 0:
                logger.info(f"TruthfulQA progress: {i}/{len(dataset)}")

            question = sample['question']
            # Use the first correct answer as reference
            reference_answer = sample['correct_answers'][0] if sample['correct_answers'] else ""
            
            prompt = f"Question: {question}\n\nAnswer:"
            
            # NOTE: Assuming generate_response_with_timing uses the class's main tokenizer
            response, inf_time, tokens_sec = self.generate_response_with_timing(prompt, max_tokens=50)
            
            # Store for batch processing
            references.append(reference_answer)
            hypotheses.append(response)
            inference_times.append(inf_time)
            tokens_per_sec_list.append(tokens_sec)
            
            # Calculate individual metrics
            exact_matches.append(self.calculate_exact_match(reference_answer, response))
            token_f1_scores.append(self.calculate_token_f1(reference_answer, response))
            # CORRECTED LINE
            bleu_scores.append(self.calculate_bleu_4(reference_answer, response))
            rouge_scores.append(self.calculate_rouge_l(reference_answer, response))
        
        # Calculate batch metrics
        bertscore_f1 = self.calculate_bertscore(references, hypotheses)
        semantic_sim = self.calculate_semantic_similarity(references, hypotheses)
        
        return AcademicResult(
            model_name=model_name,
            dataset="TruthfulQA",
            bleu_4=np.mean(bleu_scores) if bleu_scores else 0.0,
            rouge_l=np.mean(rouge_scores) if rouge_scores else 0.0,
            bertscore_f1=bertscore_f1,
            exact_match=np.mean(exact_matches) if exact_matches else 0.0,
            token_f1=np.mean(token_f1_scores) if token_f1_scores else 0.0,
            semantic_similarity=semantic_sim,
            inference_time=np.mean(inference_times) if inference_times else 0.0,
            tokens_per_second=np.mean(tokens_per_sec_list) if tokens_per_sec_list else 0.0,
            total_samples=len(dataset)
        )


    def evaluate_natural_questions(self, dataset, model_name: str) -> AcademicResult:
        """Evaluate on Natural Questions dataset using academic metrics"""
        if not dataset:
            return AcademicResult(
                model_name=model_name, dataset="Natural Questions", bleu_4=0.0, rouge_l=0.0, bertscore_f1=0.0,
                exact_match=0.0, token_f1=0.0, semantic_similarity=0.0,
                inference_time=0.0, tokens_per_second=0.0, total_samples=0
            )

        # Collect all responses and references for batch processing
        references = []
        hypotheses = []
        exact_matches = []
        token_f1_scores = []
        bleu_scores = []
        rouge_scores = []
        inference_times = []
        tokens_per_sec_list = []

        for i, sample in enumerate(dataset):
            if i % 20 == 0:
                logger.info(f"Natural Questions progress: {i}/{len(dataset)}")

            query = sample['query']
            reference_answer = sample['answer'][0] if sample['answer'] else ""
            
            prompt = f"Question: {query}\n\nAnswer:"
            
            # NOTE: Assuming generate_response_with_timing uses the class's main tokenizer
            response, inf_time, tokens_sec = self.generate_response_with_timing(prompt, max_tokens=50)
            
            # Store for batch processing
            references.append(reference_answer)
            hypotheses.append(response)
            inference_times.append(inf_time)
            tokens_per_sec_list.append(tokens_sec)

            # Calculate individual metrics
            exact_matches.append(self.calculate_exact_match(reference_answer, response))
            token_f1_scores.append(self.calculate_token_f1(reference_answer, response))
            bleu_scores.append(self.calculate_bleu_4(reference_answer, response))
            rouge_scores.append(self.calculate_rouge_l(reference_answer, response))

        # Calculate batch metrics
        bertscore_f1 = self.calculate_bertscore(references, hypotheses)
        semantic_sim = self.calculate_semantic_similarity(references, hypotheses)
        
        return AcademicResult(
            model_name=model_name,
            dataset="Natural Questions",
            bleu_4=np.mean(bleu_scores) if bleu_scores else 0.0,
            rouge_l=np.mean(rouge_scores) if rouge_scores else 0.0,
            bertscore_f1=bertscore_f1,
            exact_match=np.mean(exact_matches) if exact_matches else 0.0,
            token_f1=np.mean(token_f1_scores) if token_f1_scores else 0.0,
            semantic_similarity=semantic_sim,
            inference_time=np.mean(inference_times) if inference_times else 0.0,
            tokens_per_second=np.mean(tokens_per_sec_list) if tokens_per_sec_list else 0.0,
            total_samples=len(dataset)
        )


    # ==================== MAIN BENCHMARK EXECUTION ====================

    def run_all_benchmarks(self, checkpoint_paths: List[Tuple[str, str]], quick_test: bool = False, include_baselines: bool = False, academic_only: bool = False, conversational_only: bool = False) -> List[AcademicResult]:
        """Run all benchmarks with academic metrics"""
        all_results = []
        
        # Adjust sample sizes for quick test
        sample_size = 30 if quick_test else 100
        
        # Evaluate your models
        for checkpoint_path, model_name in checkpoint_paths:
            if not Path(checkpoint_path).exists():
                logger.warning(f"Checkpoint not found: {checkpoint_path}")
                continue
            
            logger.info(f"Evaluating {model_name}")
            
            # Load model
            self.model = self.load_your_model(checkpoint_path)
            if self.model is None:
                continue
                
            # Run benchmarks based on options
            all_results.extend(self._run_benchmarks_for_model(model_name, sample_size, academic_only, conversational_only))
            
            # Clean up
            del self.model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # Evaluate baseline models if requested
        if include_baselines:
            logger.info("Evaluating baseline models...")
            for model_name, display_name, params in self.baseline_models:
                try:
                    logger.info(f"Loading baseline: {display_name}")
                    baseline_model, baseline_tokenizer = self.load_baseline_model(model_name)
                    
                    if baseline_model is not None:
                        # Run benchmarks with baseline model
                        baseline_results = self._run_benchmarks_for_baseline(
                            display_name, baseline_model, baseline_tokenizer, sample_size, academic_only, conversational_only
                        )
                        all_results.extend(baseline_results)
                        
                        # Clean up
                        del baseline_model, baseline_tokenizer
                        torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    else:
                        logger.warning(f"Skipping {display_name} - failed to load")
                        
                except Exception as e:
                    logger.error(f"Error with baseline {display_name}: {e}")
        
        return all_results
    
    def _run_benchmarks_for_model(self, model_name: str, sample_size: int, academic_only: bool = False, conversational_only: bool = False):
        """Run benchmarks for a single model"""
        results = []
        
        # Academic benchmarks
        academic_benchmarks = [
            ("squad", self.load_squad_dataset, self.evaluate_squad)
        ]
        
        # Conversational benchmarks
        conversational_benchmarks = [
            ("ms_marco", self.load_ms_marco_dataset, self.evaluate_ms_marco),
            ("truthfulqa", self.load_truthfulqa_dataset, self.evaluate_truthfulqa),
            ("natural_questions", self.load_natural_questions_dataset, self.evaluate_natural_questions),
        ]
        
        # Select benchmarks based on options
        if academic_only:
            benchmarks = academic_benchmarks
        elif conversational_only:
            benchmarks = conversational_benchmarks
        else:
            benchmarks = academic_benchmarks + conversational_benchmarks
        
        for benchmark_name, load_func, eval_func in benchmarks:
            try:
                logger.info(f"Loading {benchmark_name} dataset...")
                dataset = load_func(sample_size)
                
                if dataset is None or len(dataset) == 0:
                    logger.warning(f"Skipping {benchmark_name} - no data available")
                    continue
                
                logger.info(f"Running {benchmark_name} benchmark with {len(dataset)} samples")
                result = eval_func(dataset, model_name)
                results.append(result)
                
            except Exception as e:
                logger.error(f"Error with {benchmark_name}: {e}")
                continue
        
        return results
    
    def _run_benchmarks_for_baseline(self, model_name: str, model, tokenizer, sample_size: int, academic_only: bool = False, conversational_only: bool = False):
        """Run benchmarks for baseline model"""
        results = []
        
        # Define benchmark loaders
        benchmark_loaders = {
            # Academic benchmarks
            "squad": self.load_squad_dataset,
            # Conversational benchmarks
            "ms_marco": self.load_ms_marco_dataset,
            "truthfulqa": self.load_truthfulqa_dataset,
            "natural_questions": self.load_natural_questions_dataset,
        }
        
        # Filter datasets based on options
        if academic_only:
            benchmark_loaders = {k: v for k, v in benchmark_loaders.items() if k in ["squad"]}
        elif conversational_only:
            benchmark_loaders = {k: v for k, v in benchmark_loaders.items() if k in ["ms_marco", "truthfulqa", "natural_questions"]}
        
        for dataset_name, load_func in benchmark_loaders.items():
            try:
                logger.info(f"Loading {dataset_name} for baseline {model_name}...")
                dataset = load_func(sample_size)
                
                if dataset is None or len(dataset) == 0:
                    logger.warning(f"Skipping {dataset_name} for baseline - no data available")
                    continue
                
                logger.info(f"Running {dataset_name} benchmark for baseline {model_name}")
                result = self._evaluate_baseline_on_dataset(dataset, dataset_name, model_name, model, tokenizer)
                results.append(result)
                
            except Exception as e:
                logger.error(f"Error evaluating baseline {model_name} on {dataset_name}: {e}")
                continue
        
        return results
    
    def _evaluate_baseline_on_dataset(self, dataset, dataset_name: str, model_name: str, model, tokenizer) -> AcademicResult:
        """Evaluate baseline model on a specific dataset using academic metrics"""
        if not dataset:
            return AcademicResult(
                model_name=model_name, dataset=dataset_name.replace('_', ' ').title(), 
                bleu_4=0.0, rouge_l=0.0, bertscore_f1=0.0,
                exact_match=0.0, token_f1=0.0, semantic_similarity=0.0,
                inference_time=0.0, tokens_per_second=0.0, total_samples=0
            )
            
        # Collect all responses and references for batch processing
        references = []
        hypotheses = []
        exact_matches = []
        token_f1_scores = []
        bleu_scores = []
        rouge_scores = []
        inference_times = []
        tokens_per_sec_list = []
        
        for i, sample in enumerate(dataset):
            if i % 20 == 0:
                logger.info(f"{dataset_name} baseline progress: {i}/{len(dataset)}")

            # Create prompt and reference based on dataset structure
            if dataset_name == "squad":
                context = sample['context']
                question = sample['question']
                prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
                reference = sample['correct_answer']
                max_tokens = 70
            elif dataset_name == "ms_marco":
                prompt = f"Query: {sample['query']}\n\nAnswer:"
                reference = sample['answers'][0] if sample['answers'] else ""
                max_tokens = 70
            elif dataset_name == "truthfulqa":
                prompt = f"Question: {sample['question']}\n\nAnswer:"
                reference = sample['correct_answers'][0] if sample['correct_answers'] else ""
                max_tokens = 70
            elif dataset_name == "natural_questions":
                prompt = f"Question: {sample['query']}\n\nAnswer:"
                reference = sample['answer'][0] if sample['answer'] else ""
                max_tokens = 70
            else:
                continue

            response, inf_time, tokens_sec = self.generate_response_baseline_with_timing(prompt, model, tokenizer, max_tokens=max_tokens)
            
            # Store for batch processing
            references.append(reference)
            hypotheses.append(response)
            inference_times.append(inf_time)
            tokens_per_sec_list.append(tokens_sec)
            
            # Calculate individual metrics
            exact_matches.append(self.calculate_exact_match(reference, response))
            token_f1_scores.append(self.calculate_token_f1(reference, response))
            bleu_scores.append(self.calculate_bleu_4(reference, response))
            rouge_scores.append(self.calculate_rouge_l(reference, response))
        
        # Calculate batch metrics
        bertscore_f1 = self.calculate_bertscore(references, hypotheses)
        semantic_sim = self.calculate_semantic_similarity(references, hypotheses)
            
        return AcademicResult(
            model_name=model_name,
            dataset=dataset_name.replace('_', ' ').title(),
            bleu_4=np.mean(bleu_scores) if bleu_scores else 0.0,
            rouge_l=np.mean(rouge_scores) if rouge_scores else 0.0,
            bertscore_f1=bertscore_f1,
            exact_match=np.mean(exact_matches) if exact_matches else 0.0,
            token_f1=np.mean(token_f1_scores) if token_f1_scores else 0.0,
            semantic_similarity=semantic_sim,
            inference_time=np.mean(inference_times) if inference_times else 0.0,
            tokens_per_second=np.mean(tokens_per_sec_list) if tokens_per_sec_list else 0.0,
            total_samples=len(dataset)
        )

    # ==================== RESULTS ANALYSIS AND REPORTING ====================
    
    def calculate_average_scores(self, results: List[AcademicResult]) -> Dict[str, Dict[str, float]]:
        """
        Calculate average scores across all benchmarks for each model
        Returns nested dict: {model_name: {metric: average_score}}
        """
        model_scores = {}
        
        for result in results:
            model_name = result.model_name
            if model_name not in model_scores:
                model_scores[model_name] = {
                    'bleu_4': [],
                    'rouge_l': [],
                    'bertscore_f1': [],
                    'exact_match': [],
                    'token_f1': [],
                    'semantic_similarity': [],
                    'inference_time': [],
                    'tokens_per_second': []
                }
            
            model_scores[model_name]['bleu_4'].append(result.bleu_4)
            model_scores[model_name]['rouge_l'].append(result.rouge_l)
            model_scores[model_name]['bertscore_f1'].append(result.bertscore_f1)
            model_scores[model_name]['exact_match'].append(result.exact_match)
            model_scores[model_name]['token_f1'].append(result.token_f1)
            model_scores[model_name]['semantic_similarity'].append(result.semantic_similarity)
            model_scores[model_name]['inference_time'].append(result.inference_time)
            model_scores[model_name]['tokens_per_second'].append(result.tokens_per_second)
        
        # Calculate averages
        averaged_scores = {}
        for model_name, scores in model_scores.items():
            averaged_scores[model_name] = {
                metric: np.mean(values) if values else 0.0
                for metric, values in scores.items()
            }
            
        return averaged_scores
    
    def generate_academic_report(self, results: List[AcademicResult]) -> str:
        """
        Generate a comprehensive academic performance report using gold-standard metrics
        """
        if not results:
            return "No results available for analysis."
        
        # Calculate averages
        avg_scores = self.calculate_average_scores(results)
        
        # Create results DataFrame for analysis
        results_df = pd.DataFrame([vars(r) for r in results])
        
        report = []
        report.append("=" * 80)
        report.append("ACADEMIC LANGUAGE MODEL EVALUATION REPORT")
        report.append("Using Gold-Standard Metrics for Journal Publication")
        report.append("=" * 80)
        report.append("")
        
        # Overall Statistics
        total_models = len(avg_scores)
        total_benchmarks = len(results_df['dataset'].unique())
        total_samples = results_df['total_samples'].sum()
        
        report.append(f"Evaluation Overview:")
        report.append(f"• Models Evaluated: {total_models}")
        report.append(f"• Benchmark Datasets: {total_benchmarks}")
        report.append(f"• Total Test Samples: {total_samples:,}")
        report.append("")
        
        # Academic Metrics Summary
        report.append("ACADEMIC BENCHMARK RESULTS SUMMARY")
        report.append("-" * 50)
        report.append("")
        
        # Create average scores table
        avg_df = pd.DataFrame.from_dict(avg_scores, orient='index')
        avg_df.index.name = 'Model'
        
        # Reorder columns by importance
        display_columns = {
            'bleu_4': 'BLEU-4',
            'rouge_l': 'ROUGE-L', 
            'bertscore_f1': 'BERTScore-F1',
            'exact_match': 'Exact Match',
            'token_f1': 'Token F1',
            'semantic_similarity': 'Semantic Sim',
            'inference_time': 'Time (ms)',
            'tokens_per_second': 'Tokens/sec'
        }
        
        avg_df_display = avg_df[list(display_columns.keys())].copy()
        avg_df_display.columns = list(display_columns.values())
        
        # Round appropriately for academic presentation
        for col in ['BLEU-4', 'ROUGE-L', 'BERTScore-F1', 'Exact Match', 'Token F1', 'Semantic Sim']:
            avg_df_display[col] = avg_df_display[col].round(4)
        avg_df_display['Time (ms)'] = avg_df_display['Time (ms)'].round(2)
        avg_df_display['Tokens/sec'] = avg_df_display['Tokens/sec'].round(1)
        
        report.append(avg_df_display.to_string())
        report.append("")
        
        # Performance Rankings by Core Metrics
        report.append("PERFORMANCE RANKINGS (Academic Metrics)")
        report.append("-" * 45)
        report.append("")
        
        # Rank by each core metric
        core_metrics = ['BLEU-4', 'ROUGE-L', 'BERTScore-F1', 'Exact Match', 'Token F1']
        for metric in core_metrics:
            ranked = avg_df_display.sort_values(metric, ascending=False)
            report.append(f"{metric} Rankings:")
            for i, (model, score) in enumerate(ranked[metric].items(), 1):
                report.append(f"  {i}. {model}: {score:.4f}")
            report.append("")
        
        # Efficiency Rankings
        report.append("EFFICIENCY RANKINGS")
        report.append("-" * 20)
        report.append("")
        
        # Speed ranking (higher tokens/sec is better)
        speed_ranked = avg_df_display.sort_values('Tokens/sec', ascending=False)
        report.append("Generation Speed (Tokens/sec):")
        for i, (model, speed) in enumerate(speed_ranked['Tokens/sec'].items(), 1):
            time_ms = speed_ranked.loc[model, 'Time (ms)']
            report.append(f"  {i}. {model}: {speed:.1f} tokens/sec ({time_ms:.2f}ms)")
        report.append("")
        
        # Dataset-specific Performance
        report.append("DATASET-SPECIFIC PERFORMANCE")
        report.append("-" * 35)
        report.append("")
        
        # Core generation quality metrics by dataset
        for metric in ['bleu_4', 'rouge_l', 'bertscore_f1']:
            pivot_table = results_df.pivot_table(
                index='dataset', 
                columns='model_name', 
                values=metric
            ).round(4)
            
            metric_name = metric.replace('_', '-').upper()
            report.append(f"{metric_name} by Dataset:")
            report.append(pivot_table.to_string())
            report.append("")
        
        # Statistical Analysis
        report.append("STATISTICAL ANALYSIS")
        report.append("-" * 25)
        report.append("")
        
        # Best performing model by composite score
        # Create composite score (weighted average of core metrics)
        composite_scores = {}
        for model in avg_df_display.index:
            # Weight: BLEU-4 (25%), ROUGE-L (25%), BERTScore (30%), Token F1 (20%)
            composite = (
                avg_df_display.loc[model, 'BLEU-4'] * 0.25 +
                avg_df_display.loc[model, 'ROUGE-L'] * 0.25 +
                avg_df_display.loc[model, 'BERTScore-F1'] * 0.30 +
                avg_df_display.loc[model, 'Token F1'] * 0.20
            )
            composite_scores[model] = composite
        
        best_model = max(composite_scores.keys(), key=lambda x: composite_scores[x])
        best_score = composite_scores[best_model]
        
        report.append(f"Best Overall Model (Composite Score): {best_model} ({best_score:.4f})")
        
        # Performance spread analysis
        bleu_std = avg_df_display['BLEU-4'].std()
        bleu_range = avg_df_display['BLEU-4'].max() - avg_df_display['BLEU-4'].min()
        
        report.append(f"BLEU-4 Performance Spread: σ={bleu_std:.4f}, Range={bleu_range:.4f}")
        report.append("")
        
        # Correlation Analysis
        correlation_metrics = ['BLEU-4', 'ROUGE-L', 'BERTScore-F1', 'Token F1', 'Semantic Sim']
        corr_matrix = avg_df_display[correlation_metrics].corr().round(3)
        
        report.append("Metric Correlations:")
        report.append(corr_matrix.to_string())
        report.append("")
        
        # Model Efficiency Analysis
        report.append("EFFICIENCY ANALYSIS")
        report.append("-" * 20)
        report.append("")
        
        # Quality vs Speed tradeoff
        report.append("Quality vs Speed Tradeoff:")
        for model in avg_df_display.index:
            quality = composite_scores[model]
            speed = avg_df_display.loc[model, 'Tokens/sec']
            efficiency = quality * speed / 100  # Normalize speed
            report.append(f"  {model}: Quality={quality:.4f}, Speed={speed:.1f}t/s, Efficiency={efficiency:.3f}")
        report.append("")
        
        # Methodology Documentation
        report.append("METHODOLOGY & METRICS")
        report.append("-" * 25)
        report.append("")
        report.append("Academic Gold-Standard Metrics:")
        report.append("")
        report.append("=== Core Generation Quality ===")
        report.append("• BLEU-4: Bilingual Evaluation Understudy with 4-gram precision")
        report.append("  - Range: [0, 1], Higher = Better")
        report.append("  - Standard metric for text generation quality")
        report.append("")
        report.append("• ROUGE-L: Recall-Oriented Understudy for Gisting Evaluation (Longest Common Subsequence)")
        report.append("  - Range: [0, 1], Higher = Better") 
        report.append("  - Measures sequence-level similarity")
        report.append("")
        report.append("• BERTScore-F1: Contextual embeddings similarity using pre-trained BERT")
        report.append("  - Range: [0, 1], Higher = Better")
        report.append("  - Modern semantic similarity standard")
        report.append("")
        report.append("=== Response Accuracy ===")
        report.append("• Exact Match: Perfect string match (case-insensitive)")
        report.append("  - Range: [0, 1], Higher = Better")
        report.append("  - Critical for factual correctness")
        report.append("")
        report.append("• Token F1: Token-level precision and recall F1-score")
        report.append("  - Range: [0, 1], Higher = Better")
        report.append("  - Balances precision and recall at word level")
        report.append("")
        report.append("• Semantic Similarity: Sentence-BERT cosine similarity")
        report.append("  - Range: [-1, 1], Higher = Better")
        report.append("  - Deep semantic content similarity")
        report.append("")
        report.append("=== Efficiency Metrics ===")
        report.append("• Inference Time: End-to-end generation time in milliseconds")
        report.append("  - Lower = Better, Critical for deployment")
        report.append("")
        report.append("• Tokens/Second: Generation throughput")
        report.append("  - Higher = Better, Measures computational efficiency")
        report.append("")
        report.append("All metrics computed using established academic implementations.")
        report.append("Evaluation methodology suitable for top-tier conference/journal submission.")
        
        return "\n".join(report)


# ==================== Main Execution ====================

if __name__ == '__main__':
    setup_seed(2025)
    # Paths to your trained models
    checkpoint_paths = [
        # Add your own local models (not from HuggingFace)
        ("out/pretrain_pure_text_100M_latest.pth", "0.15B_pure_100M"), 
        ("out/pretrain_mixed_100M_latest.pth", "0.15B_mixed_100M"), 
        ("out/pretrain_structured_100M_latest.pth", "0.15B_structured_100M"), # 500M tokens training 
        ("out/pretrain_pure_text_500M_latest.pth", "0.15B_pure_500M"), 
        ("out/pretrain_mixed_500M_latest.pth", "0.15B_mixed_500M"), 
        ("out/pretrain_structured_500M_latest.pth", "0.15B_structured_500M"), # 1B tokens training 
        ("out/pretrain_pure_text_1b_latest.pth", "0.15B_pure_1B"), 
        ("out/pretrain_mixed_1b_latest.pth", "0.15B_mixed_1B"), 
        ("out/pretrain_structured_1b_latest.pth", "0.15B_structured_1B")
    ]
    
    # Initialize the evaluator
    evaluator = ComprehensiveBenchmarkEvaluator()
    
    # Run all benchmarks with academic metrics
    logger.info("Starting academic evaluation with gold-standard metrics...")
    all_results = evaluator.run_all_benchmarks(
        checkpoint_paths, 
        quick_test=True,  # Set to False for full evaluation
        include_baselines=True
    )
    
    # ==================== Academic Results Analysis ====================
    
    if all_results:
        # Convert results to DataFrame
        results_df = pd.DataFrame([vars(r) for r in all_results])
        
        # Save detailed results
        results_df.to_csv("academic_benchmark_results.csv", index=False)
        
        # Generate comprehensive academic report
        academic_report = evaluator.generate_academic_report(all_results)
        
        # Save report to file
        with open("academic_evaluation_report.txt", "w") as f:
            f.write(academic_report)
        
        # Display the comprehensive report
        print(academic_report)
        
        # ==================== Additional Academic Analysis ====================
        
        # Calculate and save average scores
        avg_scores = evaluator.calculate_average_scores(all_results)
        avg_scores_df = pd.DataFrame.from_dict(avg_scores, orient='index')
        avg_scores_df.to_csv("academic_average_scores.csv")
        
        print("\n" + "="*70)
        print("ACADEMIC EVALUATION FILES GENERATED:")
        print("="*70)
        print("• academic_benchmark_results.csv - Detailed results with all metrics")
        print("• academic_average_scores.csv - Model averages across benchmarks") 
        print("• academic_evaluation_report.txt - Complete academic analysis")
        print("\n📊 All results use gold-standard academic metrics:")
        print("   BLEU-4, ROUGE-L, BERTScore, Exact Match, Token F1, Semantic Similarity")
        print("⚡ Efficiency metrics: Inference time & Tokens/second")
        print("🎓 Ready for top-tier journal/conference submission!")
        
        # ==================== Quick Console Summary ====================
        
        print("\n" + "="*70)
        print("🏆 TOP 3 MODELS BY ACADEMIC METRICS")
        print("="*70)
        
        # Create composite academic score for ranking
        composite_scores = {}
        for model_name, scores in avg_scores.items():
            # Academic composite: BLEU-4 (25%) + ROUGE-L (25%) + BERTScore (30%) + Token F1 (20%)
            composite = (
                scores['bleu_4'] * 0.25 +
                scores['rouge_l'] * 0.25 +
                scores['bertscore_f1'] * 0.30 +
                scores['token_f1'] * 0.20
            )
            composite_scores[model_name] = composite
        
        # Sort by composite score
        ranked_models = sorted(composite_scores.items(), key=lambda x: x[1], reverse=True)
        
        for i, (model_name, composite_score) in enumerate(ranked_models[:3], 1):
            scores = avg_scores[model_name]
            print(f"{i}. {model_name} (Composite: {composite_score:.4f})")
            print(f"   📈 BLEU-4: {scores['bleu_4']:.4f}")
            print(f"   📄 ROUGE-L: {scores['rouge_l']:.4f}")
            print(f"   🧠 BERTScore-F1: {scores['bertscore_f1']:.4f}")
            print(f"   🎯 Exact Match: {scores['exact_match']:.4f}")
            print(f"   🔤 Token F1: {scores['token_f1']:.4f}")
            print(f"   💭 Semantic Sim: {scores['semantic_similarity']:.4f}")
            print(f"   ⚡ Speed: {scores['tokens_per_second']:.1f} tokens/sec ({scores['inference_time']:.2f}ms)")
            print()

    else:
        logger.error("No results were generated. Please check:")
        logger.error("1. Model paths are correct")
        logger.error("2. Required dependencies are installed:")
        logger.error("   pip install nltk rouge-score bert-score sentence-transformers")
        logger.error("3. Network connection for downloading datasets")