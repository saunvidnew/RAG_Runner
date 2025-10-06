import logging
import re
from typing import List, Union, Optional
from difflib import SequenceMatcher
import numpy as np

logging.basicConfig(level=logging.INFO, filename="_accuracy.log", filemode="w")
logger = logging.getLogger(__name__)

class Accuracy_Checker:
    def __init__(self, similarity_threshold: float = 0.7):
        self.similarity_threshold = similarity_threshold

    def text_similarity(self, text1: str, text2: str) -> float:
        return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()

    def extract_key_phrases(self, text: str) -> List[str]:
        """Extract single words (>=4 chars) as key content tokens"""
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        return list(set(words))  # unique words only

    def hit_miss_score(self, source_text: str, reference_phrases: List[str]) -> tuple:
        """Return ratio, hit count, miss count"""
        if not reference_phrases:
            return 0.0, 0, 0

        src = source_text.lower()
        hits, misses = 0, 0
        for phrase in reference_phrases:
            phrase = phrase.lower().strip()
            if len(phrase) < 3:
                continue
            if (phrase in src or self.text_similarity(phrase, src) > self.similarity_threshold):
                hits += 1
            else:
                misses += 1

        total = hits + misses
        return (hits / total if total > 0 else 0.0, hits, misses)

    # ---------------- Fixed Retrieval Accuracy ----------------
    def evaluate_retrieval_score(self, retrieved_context: Union[str, dict], reference_answers: List[str]) -> float:
        """Check if retrieved context contains information from reference answers."""
        if isinstance(retrieved_context, dict):
            retrieved_text = " ".join(retrieved_context.get('documents', []))
        else:
            retrieved_text = str(retrieved_context)

        if not retrieved_text.strip() or not reference_answers:
            return 0.0

        # Extract key phrases from ALL reference answers and check against retrieval
        all_key_phrases = []
        for ref_answer in reference_answers:
            all_key_phrases.extend(self.extract_key_phrases(ref_answer))
        
        # Remove duplicates
        all_key_phrases = list(set(all_key_phrases))
        
        # Calculate coverage for each reference and take the best match
        best_coverage = 0.0
        total_hits, total_misses = 0, 0
        
        for ref_answer in reference_answers:
            key_phrases = self.extract_key_phrases(ref_answer)
            coverage, hits, misses = self.hit_miss_score(retrieved_text, key_phrases)
            
            if coverage > best_coverage:
                best_coverage = coverage
                total_hits, total_misses = hits, misses

        # Alternative: Calculate overall coverage across all references
        overall_coverage, overall_hits, overall_misses = self.hit_miss_score(retrieved_text, all_key_phrases)
        
        # Use the best coverage (more forgiving) or overall coverage (more strict)
        final_coverage = max(best_coverage, overall_coverage)
        final_hits = max(total_hits, overall_hits)
        final_misses = max(total_misses, overall_misses)

        # logger.info(f"\n[Retrieval] HIT={final_hits}, MISS={final_misses}, Coverage={final_coverage:.2f}")
        return final_coverage, final_hits, final_misses

    # ---------------- Generation Accuracy ----------------
    def evaluate_generation_score(
        self,
        generated_answer: str,
        reference_answer: List[str],
        bleu_score: Optional[float] = None,
        rouge_score: Optional[float] = None,
    ) -> float:
        """Check if generated answer matches reference (BLEU + ROUGE + coverage)."""
        reference_text = " ".join(reference_answer)
        if not reference_text.strip():
            return 0.0

        # Phrase coverage from reference → generated
        key_phrases = self.extract_key_phrases(reference_text)
        coverage, hits, misses = self.hit_miss_score(generated_answer, key_phrases)

        # If BLEU/ROUGE not provided, fallback to similarity/coverage
        bleu = bleu_score if bleu_score is not None else self.text_similarity(generated_answer, reference_text)
        rouge = rouge_score if rouge_score is not None else coverage

        # Weighted blend
        score = (0.5 * bleu) + (0.3 * rouge) + (0.2 * coverage)

        logger.info(
            f"[Generation] HIT={hits}, MISS={misses}, Coverage={coverage:.2f}, "
            f"BLEU={bleu:.2f}, ROUGE={rouge:.2f}, Final={score:.2f}"
        )
        return score, coverage, hits, misses

    # ---------------- Main Wrapper ----------------
    async def check_accuracy(
        self,
        reference_text: List[str],
        retrieved_text: Union[str, dict],
        generated_answer: str,
        bleu_score: Optional[float] = None,
        rouge_score: Optional[float] = None,
    ) -> dict:
        """Perform full accuracy assessment."""

        # FIXED: Retrieval accuracy now compares retrieved_text with reference_text
        retrieval_score, retrieval_hits, retrieval_misses = self.evaluate_retrieval_score(retrieved_text, reference_text)
        
        generation_score, generation_coverage, generation_hits, generation_misses = self.evaluate_generation_score(
            generated_answer, reference_text, bleu_score, rouge_score
        )

        overall_score = (retrieval_score * 0.4) + (generation_score * 0.6)

        if overall_score >= 0.8:
            status = "EXCELLENT"
        elif overall_score >= 0.6:
            status = "GOOD"
        elif overall_score >= 0.4:
            status = "FAIR"
        elif overall_score >= 0.2:
            status = "POOR"
        else:
            status = "FAIL"

        return {
            "retrieval_hits": retrieval_hits,
            "retrieval_misses": retrieval_misses,
            "retrieval_coverage": retrieval_score,
            "retrieval_accuracy": round(retrieval_score * 100, 2),

            "generation_score": generation_score,
            "generation_coverage": generation_coverage,
            "generation_hits": generation_hits,
            "generation_misses": generation_misses,
            "generation_accuracy": round(generation_score * 100, 2),

            "overall_accuracy": round(overall_score * 100, 2),
            "status": status,
        }

    def calculate_average_metrics(self, results_list: List[dict]) -> dict:
        """Compute averages across multiple samples"""
        if not results_list:
            return {}

        avg_retrieval = np.mean([r["retrieval_accuracy"] for r in results_list])
        avg_generation = np.mean([r["generation_accuracy"] for r in results_list])
        avg_overall = np.mean([r["overall_accuracy"] for r in results_list])

        return {
            "average_retrieval_accuracy": round(avg_retrieval, 2),
            "average_generation_accuracy": round(avg_generation, 2),
            "average_overall_accuracy": round(avg_overall, 2),
            "total_samples": len(results_list),
        }