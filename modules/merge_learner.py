from collections import Counter
from typing import List, Dict, Tuple


class MergeLearner:
    def __init__(self):
        pass

    def get_pair_counts(self, word_freqs: Dict[Tuple[str, ...], int]) -> Counter:
        pair_counts = Counter()
        for symbols, freq in word_freqs.items():
            if len(symbols) < 2:
                continue
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pair_counts[pair] += freq
        return pair_counts

    def merge_pair(self, word_freqs: Dict[Tuple[str, ...], int], pair: Tuple[str, str]) -> Dict[Tuple[str, ...], int]:
        new_word_freqs = {}
        for symbols, freq in word_freqs.items():
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
                    new_symbols.append(pair[0] + pair[1])
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            new_word_freqs[tuple(new_symbols)] = freq
        return new_word_freqs

    def learn_merges(self, 
                     byte_word_freqs: Dict[Tuple[str, ...], int], 
                     num_merges: int, 
                     verbose: bool = False) -> Dict[Tuple[str, str], str]:
        merges = {}
        current_freqs = byte_word_freqs.copy()
        
        for i in range(num_merges):
            pair_counts = self.get_pair_counts(current_freqs)
            if not pair_counts:
                if verbose:
                    print(f"No more pairs to merge after {i} iterations")
                break
            
            best_pair = max(pair_counts.keys(), key=lambda p: pair_counts[p])
            merged_token = best_pair[0] + best_pair[1]
            
            merges[best_pair] = merged_token
            
            current_freqs = self.merge_pair(current_freqs, best_pair)
            
            if verbose and (i + 1) % 10 == 0:
                print(f"Merge {i + 1}: {best_pair} -> {merged_token} (count: {pair_counts[best_pair]})")
        
        return merges
