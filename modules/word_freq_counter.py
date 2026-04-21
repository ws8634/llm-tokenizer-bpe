from collections import Counter
from typing import List, Dict, Tuple
import re


class WordFreqCounter:
    def __init__(self):
        pass

    def pre_tokenize(self, text: str) -> List[str]:
        text = text.lower()
        words = re.findall(r'\w+|[^\w\s]', text)
        words = [word for word in words if word.strip()]
        return words

    def word_to_bytes(self, word: str) -> List[str]:
        return list(word)

    def count_word_freqs(self, corpus: List[str]) -> Counter:
        word_freqs = Counter()
        for text in corpus:
            words = self.pre_tokenize(text)
            for word in words:
                word_freqs[word] += 1
        return word_freqs

    def convert_to_byte_tuples(self, word_freqs: Counter) -> Dict[Tuple[str, ...], int]:
        byte_word_freqs = {}
        for word, freq in word_freqs.items():
            byte_tuple = tuple(self.word_to_bytes(word))
            byte_word_freqs[byte_tuple] = freq
        return byte_word_freqs
