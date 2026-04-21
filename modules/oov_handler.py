from typing import List, Dict, Tuple
from modules.word_freq_counter import WordFreqCounter


class OOVHandler:
    def __init__(self, 
                 word_freq_counter: WordFreqCounter,
                 merges: Dict[Tuple[str, str], str],
                 token_to_id: Dict[str, int],
                 unknown_token: str):
        self.word_freq_counter = word_freq_counter
        self.merges = merges
        self.token_to_id = token_to_id
        self.unknown_token = unknown_token

    def handle_unknown_symbols(self, symbols: List[str]) -> List[str]:
        result = []
        for symbol in symbols:
            if symbol in self.token_to_id:
                result.append(symbol)
            else:
                for char in symbol:
                    if char in self.token_to_id:
                        result.append(char)
                    else:
                        result.append(self.unknown_token)
        return result

    def tokenize_word_with_oov(self, word: str) -> List[str]:
        if not word:
            return []
        
        symbols = self.word_freq_counter.word_to_bytes(word)
        
        if len(symbols) == 1:
            if symbols[0] in self.token_to_id:
                return [symbols[0]]
            else:
                return [self.unknown_token]
        
        while len(symbols) > 1:
            pairs = []
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                if pair in self.merges:
                    pairs.append((pair, i))
            
            if not pairs:
                break
            
            best_pair = min(pairs, key=lambda x: list(self.merges.keys()).index(x[0]))
            
            pair, idx = best_pair
            merged = self.merges[pair]
            symbols = symbols[:idx] + [merged] + symbols[idx + 2:]
        
        return self.handle_unknown_symbols(symbols)

    def count_unknown_tokens(self, tokens: List[str]) -> int:
        return tokens.count(self.unknown_token)
