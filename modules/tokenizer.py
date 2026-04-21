from typing import List, Dict, Tuple
from modules.word_freq_counter import WordFreqCounter


class Tokenizer:
    def __init__(self, 
                 word_freq_counter: WordFreqCounter,
                 merges: Dict[Tuple[str, str], str],
                 token_to_id: Dict[str, int],
                 vocab: Dict[int, str],
                 unknown_token: str,
                 bos_token: str,
                 eos_token: str):
        self.word_freq_counter = word_freq_counter
        self.merges = merges
        self.token_to_id = token_to_id
        self.vocab = vocab
        self.unknown_token = unknown_token
        self.bos_token = bos_token
        self.eos_token = eos_token

    def tokenize_word(self, word: str) -> List[str]:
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

    def tokenize(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[str]:
        words = self.word_freq_counter.pre_tokenize(text)
        
        tokens = []
        for word in words:
            tokens.extend(self.tokenize_word(word))
        
        if add_bos:
            tokens = [self.bos_token] + tokens
        if add_eos:
            tokens = tokens + [self.eos_token]
        
        return tokens
