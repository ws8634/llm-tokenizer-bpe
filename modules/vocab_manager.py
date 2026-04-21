import json
from typing import List, Dict, Tuple


class VocabManager:
    def __init__(self, 
                 unknown_token: str = "<UNK>",
                 pad_token: str = "<PAD>",
                 bos_token: str = "<BOS>",
                 eos_token: str = "<EOS>"):
        self.unknown_token = unknown_token
        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        
        self.vocab: Dict[int, str] = {}
        self.merges: Dict[Tuple[str, str], str] = {}
        self.token_to_id: Dict[str, int] = {}

    def build_initial_vocab(self, corpus: List[str]) -> None:
        special_tokens = [self.pad_token, self.unknown_token, self.bos_token, self.eos_token]
        
        all_chars = set()
        for text in corpus:
            for char in text.lower():
                all_chars.add(char)
        
        vocab_list = special_tokens + sorted(list(all_chars))
        
        self.vocab = {idx: token for idx, token in enumerate(vocab_list)}
        self.token_to_id = {token: idx for idx, token in enumerate(vocab_list)}

    def add_new_token(self, token: str) -> int:
        if token in self.token_to_id:
            return self.token_to_id[token]
        
        new_id = len(self.vocab)
        self.vocab[new_id] = token
        self.token_to_id[token] = new_id
        return new_id

    def add_merge(self, pair: Tuple[str, str], merged_token: str) -> None:
        self.merges[pair] = merged_token
        if merged_token not in self.token_to_id:
            self.add_new_token(merged_token)

    def get_vocab_size(self) -> int:
        return len(self.vocab)

    def save_vocab(self, filepath: str) -> None:
        data = {
            'vocab': self.vocab,
            'merges': {str(k): v for k, v in self.merges.items()},
            'token_to_id': self.token_to_id,
            'special_tokens': {
                'unknown_token': self.unknown_token,
                'pad_token': self.pad_token,
                'bos_token': self.bos_token,
                'eos_token': self.eos_token
            }
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_vocab(self, filepath: str) -> None:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.vocab = {int(k): v for k, v in data['vocab'].items()}
        self.merges = {tuple(eval(k)): v for k, v in data['merges'].items()}
        self.token_to_id = data['token_to_id']
        
        if 'special_tokens' in data:
            st = data['special_tokens']
            self.unknown_token = st.get('unknown_token', self.unknown_token)
            self.pad_token = st.get('pad_token', self.pad_token)
            self.bos_token = st.get('bos_token', self.bos_token)
            self.eos_token = st.get('eos_token', self.eos_token)

    def get_state(self) -> Dict:
        return {
            'vocab': self.vocab,
            'merges': self.merges,
            'token_to_id': self.token_to_id,
            'unknown_token': self.unknown_token,
            'pad_token': self.pad_token,
            'bos_token': self.bos_token,
            'eos_token': self.eos_token
        }

    def set_state(self, state: Dict) -> None:
        self.vocab = state['vocab']
        self.merges = state['merges']
        self.token_to_id = state['token_to_id']
        self.unknown_token = state.get('unknown_token', self.unknown_token)
        self.pad_token = state.get('pad_token', self.pad_token)
        self.bos_token = state.get('bos_token', self.bos_token)
        self.eos_token = state.get('eos_token', self.eos_token)
