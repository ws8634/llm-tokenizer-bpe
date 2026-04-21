from typing import List, Dict


class Codec:
    def __init__(self, 
                 vocab: Dict[int, str],
                 token_to_id: Dict[str, int],
                 unknown_token: str,
                 pad_token: str,
                 bos_token: str,
                 eos_token: str):
        self.vocab = vocab
        self.token_to_id = token_to_id
        self.unknown_token = unknown_token
        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token

    def encode(self, tokens: List[str]) -> List[int]:
        unknown_id = self.token_to_id.get(self.unknown_token, 0)
        return [self.token_to_id.get(token, unknown_id) for token in tokens]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        tokens = []
        special_tokens = [self.pad_token, self.unknown_token, self.bos_token, self.eos_token]
        
        for id in ids:
            token = self.vocab.get(id, self.unknown_token)
            if skip_special_tokens and token in special_tokens:
                continue
            tokens.append(token)
        
        return ''.join(tokens)

    def decode_to_tokens(self, ids: List[int], skip_special_tokens: bool = True) -> List[str]:
        tokens = []
        special_tokens = [self.pad_token, self.unknown_token, self.bos_token, self.eos_token]
        
        for id in ids:
            token = self.vocab.get(id, self.unknown_token)
            if skip_special_tokens and token in special_tokens:
                continue
            tokens.append(token)
        
        return tokens
