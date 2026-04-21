from collections import Counter
from typing import List, Dict, Tuple, Optional
import re


class BPETokenizer:
    def __init__(self):
        self.vocab: Dict[int, str] = {}
        self.merges: Dict[Tuple[str, str], str] = {}
        self.token_to_id: Dict[str, int] = {}
        self.unknown_token = "<UNK>"
        self.pad_token = "<PAD>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def _pre_tokenize(self, text: str) -> List[str]:
        text = text.lower()
        words = re.findall(r'\w+|[^\w\s]', text)
        words = [word for word in words if word.strip()]
        return words

    def _word_to_bytes(self, word: str) -> List[str]:
        return list(word)

    def _get_pair_counts(self, word_freqs: Dict[Tuple[str, ...], int]) -> Counter:
        pair_counts = Counter()
        for symbols, freq in word_freqs.items():
            if len(symbols) < 2:
                continue
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pair_counts[pair] += freq
        return pair_counts

    def _merge_pair(self, word_freqs: Dict[Tuple[str, ...], int], pair: Tuple[str, str]) -> Dict[Tuple[str, ...], int]:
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

    def _build_initial_vocab(self, corpus: List[str]) -> None:
        special_tokens = [self.pad_token, self.unknown_token, self.bos_token, self.eos_token]
        
        all_chars = set()
        for text in corpus:
            for char in text.lower():
                all_chars.add(char)
        
        vocab_list = special_tokens + sorted(list(all_chars))
        
        self.vocab = {idx: token for idx, token in enumerate(vocab_list)}
        self.token_to_id = {token: idx for idx, token in enumerate(vocab_list)}

    def train(self, corpus: List[str], num_merges: int = 100, verbose: bool = False) -> None:
        self._build_initial_vocab(corpus)
        
        word_freqs = Counter()
        for text in corpus:
            words = self._pre_tokenize(text)
            for word in words:
                word_freqs[word] += 1
        
        byte_word_freqs = {}
        for word, freq in word_freqs.items():
            byte_tuple = tuple(self._word_to_bytes(word))
            byte_word_freqs[byte_tuple] = freq
        
        self.merges = {}
        
        for i in range(num_merges):
            pair_counts = self._get_pair_counts(byte_word_freqs)
            if not pair_counts:
                if verbose:
                    print(f"No more pairs to merge after {i} iterations")
                break
            
            best_pair = max(pair_counts.keys(), key=lambda p: pair_counts[p])
            merged_token = best_pair[0] + best_pair[1]
            
            self.merges[best_pair] = merged_token
            
            if merged_token not in self.token_to_id:
                new_id = len(self.vocab)
                self.vocab[new_id] = merged_token
                self.token_to_id[merged_token] = new_id
            
            byte_word_freqs = self._merge_pair(byte_word_freqs, best_pair)
            
            if verbose and (i + 1) % 10 == 0:
                print(f"Merge {i + 1}: {best_pair} -> {merged_token} (count: {pair_counts[best_pair]})")

    def _tokenize_word(self, word: str) -> List[str]:
        if not word:
            return []
        
        symbols = self._word_to_bytes(word)
        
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
        words = self._pre_tokenize(text)
        
        tokens = []
        for word in words:
            tokens.extend(self._tokenize_word(word))
        
        if add_bos:
            tokens = [self.bos_token] + tokens
        if add_eos:
            tokens = tokens + [self.eos_token]
        
        return tokens

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        tokens = self.tokenize(text, add_bos, add_eos)
        return [self.token_to_id.get(token, self.token_to_id[self.unknown_token]) for token in tokens]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        tokens = []
        for id in ids:
            token = self.vocab.get(id, self.unknown_token)
            if skip_special_tokens and token in [self.pad_token, self.unknown_token, self.bos_token, self.eos_token]:
                continue
            tokens.append(token)
        return ''.join(tokens)

    def get_vocab_size(self) -> int:
        return len(self.vocab)

    def save_vocab(self, filepath: str) -> None:
        import json
        data = {
            'vocab': self.vocab,
            'merges': {str(k): v for k, v in self.merges.items()},
            'token_to_id': self.token_to_id
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_vocab(self, filepath: str) -> None:
        import json
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.vocab = {int(k): v for k, v in data['vocab'].items()}
        self.merges = {tuple(eval(k)): v for k, v in data['merges'].items()}
        self.token_to_id = data['token_to_id']


def train_example():
    corpus = [
        "机器学习是人工智能的一个分支",
        "深度学习是机器学习的一个子领域",
        "自然语言处理是人工智能的重要应用",
        "大语言模型在自然语言处理中表现出色",
        "GPT模型是大语言模型的代表",
        "BERT模型在自然语言理解任务中很有效",
        "Transformer架构改变了自然语言处理的格局",
        "注意力机制是Transformer的核心组件",
        "神经网络是机器学习的基础",
        "深度学习使用多层神经网络进行特征学习",
        "计算机视觉是人工智能的另一个重要领域",
        "图像识别是计算机视觉的核心任务",
        "语音识别让机器能够理解人类语言",
        "强化学习通过奖励机制训练智能体",
        "生成式AI能够创建新的内容",
        "扩散模型在图像生成方面效果显著",
        "AI安全是人工智能发展的重要议题",
        "模型压缩技术让大模型能够在边缘设备运行",
        "知识图谱用于表示结构化知识",
        "推荐系统是机器学习的重要应用场景"
    ]
    
    tokenizer = BPETokenizer()
    
    print("开始训练 BPE 词元分析器...")
    print(f"训练语料包含 {len(corpus)} 个句子")
    print("-" * 50)
    
    tokenizer.train(corpus, num_merges=50, verbose=True)
    
    print("-" * 50)
    print(f"训练完成! 词汇表大小: {tokenizer.get_vocab_size()}")
    print(f"学习到的合并规则数量: {len(tokenizer.merges)}")
    
    return tokenizer


def inference_example(tokenizer: BPETokenizer):
    test_texts = [
        "机器学习和深度学习",
        "自然语言处理很有趣",
        "Transformer模型很好用",
        "这是一个未见过的词: 量子计算",
        "GPT-4是最新的大语言模型",
    ]
    
    print("\n" + "=" * 60)
    print("词元分析测试")
    print("=" * 60)
    
    for text in test_texts:
        print(f"\n原文: {text}")
        
        tokens = tokenizer.tokenize(text)
        print(f"词元: {tokens}")
        
        ids = tokenizer.encode(text)
        print(f"ID: {ids}")
        
        decoded = tokenizer.decode(ids)
        print(f"解码: {decoded}")
        
        print("-" * 40)


def oov_handling_example(tokenizer: BPETokenizer):
    print("\n" + "=" * 60)
    print("未登录词 (OOV) 处理测试")
    print("=" * 60)
    
    oov_texts = [
        "量子计算是未来的技术",
        "元宇宙概念很热门",
        "这是一个测试: 𰻞𰻞面",
        "区块链技术改变了金融",
    ]
    
    for text in oov_texts:
        print(f"\n原文: {text}")
        
        tokens = tokenizer.tokenize(text)
        print(f"词元: {tokens}")
        
        ids = tokenizer.encode(text)
        print(f"ID: {ids}")
        
        decoded = tokenizer.decode(ids)
        print(f"解码: {decoded}")
        
        unk_count = tokens.count(tokenizer.unknown_token)
        if unk_count > 0:
            print(f"包含 {unk_count} 个未登录词元")
        
        print("-" * 40)


if __name__ == "__main__":
    tokenizer = train_example()
    inference_example(tokenizer)
    oov_handling_example(tokenizer)
