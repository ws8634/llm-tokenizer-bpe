from typing import List, Dict, Tuple, Optional
from modules.word_freq_counter import WordFreqCounter
from modules.merge_learner import MergeLearner
from modules.tokenizer import Tokenizer
from modules.oov_handler import OOVHandler
from modules.codec import Codec
from modules.vocab_manager import VocabManager


class BPETokenizer:
    def __init__(self):
        self.word_freq_counter = WordFreqCounter()
        self.merge_learner = MergeLearner()
        
        self.unknown_token = "<UNK>"
        self.pad_token = "<PAD>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        
        self.vocab_manager = VocabManager(
            unknown_token=self.unknown_token,
            pad_token=self.pad_token,
            bos_token=self.bos_token,
            eos_token=self.eos_token
        )
        
        self._tokenizer: Optional[Tokenizer] = None
        self._oov_handler: Optional[OOVHandler] = None
        self._codec: Optional[Codec] = None

    def _init_components(self):
        self._tokenizer = Tokenizer(
            word_freq_counter=self.word_freq_counter,
            merges=self.vocab_manager.merges,
            token_to_id=self.vocab_manager.token_to_id,
            vocab=self.vocab_manager.vocab,
            unknown_token=self.unknown_token,
            bos_token=self.bos_token,
            eos_token=self.eos_token
        )
        
        self._oov_handler = OOVHandler(
            word_freq_counter=self.word_freq_counter,
            merges=self.vocab_manager.merges,
            token_to_id=self.vocab_manager.token_to_id,
            unknown_token=self.unknown_token
        )
        
        self._codec = Codec(
            vocab=self.vocab_manager.vocab,
            token_to_id=self.vocab_manager.token_to_id,
            unknown_token=self.unknown_token,
            pad_token=self.pad_token,
            bos_token=self.bos_token,
            eos_token=self.eos_token
        )

    def train(self, corpus: List[str], num_merges: int = 100, verbose: bool = False) -> None:
        self.vocab_manager.build_initial_vocab(corpus)
        
        word_freqs = self.word_freq_counter.count_word_freqs(corpus)
        byte_word_freqs = self.word_freq_counter.convert_to_byte_tuples(word_freqs)
        
        self.vocab_manager.merges = self.merge_learner.learn_merges(
            byte_word_freqs=byte_word_freqs,
            num_merges=num_merges,
            verbose=verbose
        )
        
        for pair, merged_token in self.vocab_manager.merges.items():
            if merged_token not in self.vocab_manager.token_to_id:
                self.vocab_manager.add_new_token(merged_token)
        
        self._init_components()

    def tokenize(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[str]:
        if self._tokenizer is None:
            self._init_components()
        
        if self._oov_handler is None:
            self._init_components()
        
        words = self.word_freq_counter.pre_tokenize(text)
        
        tokens = []
        for word in words:
            word_tokens = self._oov_handler.tokenize_word_with_oov(word)
            tokens.extend(word_tokens)
        
        if add_bos:
            tokens = [self.bos_token] + tokens
        if add_eos:
            tokens = tokens + [self.eos_token]
        
        return tokens

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        tokens = self.tokenize(text, add_bos, add_eos)
        
        if self._codec is None:
            self._init_components()
        
        return self._codec.encode(tokens)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        if self._codec is None:
            self._init_components()
        
        return self._codec.decode(ids, skip_special_tokens)

    def get_vocab_size(self) -> int:
        return self.vocab_manager.get_vocab_size()

    def save_vocab(self, filepath: str) -> None:
        self.vocab_manager.save_vocab(filepath)

    def load_vocab(self, filepath: str) -> None:
        self.vocab_manager.load_vocab(filepath)
        self._init_components()

    @property
    def vocab(self) -> Dict[int, str]:
        return self.vocab_manager.vocab

    @property
    def merges(self) -> Dict[Tuple[str, str], str]:
        return self.vocab_manager.merges

    @property
    def token_to_id(self) -> Dict[str, int]:
        return self.vocab_manager.token_to_id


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
