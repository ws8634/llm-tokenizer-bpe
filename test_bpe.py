import unittest
import tempfile
import os
from bpe_tokenizer import BPETokenizer


class TestBPETokenizer(unittest.TestCase):
    def setUp(self):
        self.corpus = [
            "机器学习是人工智能的一个分支",
            "深度学习是机器学习的一个子领域",
            "自然语言处理是人工智能的重要应用",
            "大语言模型在自然语言处理中表现出色",
            "GPT模型是大语言模型的代表",
        ]
        self.tokenizer = BPETokenizer()
        self.tokenizer.train(self.corpus, num_merges=30)

    def test_train_basic(self):
        self.assertGreater(self.tokenizer.get_vocab_size(), 0)
        self.assertGreater(len(self.tokenizer.merges), 0)

    def test_tokenize_basic(self):
        text = "机器学习"
        tokens = self.tokenizer.tokenize(text)
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)

    def test_encode_decode(self):
        text = "机器学习是人工智能"
        ids = self.tokenizer.encode(text)
        decoded = self.tokenizer.decode(ids)
        
        self.assertIsInstance(ids, list)
        self.assertGreater(len(ids), 0)
        self.assertIsInstance(decoded, str)

    def test_add_bos_eos(self):
        text = "测试"
        tokens_bos = self.tokenizer.tokenize(text, add_bos=True)
        self.assertEqual(tokens_bos[0], "<BOS>")
        
        tokens_eos = self.tokenizer.tokenize(text, add_eos=True)
        self.assertEqual(tokens_eos[-1], "<EOS>")
        
        tokens_both = self.tokenizer.tokenize(text, add_bos=True, add_eos=True)
        self.assertEqual(tokens_both[0], "<BOS>")
        self.assertEqual(tokens_both[-1], "<EOS>")

    def test_skip_special_tokens_decode(self):
        text = "测试"
        ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
        
        decoded_skip = self.tokenizer.decode(ids, skip_special_tokens=True)
        self.assertNotIn("<BOS>", decoded_skip)
        self.assertNotIn("<EOS>", decoded_skip)
        
        decoded_not_skip = self.tokenizer.decode(ids, skip_special_tokens=False)
        self.assertIn("<BOS>", decoded_not_skip)
        self.assertIn("<EOS>", decoded_not_skip)

    def test_oov_handling(self):
        rare_text = "量子计算很有趣"
        tokens = self.tokenizer.tokenize(rare_text)
        
        self.assertIsInstance(tokens, list)
        for token in tokens:
            if token == "<UNK>":
                pass
            elif token in ["<PAD>", "<BOS>", "<EOS>"]:
                pass
            else:
                self.assertIn(token, self.tokenizer.token_to_id)

    def test_save_load_vocab(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        self.tokenizer.save_vocab(temp_path)
        
        new_tokenizer = BPETokenizer()
        new_tokenizer.load_vocab(temp_path)
        
        self.assertEqual(self.tokenizer.get_vocab_size(), new_tokenizer.get_vocab_size())
        self.assertEqual(len(self.tokenizer.merges), len(new_tokenizer.merges))
        self.assertEqual(self.tokenizer.token_to_id, new_tokenizer.token_to_id)
        
        test_text = "机器学习"
        tokens_old = self.tokenizer.tokenize(test_text)
        tokens_new = new_tokenizer.tokenize(test_text)
        self.assertEqual(tokens_old, tokens_new)
        
        os.unlink(temp_path)

    def test_empty_text(self):
        empty_tokens = self.tokenizer.tokenize("")
        self.assertEqual(empty_tokens, [])
        
        empty_ids = self.tokenizer.encode("")
        self.assertEqual(empty_ids, [])
        
        empty_decoded = self.tokenizer.decode([])
        self.assertEqual(empty_decoded, "")

    def test_whitespace_handling(self):
        text_with_space = "机器学习 和 深度学习"
        tokens = self.tokenizer.tokenize(text_with_space)
        self.assertIsInstance(tokens, list)
        
        decoded = self.tokenizer.decode(self.tokenizer.encode(text_with_space))
        self.assertIn("机器学习", decoded)
        self.assertIn("深度学习", decoded)

    def test_mixed_case(self):
        text_upper = "MACHINE LEARNING"
        text_lower = "machine learning"
        
        tokens_upper = self.tokenizer.tokenize(text_upper)
        tokens_lower = self.tokenizer.tokenize(text_lower)
        
        self.assertEqual(tokens_upper, tokens_lower)


class TestModuleComponents(unittest.TestCase):
    def test_word_freq_counter(self):
        from modules.word_freq_counter import WordFreqCounter
        
        wfc = WordFreqCounter()
        
        corpus = ["hello world", "hello machine learning"]
        freqs = wfc.count_word_freqs(corpus)
        
        self.assertEqual(freqs["hello"], 2)
        self.assertEqual(freqs["world"], 1)
        self.assertEqual(freqs["machine"], 1)
        self.assertEqual(freqs["learning"], 1)

    def test_merge_learner(self):
        from modules.merge_learner import MergeLearner
        
        ml = MergeLearner()
        
        word_freqs = {
            ('机', '器', '学', '习'): 3,
            ('学', '习'): 2,
        }
        
        pair_counts = ml.get_pair_counts(word_freqs)
        self.assertIn(('学', '习'), pair_counts)
        
        new_freqs = ml.merge_pair(word_freqs, ('学', '习'))
        
        for symbols in new_freqs.keys():
            self.assertNotIn('学', [s for s in symbols if symbols[symbols.index(s) + 1] == '习'] if '学' in symbols else [])

    def test_codec(self):
        from modules.codec import Codec
        
        vocab = {0: "<PAD>", 1: "<UNK>", 2: "机", 3: "器"}
        token_to_id = {"<PAD>": 0, "<UNK>": 1, "机": 2, "器": 3}
        
        codec = Codec(
            vocab=vocab,
            token_to_id=token_to_id,
            unknown_token="<UNK>",
            pad_token="<PAD>",
            bos_token="<BOS>",
            eos_token="<EOS>"
        )
        
        tokens = ["机", "器"]
        ids = codec.encode(tokens)
        self.assertEqual(ids, [2, 3])
        
        decoded = codec.decode([2, 3])
        self.assertEqual(decoded, "机器")

    def test_vocab_manager(self):
        from modules.vocab_manager import VocabManager
        
        vm = VocabManager()
        
        corpus = ["机器学习"]
        vm.build_initial_vocab(corpus)
        
        self.assertIn("机", vm.token_to_id)
        self.assertIn("器", vm.token_to_id)
        self.assertIn("<PAD>", vm.token_to_id)
        self.assertIn("<UNK>", vm.token_to_id)
        
        new_id = vm.add_new_token("机器")
        self.assertEqual(new_id, len(vm.vocab) - 1)
        self.assertIn("机器", vm.token_to_id)


if __name__ == "__main__":
    unittest.main(verbosity=2)
