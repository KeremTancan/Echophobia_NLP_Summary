"""
Vocabulary and Turkish-NFC Tokenization for PyTorch Seq2Seq+Attention Model.
Strictly built from the training split only (Course Week 2 Slide 52: preventing data leakage).
"""

from typing import List, Tuple, Dict, Any
from text_utils import tokenize_seq2seq, detokenize_seq2seq

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"


class Vocabulary:
    def __init__(self):
        self.word2idx: Dict[str, int] = {
            PAD_TOKEN: 0,
            SOS_TOKEN: 1,
            EOS_TOKEN: 2,
            UNK_TOKEN: 3,
        }
        self.idx2word: Dict[int, str] = {
            0: PAD_TOKEN,
            1: SOS_TOKEN,
            2: EOS_TOKEN,
            3: UNK_TOKEN,
        }
        self.count = 4

    def add_sentence(self, sentence: str) -> None:
        for tok in tokenize_seq2seq(sentence):
            if tok not in self.word2idx:
                self.word2idx[tok] = self.count
                self.idx2word[self.count] = tok
                self.count += 1

    def encode(self, sentence: str, add_sos_eos: bool = False) -> List[int]:
        ids = [self.word2idx.get(tok, self.word2idx[UNK_TOKEN]) for tok in tokenize_seq2seq(sentence)]
        if add_sos_eos:
            return [self.word2idx[SOS_TOKEN]] + ids + [self.word2idx[EOS_TOKEN]]
        return ids

    def decode(self, indices: List[int]) -> str:
        tokens = []
        for idx in indices:
            if idx == self.word2idx[EOS_TOKEN]:
                break
            if idx not in (self.word2idx[PAD_TOKEN], self.word2idx[SOS_TOKEN]):
                tokens.append(self.idx2word.get(idx, UNK_TOKEN))
        return detokenize_seq2seq(tokens)

    def to_dict(self) -> Dict[str, Any]:
        return {"word2idx": self.word2idx}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Vocabulary":
        vocab = cls()
        vocab.word2idx = {str(k): int(v) for k, v in data["word2idx"].items()}
        vocab.idx2word = {int(v): str(k) for k, v in vocab.word2idx.items()}
        vocab.count = len(vocab.word2idx)
        return vocab

    def __len__(self) -> int:
        return self.count


def build_vocabularies(train_data: List[Dict[str, Any]]) -> Tuple[Vocabulary, Vocabulary]:
    """Builds source and target vocabularies strictly from training records."""
    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()

    for item in train_data:
        src_vocab.add_sentence(item["linearized_input"])
        for ref in item["references"]:
            tgt_seq = ref.get("target_seq", f"BAŞLIK: {ref['title']} | ÖZET: {ref['summary']}")
            tgt_vocab.add_sentence(tgt_seq)

    return src_vocab, tgt_vocab
