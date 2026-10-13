"""
PyTorch Sequence-to-Sequence (Seq2Seq) with Attention for Data-to-Text Generation
Designed for rapid, reliable local training on tabular telemetry data.
"""

import json
import random
from pathlib import Path
from typing import List, Tuple, Dict, Any

# Special tokens
PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"


class Vocabulary:
    def __init__(self):
        self.word2idx = {PAD_TOKEN: 0, SOS_TOKEN: 1, EOS_TOKEN: 2, UNK_TOKEN: 3}
        self.idx2word = {0: PAD_TOKEN, 1: SOS_TOKEN, 2: EOS_TOKEN, 3: UNK_TOKEN}
        self.count = 4

    def add_sentence(self, sentence: str):
        for word in sentence.strip().split():
            clean_word = word.lower()
            if clean_word not in self.word2idx:
                self.word2idx[clean_word] = self.count
                self.idx2word[self.count] = clean_word
                self.count += 1

    def encode(self, sentence: str) -> List[int]:
        return [self.word2idx.get(w.lower(), self.word2idx[UNK_TOKEN]) for w in sentence.strip().split()]

    def decode(self, indices: List[int]) -> str:
        words = []
        for idx in indices:
            if idx == self.word2idx[EOS_TOKEN]:
                break
            if idx not in (self.word2idx[PAD_TOKEN], self.word2idx[SOS_TOKEN]):
                words.append(self.idx2word.get(idx, UNK_TOKEN))
        return " ".join(words)

    def __len__(self):
        return self.count


def build_vocabularies(data: List[Dict[str, Any]]) -> Tuple[Vocabulary, Vocabulary]:
    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()

    for item in data:
        src_vocab.add_sentence(item["linearized_input"])
        for ref in item["references"]:
            tgt_vocab.add_sentence(ref["full_text"])

    return src_vocab, tgt_vocab
