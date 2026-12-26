# Problem 3 (OPTIONAL): edit or extend this configuration.
# Keep block_size=128, vocab_size=512 and at most 5M parameters.
from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 7
    n_head: int = 8
    n_embd: int = 240
    dropout: float = 0.1
    # Positional encoding: "learned" (baseline wpe table) or "rope" (rotary, no parameters).
    pos_encoding: str = "rope"
    rope_base: float = 10000.0

    def __post_init__(self):
        if self.pos_encoding not in ("learned", "rope"):
            raise ValueError('pos_encoding must be "learned" or "rope".')
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head.")
        if self.pos_encoding == "rope" and (self.n_embd // self.n_head) % 2:
            raise ValueError("RoPE needs an even head size (n_embd / n_head).")
