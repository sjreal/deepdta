"""Native PyTorch DeepDTAGen generation with official checkpoint compatibility."""

from __future__ import annotations

import math
import pickle
import re
from pathlib import Path
from typing import ClassVar

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from deepdta.deepdtagen import Encoder, FC, GatedCNN, global_max_pool
from deepdta.deepdtagen_data import encode_protein, smile_to_graph


class DeepDTAGenTokenizer:
    NUM_RESERVED_TOKENS = 32
    SPECIAL_TOKENS = ("<sos>", "<eos>", "<pad>", "<mask>", "<sep>", "<unk>")
    SPECIAL_TOKENS += tuple(f"<t_{i}>" for i in range(len(SPECIAL_TOKENS), 32))
    PATTERN = re.compile(r"\[[^\]]+\]|B[r]?|C[l]?|N|O|P|S|F|I|[bcnops]|@@|@|%\d{2}|.")

    @staticmethod
    def gen_vocabs(smiles_list):
        vocabs = set()
        for smiles in set(smiles_list):
            vocabs.update(re.findall(DeepDTAGenTokenizer.PATTERN, smiles))
        return vocabs

    def __init__(self, vocabs) -> None:
        special = list(self.SPECIAL_TOKENS)
        self.vocabs = special + sorted(set(vocabs) - set(special), key=lambda value: (len(value), value))
        self.i2s = {index: token for index, token in enumerate(self.vocabs)}
        self.s2i = {token: index for index, token in enumerate(self.vocabs)}

    def __len__(self) -> int:
        return len(self.vocabs)

    def parse(self, smiles: str):
        return [self.s2i.get(token, self.s2i["<unk>"]) for token in ("<sos>", *re.findall(self.PATTERN, smiles), "<eos>")]

    def get_text(self, predictions):
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.tolist()
        outputs = []
        for sequence in predictions:
            tokens = []
            for index in sequence:
                token = self.i2s[int(index)]
                if token in ("<eos>", "<pad>"):
                    break
                tokens.append(token)
            outputs.append("".join(tokens))
        return outputs


class _TokenizerUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "utils" and name == "Tokenizer":
            return DeepDTAGenTokenizer
        return super().find_class(module, name)


def load_tokenizer(path: str | Path) -> DeepDTAGenTokenizer:
    with Path(path).open("rb") as handle:
        tokenizer = _TokenizerUnpickler(handle).load()
    if not isinstance(tokenizer, DeepDTAGenTokenizer):
        raise TypeError(f"Unexpected tokenizer type: {type(tokenizer)}")
    return tokenizer


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 138) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, 1, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[: x.size(0)])


class DeepDTAGenGenerative(nn.Module):
    """Full multitask DeepDTAGen with native PyTorch Transformer modules."""

    _forward_devices: ClassVar[list[int]] = []

    def __init__(self, tokenizer: DeepDTAGenTokenizer, transformer_dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden_dim = 376
        self.max_len = 128
        self.node_feature = 94
        self.output_dim = 128
        self.ff_dim = 1024
        self.heads = 8
        self.layers = 8
        self.encoder_dropout = 0.2
        self.dropout = 0.3
        self.protein_f = 25
        self.filters = 32
        self.kernel = 8

        self.encoder = Encoder(drug_features=self.node_feature, dropout=self.encoder_dropout, final_dim=self.output_dim)
        self.cnn = GatedCNN(protein_features=self.protein_f, num_filters=self.filters, embed_dim=self.output_dim, final_dim=self.output_dim, kernel_size=self.kernel)
        self.fc = FC(output_dim=self.output_dim, n_output=1, dropout=self.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.heads,
            dim_feedforward=self.ff_dim,
            dropout=transformer_dropout,
            activation="relu",
            batch_first=False,
            norm_first=True,
        )
        self.dencoder = nn.TransformerEncoder(encoder_layer, num_layers=self.layers, norm=nn.LayerNorm(self.hidden_dim))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.hidden_dim,
            nhead=self.heads,
            dim_feedforward=self.ff_dim,
            dropout=transformer_dropout,
            activation="relu",
            batch_first=False,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=self.layers, norm=nn.LayerNorm(self.hidden_dim))
        self.pos_encoding = PositionalEncoding(self.hidden_dim, max_len=138)

        self.vocab_size = len(tokenizer)
        self.sos_value = tokenizer.s2i["<sos>"]
        self.eos_value = tokenizer.s2i["<eos>"]
        self.pad_value = tokenizer.s2i["<pad>"]
        self.unk_value = tokenizer.s2i["<unk>"]
        self.word_pred = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.PReLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.vocab_size),
        )
        nn.init.zeros_(self.word_pred[3].bias)
        self.word_embed = nn.Embedding(self.vocab_size, self.hidden_dim)
        self.zz_seg_encoding = nn.Parameter(torch.randn(self.hidden_dim))
        self.expand = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

    @staticmethod
    def _process_nodes(node_features: torch.Tensor, num_nodes: torch.Tensor, segment_encoding: torch.Tensor):
        sequences = pad_sequence(torch.split(node_features, num_nodes.tolist()), batch_first=False, padding_value=-999)
        padded = sequences.new_full((sequences.size(0), sequences.size(1), sequences.size(2)), -999)
        padded[: sequences.size(0)] = sequences
        mask = (padded[:, :, 0].transpose(0, 1) == -999).bool()
        return padded + segment_encoding, mask

    def _encode_graph(self, x, edge_index, batch, num_nodes, affinity, condition):
        x = self.encoder.Relu_activation(self.encoder.GraphConv1(x, edge_index))
        x = self.encoder.Relu_activation(self.encoder.GraphConv2(x, edge_index))
        pmvo_nodes = self.encoder.Relu_activation(self.encoder.GraphConv3(x, edge_index))
        sequence, mask = self._process_nodes(pmvo_nodes, num_nodes, self.encoder.pp_seg_encoding)
        mean = self.encoder.mean(sequence)
        logvar = self.encoder.var(sequence)
        mean = mean.float()
        logvar = logvar.float()
        z_log_var = -torch.abs(logvar)
        valid = (~mask).transpose(0, 1).unsqueeze(-1).to(mean.dtype)
        kl_loss = -0.5 * torch.sum((1 + z_log_var - mean.pow(2) - z_log_var.exp()) * valid) / 64
        epsilon = torch.randn_like(mean)
        amvo = mean + torch.exp(z_log_var / 2) * epsilon
        condition_embedding = self.encoder.cond(condition.reshape(-1, 96 * 107))
        amvo = amvo + condition_embedding + affinity.reshape(-1, 1)
        pmvo = self.encoder.Drug_FCs(global_max_pool(pmvo_nodes, batch))
        return sequence, amvo, mask, pmvo, kl_loss

    def _fuse(self, amvo, node_mask, node_sequence):
        zz = amvo + self.zz_seg_encoding
        full_mask = torch.cat((node_mask, zz.new_zeros(zz.size(1), zz.size(0))), dim=1)
        memory = torch.cat((node_sequence, zz), dim=0)
        memory = self.dencoder(memory, src_key_padding_mask=full_mask)
        return memory, full_mask

    def _language_model_stats(self, logits: torch.Tensor, target_seq: torch.Tensor):
        """Return token-loss sum/count with one consistent special-token policy."""
        shifted_logits = logits[:, :-1].contiguous()
        eos_logits = shifted_logits[:, :, self.eos_value].clone()
        shifted_logits[:, :, :32] = float("-inf")
        shifted_logits[:, :, self.eos_value] = eos_logits
        shifted_targets = target_seq[:, 1:].contiguous()
        valid_targets = (shifted_targets != self.pad_value) & (shifted_targets != self.unk_value)
        token_losses = nn.functional.cross_entropy(
            shifted_logits.reshape(-1, self.vocab_size),
            torch.where(valid_targets, shifted_targets, self.pad_value).reshape(-1),
            ignore_index=self.pad_value,
            reduction="none",
        ).view_as(shifted_targets)
        loss_sum = token_losses.sum()
        token_count = valid_targets.sum().to(token_losses.dtype).clamp_min(1)
        return loss_sum, token_count

    def forward(self, x, edge_index, batch, num_nodes, target, affinity, target_seq):
        if x.is_cuda:
            DeepDTAGenGenerative._forward_devices.append(torch.cuda.current_device())
        protein_vector, condition = self.cnn(target, return_condition=True)
        node_sequence, amvo, node_mask, pmvo, kl_loss = self._encode_graph(x, edge_index, batch, num_nodes, affinity, condition)
        memory, memory_mask = self._fuse(amvo, node_mask, node_sequence)
        length = target_seq.size(1)
        causal_mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=target_seq.device), diagonal=1)
        embedded = self.word_embed(target_seq).transpose(0, 1)
        embedded = embedded + self.pos_encoding.pe[: embedded.size(0)]
        decoded = self.decoder(embedded, memory, tgt_mask=causal_mask, memory_key_padding_mask=memory_mask).transpose(0, 1)
        logits = self.word_pred(decoded)
        lm_sum, lm_count = self._language_model_stats(logits, target_seq)
        prediction = self.fc(pmvo, protein_vector)
        kl_count = num_nodes.new_tensor(num_nodes.numel(), dtype=kl_loss.dtype)
        return prediction, logits, lm_sum, lm_count, kl_loss, kl_count

    def forward_unconditional(self, x, edge_index, batch, num_nodes, target_seq):
        """Graph-VAE reconstruction without protein or affinity conditioning."""
        if x.is_cuda:
            DeepDTAGenGenerative._forward_devices.append(torch.cuda.current_device())
        batch_size = target_seq.size(0)
        condition = x.new_zeros(batch_size, 96, 107)
        affinity = x.new_zeros(batch_size, 1)
        _, amvo, node_mask, _, kl_loss = self._encode_graph(x, edge_index, batch, num_nodes, affinity, condition)
        valid_elements = (~node_mask).sum() * self.hidden_dim
        kl_sum = kl_loss * 64.0
        kl_count = valid_elements.to(kl_sum.dtype).clamp_min(1)
        memory = self.dencoder(amvo + self.zz_seg_encoding)
        length = target_seq.size(1)
        causal_mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=target_seq.device), diagonal=1)
        embedded = self.word_embed(target_seq).transpose(0, 1)
        embedded = embedded + self.pos_encoding.pe[: embedded.size(0)]
        decoded = self.decoder(embedded, memory, tgt_mask=causal_mask).transpose(0, 1)
        logits = self.word_pred(decoded)
        lm_sum, lm_count = self._language_model_stats(logits, target_seq)
        return lm_sum, lm_count, kl_sum, kl_count

    def _decode(self, memory, memory_mask, random_sample: bool, max_len: int | None, device: torch.device, temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        batch_size = memory.size(1)
        max_len = min(max_len or self.max_len, self.max_len)
        tokens = torch.full((batch_size, max_len), self.pad_value, dtype=torch.long, device=device)
        tokens[:, 0] = self.sos_value
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        for position in range(1, max_len):
            prefix = tokens[:, :position]
            embedded = self.word_embed(prefix).transpose(0, 1)
            embedded = embedded + self.pos_encoding.pe[: embedded.size(0)]
            causal_mask = torch.triu(torch.ones(prefix.size(1), prefix.size(1), dtype=torch.bool, device=device), diagonal=1)
            decoded = self.decoder(embedded, memory, tgt_mask=causal_mask, memory_key_padding_mask=memory_mask)
            logits = self.word_pred(decoded[-1])
            reserved_logits = logits[:, :32].clone()
            logits[:, :32] = float("-inf")
            logits[:, self.eos_value] = reserved_logits[:, self.eos_value]
            if random_sample:
                sampling_logits = logits / temperature
                if top_k is not None:
                    if top_k < 1:
                        raise ValueError("top_k must be at least 1")
                    topk_values, _ = torch.topk(sampling_logits, min(top_k, sampling_logits.size(-1)), dim=-1)
                    cutoff = topk_values[:, -1:]
                    sampling_logits = sampling_logits.masked_fill(sampling_logits < cutoff, float("-inf"))
                if top_p is not None:
                    if not 0 < top_p <= 1:
                        raise ValueError("top_p must be in (0, 1]")
                    sorted_logits, sorted_indices = torch.sort(sampling_logits, descending=True, dim=-1)
                    cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    remove = cumulative > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    sampling_logits = torch.full_like(sampling_logits, float("-inf"))
                    sampling_logits.scatter_(1, sorted_indices, sorted_logits)
                next_token = torch.multinomial(torch.softmax(sampling_logits, dim=-1), 1).squeeze(1)
            else:
                next_token = torch.argmax(logits, dim=-1)
            next_token = torch.where(finished, torch.full_like(next_token, self.pad_value), next_token)
            tokens[:, position] = next_token
            finished |= next_token == self.eos_value
            if finished.all():
                break
        return tokens[:, 1:]

    @torch.no_grad()
    def predict_affinity(self, x, edge_index, batch, target):
        """Affinity-only forward pass without VAE sampling or SMILES decoding."""
        self.eval()
        drug_vector = self.encoder.forward_affinity(x, edge_index, batch)
        protein_vector = self.cnn(target)
        return self.fc(drug_vector, protein_vector)

    @torch.no_grad()
    def generate(self, x, edge_index, batch, num_nodes, target, affinity, random_sample: bool = False, max_len: int | None = None, temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None):
        self.eval()
        _, condition = self.cnn(target, return_condition=True)
        node_sequence, amvo, node_mask, _, _ = self._encode_graph(x, edge_index, batch, num_nodes, affinity, condition)
        memory, memory_mask = self._fuse(amvo, node_mask, node_sequence)
        return self._decode(memory, memory_mask, random_sample, max_len, x.device, temperature, top_k, top_p)

    @torch.no_grad()
    def generate_conditioned_latent(
        self,
        target: torch.Tensor,
        affinity: torch.Tensor,
        random_sample: bool = True,
        max_len: int | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        latent_weight: float = 1.0,
    ):
        """Generate from a seed/prior latent blend while retaining target/affinity conditioning."""
        if not 0 <= latent_weight <= 1:
            raise ValueError("latent_weight must be in [0, 1]")
        self.eval()
        _, condition = self.cnn(target, return_condition=True)
        condition_embedding = self.encoder.cond(condition.reshape(target.size(0), 96 * 107))
        random_latent = torch.randn(target.size(0), self.hidden_dim, device=target.device)
        latent = random_latent
        if seed_inputs is not None:
            x, edge_index, batch, num_nodes = seed_inputs
            _, seed_amvo, node_mask, _, _ = self._encode_graph(x, edge_index, batch, num_nodes, affinity, condition)
            valid = (~node_mask).transpose(0, 1).to(seed_amvo.dtype).unsqueeze(-1)
            seed_latent = (seed_amvo * valid).sum(dim=0) / valid.sum(dim=0).clamp_min(1.0)
            seed_latent = seed_latent - condition_embedding - affinity.reshape(-1, 1)
            latent = (1.0 - latent_weight) * seed_latent + latent_weight * random_latent
        amvo = latent.unsqueeze(0) + condition_embedding.unsqueeze(0) + affinity.reshape(1, -1, 1)
        memory = self.dencoder(amvo + self.zz_seg_encoding)
        memory_mask = torch.zeros(target.size(0), 1, dtype=torch.bool, device=target.device)
        return self._decode(memory, memory_mask, random_sample, max_len, target.device, temperature, top_k, top_p)

    @torch.no_grad()
    def generate_unconditional(self, num_samples: int, device: str | torch.device = "cpu", random_sample: bool = True, max_len: int | None = None, temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None):
        self.eval()
        latent = torch.randn(1, num_samples, self.hidden_dim, device=device)
        memory = self.dencoder(latent + self.zz_seg_encoding)
        memory_mask = torch.zeros(num_samples, 1, dtype=torch.bool, device=device)
        return self._decode(memory, memory_mask, random_sample, max_len, torch.device(device), temperature, top_k, top_p)

    @classmethod
    def from_official_checkpoint(cls, tokenizer: DeepDTAGenTokenizer, path: str | Path, device: str | torch.device = "cpu", transformer_dropout: float = 0.1) -> "DeepDTAGenGenerative":
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        model = cls(tokenizer, transformer_dropout=transformer_dropout)
        mapped = {key: value for key, value in state.items() if not key.startswith(("dencoder.", "decoder."))}
        mapped["dencoder.norm.weight"] = state["dencoder.layer_norm.weight"]
        mapped["dencoder.norm.bias"] = state["dencoder.layer_norm.bias"]
        mapped["decoder.norm.weight"] = state["decoder.layer_norm.weight"]
        mapped["decoder.norm.bias"] = state["decoder.layer_norm.bias"]
        for index in range(model.layers):
            for source, target in (("dencoder", "dencoder"), ("decoder", "decoder")):
                old = f"{source}.layer.{index}"
                new = f"{target}.layers.{index}"
                qkv_weight = torch.cat([state[f"{old}.self_attn.{name}_proj.weight"] for name in ("q", "k", "v")], dim=0)
                qkv_bias = torch.cat([state[f"{old}.self_attn.{name}_proj.bias"] for name in ("q", "k", "v")], dim=0)
                mapped[f"{new}.self_attn.in_proj_weight"] = qkv_weight
                mapped[f"{new}.self_attn.in_proj_bias"] = qkv_bias
                mapped[f"{new}.self_attn.out_proj.weight"] = state[f"{old}.self_attn.out_proj.weight"]
                mapped[f"{new}.self_attn.out_proj.bias"] = state[f"{old}.self_attn.out_proj.bias"]
                mapped[f"{new}.norm1.weight"] = state[f"{old}.self_attn_layer_norm.weight"]
                mapped[f"{new}.norm1.bias"] = state[f"{old}.self_attn_layer_norm.bias"]
                if source == "decoder":
                    cross_weight = torch.cat([state[f"{old}.encoder_attn.{name}_proj.weight"] for name in ("q", "k", "v")], dim=0)
                    cross_bias = torch.cat([state[f"{old}.encoder_attn.{name}_proj.bias"] for name in ("q", "k", "v")], dim=0)
                    mapped[f"{new}.multihead_attn.in_proj_weight"] = cross_weight
                    mapped[f"{new}.multihead_attn.in_proj_bias"] = cross_bias
                    mapped[f"{new}.multihead_attn.out_proj.weight"] = state[f"{old}.encoder_attn.out_proj.weight"]
                    mapped[f"{new}.multihead_attn.out_proj.bias"] = state[f"{old}.encoder_attn.out_proj.bias"]
                    mapped[f"{new}.norm2.weight"] = state[f"{old}.encoder_attn_layer_norm.weight"]
                    mapped[f"{new}.norm2.bias"] = state[f"{old}.encoder_attn_layer_norm.bias"]
                mapped[f"{new}.linear1.weight"] = state[f"{old}.fc1.weight"]
                mapped[f"{new}.linear1.bias"] = state[f"{old}.fc1.bias"]
                mapped[f"{new}.linear2.weight"] = state[f"{old}.fc2.weight"]
                mapped[f"{new}.linear2.bias"] = state[f"{old}.fc2.bias"]
                final_norm = "norm3" if source == "decoder" else "norm2"
                mapped[f"{new}.{final_norm}.weight"] = state[f"{old}.final_layer_norm.weight"]
                mapped[f"{new}.{final_norm}.bias"] = state[f"{old}.final_layer_norm.bias"]
        incompatible = model.load_state_dict(mapped, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"Checkpoint mapping mismatch: {incompatible}")
        return model.to(device)


def generate_from_seed(model, tokenizer, smiles: str, protein_sequence: str, affinity: float = 6.0, device: str | torch.device = "cpu", random_sample: bool = False, max_len: int | None = None):
    graph = smile_to_graph(smiles)
    target = encode_protein(protein_sequence).unsqueeze(0).to(device)
    x = graph.x.to(device)
    edge_index = graph.edge_index.to(device)
    batch = torch.zeros(graph.x.size(0), dtype=torch.long, device=device)
    num_nodes = torch.tensor([graph.x.size(0)], dtype=torch.long, device=device)
    condition = torch.tensor([affinity], dtype=torch.float32, device=device)
    tokens = model.generate(x, edge_index, batch, num_nodes, target, condition, random_sample=random_sample, max_len=max_len)
    return tokenizer.get_text(tokens)[0]
