import types
import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import (
    StoppingCriteriaList,
    validate_stopping_criteria,
)
from transformers.generation.utils import (
    GreedySearchDecoderOnlyOutput,
    GreedySearchEncoderDecoderOutput,
    GreedySearchOutput,
    SampleDecoderOnlyOutput,
    SampleEncoderDecoderOutput,
    SampleOutput,
)
from transformers.utils import ModelOutput, logging

logger = logging.get_logger(__name__)


def plausibility_mask(logits: torch.FloatTensor, alpha: float) -> torch.BoolTensor:
    log_probs = logits.log_softmax(dim=-1)
    threshold = log_probs.max(-1, keepdim=True).values + np.log(alpha)
    return log_probs.ge(threshold)


def top_k_mask(logits: torch.FloatTensor, top_k: int) -> torch.BoolTensor:
    threshold = logits.topk(k=top_k, dim=-1, largest=True, sorted=True).values[:, -1:]
    return logits.ge(threshold)


def verify(
    self,
    input_ids: torch.LongTensor,
    attention_mask: torch.LongTensor,
    next_token_logits: torch.FloatTensor,
    verifier_kwargs: Dict[str, Any],
):
    if self.alpha is not None and self.alpha > 0:
        filtering_mask = plausibility_mask(next_token_logits, self.alpha)
    elif self.top_k is not None and self.top_k > 0:
        filtering_mask = top_k_mask(next_token_logits, self.top_k)
    else:
        filtering_mask = torch.ones_like(next_token_logits, dtype=torch.bool)

    verify_token_ids = filtering_mask[0, :].nonzero(as_tuple=False).view(1, -1)

    if verify_token_ids.shape[-1] == 1:
        scores = torch.ones_like(verify_token_ids, dtype=torch.float)
        outputs = None
    else:
        verify_inputs = self.prepare_inputs_for_verification(
            input_ids, attention_mask, verify_token_ids, **verifier_kwargs
        )
        outputs = self.verifier(**verify_inputs, return_dict=True)
        scores = outputs.logits[:, -verify_token_ids.shape[-1] :].to(next_token_logits.dtype)
        scores = torch.zeros_like(next_token_logits).scatter(-1, verify_token_ids, scores)

    next_token_logits = torch.where(
        filtering_mask,
        next_token_logits + self.beta * scores,
        torch.finfo(next_token_logits.dtype).min,
    )
    return next_token_logits, verify_token_ids, outputs


def prepare_inputs_for_verification(
    self, input_ids, attention_mask, verify_token_ids, past_key_values=None, **kwargs
):
    batch_size = input_ids.shape[0]
    verify_length = verify_token_ids.shape[-1]

    input_ids = torch.cat([input_ids, verify_token_ids], dim=-1)

    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    position_ids = torch.cat(
        [position_ids, attention_mask.sum(-1)[:, None].expand(-1, verify_length)],
        dim=-1,
    )

    verify_attention_mask = torch.cat(
        [
            attention_mask[:, None, :].expand(-1, verify_length, -1),
            torch.eye(verify_length, device=attention_mask.device)[None, :, :].expand(batch_size, -1, -1),
        ],
        dim=-1,
    )
    input_attention_mask = torch.cat(
        [
            attention_mask[:, None, :].expand(-1, attention_mask.shape[-1], -1),
            torch.ones(batch_size, attention_mask.shape[-1], verify_length, device=attention_mask.device),
        ],
        dim=-1,
    )
    attention_mask = torch.cat([input_attention_mask, verify_attention_mask], dim=1)

    if past_key_values is not None:
        past_length = past_key_values[0][0].shape[2]
        input_ids = input_ids[:, past_length:]
        attention_mask = attention_mask[:, past_length:]
        position_ids = position_ids[:, -input_ids.shape[1] :]

    return {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "past_key_values": past_key_values,
        "use_cache": kwargs.get("use_cache"),
        "attention_mask": attention_mask,
    }


def _update_model_kwargs_for_verification(
    self,
    outputs: ModelOutput,
    verify_token_ids: torch.LongTensor,
    next_tokens: torch.LongTensor,
    model_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    if outputs.past_key_values is not None:
        sequence_length = outputs.past_key_values[0][0].shape[2]
        input_length = sequence_length - verify_token_ids.shape[-1]
        selected_offset = verify_token_ids.eq(next_tokens[:, None]).long().argmax().view(1)
        token_index = torch.cat(
            [torch.arange(input_length, device=next_tokens.device), input_length + selected_offset],
            dim=-1,
        )
        model_kwargs["past_key_values"] = tuple(
            tuple(past_state.index_select(2, token_index) for past_state in layer_past)
            for layer_past in outputs.past_key_values
        )
    return model_kwargs


def _verified_decode(
    self,
    input_ids: torch.LongTensor,
    do_sample: bool,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    logits_warper: Optional[LogitsProcessorList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    streamer: Optional["BaseStreamer"] = None,
    **model_kwargs,
):
    logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
    stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
    if max_length is not None:
        warnings.warn(
            "`max_length` is deprecated in this function, use"
            " `stopping_criteria=StoppingCriteriaList([MaxLengthCriteria(max_length=max_length)])` instead.",
            UserWarning,
        )
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)
    logits_warper = logits_warper if logits_warper is not None else LogitsProcessorList()

    pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
    eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id
    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    eos_token_id_tensor = torch.tensor(eos_token_id, device=input_ids.device) if eos_token_id is not None else None

    output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
    output_attentions = (
        output_attentions if output_attentions is not None else self.generation_config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
    )
    return_dict_in_generate = (
        return_dict_in_generate
        if return_dict_in_generate is not None
        else self.generation_config.return_dict_in_generate
    )

    scores = () if (return_dict_in_generate and output_scores) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )

    verify_kwargs = {"past_key_values": None, "use_cache": model_kwargs.get("use_cache")}
    unfinished_sequences = torch.ones(input_ids.shape[0], dtype=torch.long, device=input_ids.device)
    model_kwargs = self._get_initial_cache_position(input_ids, model_kwargs)

    this_peer_finished = False
    while True:
        if synced_gpus:
            this_peer_finished_flag = torch.tensor(0.0 if this_peer_finished else 1.0, device=input_ids.device)
            dist.all_reduce(this_peer_finished_flag, op=dist.ReduceOp.SUM)
            if this_peer_finished_flag.item() == 0.0:
                break

        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)
        outputs = self(
            **model_inputs,
            return_dict=True,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        if synced_gpus and this_peer_finished:
            continue

        next_token_logits = outputs.logits[:, -1, :]
        next_token_logits, verify_token_ids, verify_outputs = self.verify(
            input_ids, model_inputs["attention_mask"], next_token_logits, verify_kwargs
        )

        next_token_scores = logits_processor(input_ids, next_token_logits)
        if do_sample:
            next_token_scores = logits_warper(input_ids, next_token_scores)

        if return_dict_in_generate:
            if output_scores:
                scores += (next_token_scores,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)
            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,)
                    if self.config.is_encoder_decoder
                    else (outputs.hidden_states,)
                )

        if do_sample:
            probs = nn.functional.softmax(next_token_scores, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(next_token_scores, dim=-1)

        if eos_token_id is not None:
            if pad_token_id is None:
                raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())

        model_kwargs = self._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=self.config.is_encoder_decoder
        )
        if verify_outputs is not None:
            verify_kwargs = self._update_model_kwargs_for_verification(
                verify_outputs, verify_token_ids, next_tokens, verify_kwargs
            )

        if eos_token_id_tensor is not None:
            unfinished_sequences = unfinished_sequences.mul(
                next_tokens.tile(eos_token_id_tensor.shape[0], 1).ne(eos_token_id_tensor.unsqueeze(1)).prod(dim=0)
            )
            if unfinished_sequences.max() == 0:
                this_peer_finished = True

        if stopping_criteria(input_ids, scores):
            this_peer_finished = True

        if this_peer_finished and not synced_gpus:
            break

    if streamer is not None:
        streamer.end()

    if not return_dict_in_generate:
        return input_ids

    if do_sample:
        enc_cls, dec_cls = SampleEncoderDecoderOutput, SampleDecoderOnlyOutput
    else:
        enc_cls, dec_cls = GreedySearchEncoderDecoderOutput, GreedySearchDecoderOnlyOutput

    if self.config.is_encoder_decoder:
        return enc_cls(
            sequences=input_ids,
            scores=scores,
            encoder_attentions=encoder_attentions,
            encoder_hidden_states=encoder_hidden_states,
            decoder_attentions=decoder_attentions,
            cross_attentions=cross_attentions,
            decoder_hidden_states=decoder_hidden_states,
            past_key_values=model_kwargs.get("past_key_values"),
        )
    return dec_cls(
        sequences=input_ids,
        scores=scores,
        attentions=decoder_attentions,
        hidden_states=decoder_hidden_states,
        past_key_values=model_kwargs.get("past_key_values"),
    )


def greedy_search(
    self,
    input_ids: torch.LongTensor,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    streamer: Optional["BaseStreamer"] = None,
    **model_kwargs,
) -> Union[GreedySearchOutput, torch.LongTensor]:
    return _verified_decode(
        self,
        input_ids=input_ids,
        do_sample=False,
        logits_processor=logits_processor,
        stopping_criteria=stopping_criteria,
        max_length=max_length,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        output_scores=output_scores,
        return_dict_in_generate=return_dict_in_generate,
        synced_gpus=synced_gpus,
        streamer=streamer,
        **model_kwargs,
    )


def sample(
    self,
    input_ids: torch.LongTensor,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    logits_warper: Optional[LogitsProcessorList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    streamer: Optional["BaseStreamer"] = None,
    **model_kwargs,
) -> Union[SampleOutput, torch.LongTensor]:
    return _verified_decode(
        self,
        input_ids=input_ids,
        do_sample=True,
        logits_processor=logits_processor,
        stopping_criteria=stopping_criteria,
        logits_warper=logits_warper,
        max_length=max_length,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        output_scores=output_scores,
        return_dict_in_generate=return_dict_in_generate,
        synced_gpus=synced_gpus,
        streamer=streamer,
        **model_kwargs,
    )


class LLM2(nn.Module):
    def __init__(self, model, verifier, top_k, alpha, beta):
        super().__init__()
        self.model = model
        self.verifier = verifier
        self.generation_config = model.generation_config

        setattr(self.model, "verifier", verifier)
        setattr(self.model, "top_k", top_k)
        setattr(self.model, "alpha", alpha)
        setattr(self.model, "beta", beta)

        self.model.verify = types.MethodType(verify, model)
        self.model.prepare_inputs_for_verification = types.MethodType(prepare_inputs_for_verification, model)
        self.model._update_model_kwargs_for_verification = types.MethodType(
            _update_model_kwargs_for_verification, model
        )
        self.model.greedy_search = types.MethodType(greedy_search, model)
        self.model.sample = types.MethodType(sample, model)
        self.model._greedy_search = types.MethodType(greedy_search, model)
        self._bind_decode_method(bool(getattr(self.generation_config, "do_sample", False)))

    def _bind_decode_method(self, do_sample: bool):
        if do_sample:
            self.model._sample = types.MethodType(sample, self.model)
            logger.info("Using sample generation")
        else:
            self.model._sample = types.MethodType(greedy_search, self.model)
            logger.info("Using greedy search generation")

    def forward(self, **kwargs):
        return self.model(**kwargs)

    @torch.no_grad()
    def generate(self, **kwargs):
        gen_config = kwargs.get("generation_config", self.generation_config)
        do_sample = kwargs.get("do_sample", getattr(gen_config, "do_sample", False))
        self._bind_decode_method(bool(do_sample))
        return self.model.generate(**kwargs)
