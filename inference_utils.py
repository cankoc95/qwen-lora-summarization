import torch
import functools

from dataset import SamSumDataset

HF_SYSTEM_MARKER = "system"
HF_USER_MARKER = "user"
HF_ASSISTANT_MARKER = "assistant"

def handle_eval_mode(func):
    """Run inference in eval mode and restore the caller's mode, even on failure."""
    @functools.wraps(func)
    def wrapper(model, *args, **kwargs):
        was_training = model.training
        try:
            model.eval()
            return func(model, *args, **kwargs)
        finally:
            model.train(was_training)

    return wrapper

@handle_eval_mode
@torch.no_grad()
def chat(model, tokenizer, text, device, max_new_tokens=1024, temperature=0.2, top_p=0.9):
    """
    Chat with a model given a user text.
    """
    messages = [
        {"role": HF_SYSTEM_MARKER, "content": ""},
        {"role": HF_USER_MARKER, "content": f"You're a helpful assistant\n\n{text}"},
    ]
    # Format the text into qwen format with <im_start> tokens etc. 
    # Make sure to add generation prompt (assistant token) at the end of the messages.
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([input_text], return_tensors="pt").to(device)
    generated_ids = model.generate(model_inputs.input_ids, 
                                   max_new_tokens=max_new_tokens, 
                                   do_sample=(temperature > 0), 
                                   temperature=temperature, 
                                   top_p=top_p, 
                                   pad_token_id=tokenizer.eos_token_id
                                   )
    # Grab the assistant answer
    # We skip the input tokens so we only see the newly generated summary
    generated_ids = [
        output_ids[len(input_ids):] 
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    out_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return out_text

@handle_eval_mode
@torch.no_grad()
def summarize(model, tokenizer, text, device, max_new_tokens=100):
    """Summarize text using the same prompt as the training examples."""
    messages, _ = SamSumDataset.get_example(human=text)
    # End at the assistant header, just before the first supervised token.
    model_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(device)
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    # Qwen returns the prompt followed by the newly generated summary.
    prompt_len = model_inputs["input_ids"].shape[1]
    return tokenizer.decode(generated_ids[0, prompt_len:], skip_special_tokens=True)
