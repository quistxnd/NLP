import argparse
import logging
import re

import torch
from huggingface_hub.utils import disable_progress_bars
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as transformers_logging


MODEL_NAME = "ai-forever/rugpt3small_based_on_gpt2"
THOUGHT_FORMS = {"мысль", "мысли", "мыслью", "мыслей", "мыслям", "мыслями", "мыслях"}
DUST_FORMS = {
    "пылинка", "пылинки", "пылинке", "пылинку", "пылинкой", "пылинкою",
    "пылинок", "пылинкам", "пылинками", "пылинках",
}
WORD_PATTERN = re.compile(r"\b[а-яё]+\b", re.IGNORECASE)

DEFAULT_PROMPT = (
    "Как объяснить малышу, почему в луче солнца видны мельчайшие частицы пыли? "
    "В голову пришла простая"
)
SEED = 42
BATCH_SIZE = 14
MAX_NEW_TOKENS = 64


def find_pair(text):
    first = None
    for word in WORD_PATTERN.findall(text):
        lower = word.lower()
        if lower in THOUGHT_FORMS:
            first = word
        elif first is not None and lower in DUST_FORMS:
            return first, word
    return None


@torch.inference_mode()
def generate(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    sequences = model.generate(
        **inputs,
        do_sample=True,
        temperature=0.9,
        top_p=0.95,
        max_new_tokens=MAX_NEW_TOKENS,
        num_return_sequences=BATCH_SIZE,
        pad_token_id=tokenizer.eos_token_id,
    )
    prompt_length = inputs["input_ids"].shape[1]
    return tokenizer.batch_decode(sequences[:, prompt_length:], skip_special_tokens=True)


def load_model():
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    return tokenizer, model


def main():
    parser = argparse.ArgumentParser(description="Генерация текста с помощью RuGPT-3.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Промпт для продолжения.")
    prompt = parser.parse_args().prompt.strip()
    if not prompt:
        parser.error("Введите непустой промпт.")
    words = set(WORD_PATTERN.findall(prompt.lower()))
    if words & (THOUGHT_FORMS | DUST_FORMS):
        parser.error("В промпте есть словоформа одного из искомых слов.")

    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    logging.getLogger("huggingface_hub.utils._http").addFilter(
        lambda record: not (
            record.levelno == logging.WARNING
            and "You are sending unauthenticated requests to the HF Hub" in record.getMessage()
        )
    )
    disable_progress_bars()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))

    print(f"Загружаю модель {MODEL_NAME}.", flush=True)
    tokenizer, model = load_model()
    model.to(device).eval()

    print(f"Промпт. {prompt}", flush=True)
    torch.manual_seed(SEED)
    continuations = generate(model, tokenizer, prompt)
    for continuation in continuations:
        pair = find_pair(continuation)
        if pair:
            print("Продолжение. " + " ".join(continuation.split()))
            print(f"Найденные словоформы по порядку. {pair[0]}, {pair[1]}.")
            return

    example = next((text for text in continuations if text.strip()), "")
    if example:
        print("Пример продолжения. " + " ".join(example.split()))
    print("В сгенерированных продолжениях пара слов не найдена.")


if __name__ == "__main__":
    main()
