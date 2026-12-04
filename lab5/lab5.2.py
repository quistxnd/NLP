import os

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    LogitsProcessor,
    LogitsProcessorList,
    StoppingCriteria,
    StoppingCriteriaList,
)
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class FullVocabInquisitorProcessor(LogitsProcessor):
    def __init__(self, tokenizer, banned_roots, boosted_words, boost=8.0):
        self.boost = boost
        byte_dec = {v: k for k, v in bytes_to_unicode().items()}
        self.vocab_bytes = {
            tid: bytes([byte_dec[c] for c in tok_str])
            for tok_str, tid in tokenizer.get_vocab().items()
            if tid not in tokenizer.all_special_ids
        }
        self.bytes_to_tid = {bs: tid for tid, bs in self.vocab_bytes.items()}

        self.single_banned = set()
        self.prefix_to_ban = {}
        self.total_banned_seqs = 0
        self.max_prefix_len = 1

        # Подавляем технические корни и сырые HTML-сущности из обучающего корпуса (&ndash;, &laquo; и др.)
        html_junk = ("&", "http", "www")
        for tid, bs in self.vocab_bytes.items():
            text = bs.decode("utf-8", errors="ignore").lower()
            if any(root in text for root in banned_roots) or any(h in text for h in html_junk):
                self.single_banned.add(tid)

        for root in banned_roots:
            for form in (root, root.capitalize(), root.upper()):
                target = form.encode("utf-8")
                self.total_banned_seqs += len(self.find_all_splits(target, as_bytes=True))
                self.max_prefix_len = max(self.max_prefix_len, len(target) - 1)
                for k in range(1, len(target)):
                    pref, rem = target[:k], target[k:]
                    if pref not in self.prefix_to_ban:
                        self.prefix_to_ban[pref] = [
                            tid for tid, bs in self.vocab_bytes.items() if bs.startswith(rem)
                        ]

        self.boosted_start = set()
        self.boosted_seqs = set()
        for w in boosted_words:
            for form in (" " + w.lower(), " " + w.capitalize()):
                for seq in self.find_all_splits(form, as_bytes=False):
                    parts = [self.vocab_bytes[t].decode("utf-8").strip() for t in seq]
                    if len(seq) == 1 and len(parts[0]) >= 3:
                        self.boosted_start.add(seq[0])
                    elif len(seq) > 1 and all(len(p) >= 2 for p in parts):
                        if len(parts[0]) >= 5 or parts[0].lower() == "ере":
                            self.boosted_start.add(seq[0])
                            self.boosted_seqs.add(seq)
        self.boosted_all = self.boosted_start | {t for s in self.boosted_seqs for t in s}

    # Поиск всех допустимых разбиений слова по словарю токенизатора
    def find_all_splits(self, target, as_bytes=True):
        n = len(target)
        memo = {}

        def dfs(pos):
            if pos == n:
                return [()]
            if pos in memo:
                return memo[pos]
            res = []
            for end in range(pos + 1, n + 1):
                chunk = target[pos:end] if as_bytes else target[pos:end].encode("utf-8")
                tid = self.bytes_to_tid.get(chunk)
                if tid is not None:
                    for tail in dfs(end):
                        res.append((tid,) + tail)
            memo[pos] = res
            return res

        return dfs(0)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.single_banned:
            scores[:, list(self.single_banned)] = -float("inf")

        for b in range(input_ids.shape[0]):
            row = input_ids[b].tolist()
            tail_bytes = b"".join(self.vocab_bytes.get(tid, b"") for tid in row[-self.max_prefix_len:])
            for k in range(1, min(len(tail_bytes), self.max_prefix_len) + 1):
                ban_ids = self.prefix_to_ban.get(tail_bytes[-k:])
                if ban_ids:
                    scores[b, ban_ids] = -float("inf")

            if not any(tid in self.boosted_all for tid in row[-4:]):
                recent = set(row[-16:])
                for tid in self.boosted_start:
                    if tid not in recent and scores[b, tid] != -float("inf"):
                        scores[b, tid] += self.boost

            for seq in self.boosted_seqs:
                for k in range(1, len(seq)):
                    if len(row) >= k and row[-k:] == list(seq[:k]):
                        if scores[b, seq[k]] != -float("inf"):
                            scores[b, seq[k]] += self.boost + 3.0
        return scores


class StopOnSentenceEnd(StoppingCriteria):
    def __init__(self, tokenizer, prompt_len, min_new_tokens=20):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.min_new_tokens = min_new_tokens

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.shape[1] - self.prompt_len < self.min_new_tokens:
            return False
        tail = self.tokenizer.decode(input_ids[0, -3:], skip_special_tokens=True).rstrip()
        return len(tail) >= 2 and tail[-1] in ".!?" and not tail.endswith(("т.д.", "т.п.", "др.", "г.", "РФ."))


banned_roots = (
    "компью компъю интернет программ алгоритм робот процессор "
    "микросхем чип наук научн учен физик математ смартфон телефон "
    "технолог техник вычислит цифров сервер разрешен лицензи устройств аппарат "
    "электр систем данных софт код диск ноутбук файл монитор браузер "
    "исследоват атом молекул информ прототип драйвер установ сервис "
    "винд windows флеш флэш дистриб видео материн настро демонстр"
).split()

boosted_words = (
    "ересь ереси еретик еретиков костер костре костра пламя сжечь покарать "
    "дьявол дьявола демон анафема грех грешник покаяние покаяться "
    "инквизиция инквизитор молитва молиться крест ладан святой священник церковь"
).split()

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "ai-forever/rugpt3small_based_on_gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=False)
model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
model.eval()

processor = FullVocabInquisitorProcessor(tokenizer, banned_roots, boosted_words, boost=8.0)


def generate(prompt, lp=None, seed=43, min_new_tokens=20):
    torch.manual_seed(seed)
    inp = tokenizer(prompt, return_tensors="pt").to(device)
    stop = StoppingCriteriaList([StopOnSentenceEnd(tokenizer, inp["input_ids"].shape[1], min_new_tokens)])
    with torch.no_grad():
        out = model.generate(
            **inp, max_new_tokens=90, do_sample=True, temperature=0.85,
            top_k=40, top_p=0.9, repetition_penalty=1.15, no_repeat_ngram_size=3,
            logits_processor=lp, stopping_criteria=stop, pad_token_id=tokenizer.eos_token_id
        )
    full_text = tokenizer.decode(out[0], skip_special_tokens=True)
    continuation = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return full_text, continuation


sample_word = "компьютер"
char_splits = processor.find_all_splits(sample_word, as_bytes=False)
byte_splits = processor.find_all_splits(sample_word.encode("utf-8"), as_bytes=True)

prompt = "Чтобы настроить современный компьютер и выйти в интернет, нужно"

print("Лабораторная работа 5. Управление генерацией текста с помощью LogitsProcessor.\n")
print("Анализ токенизатора BPE:")
print(
    f"Для слова '{sample_word}' encode() дает 1 путь, "
    f"перебор словаря находит {len(char_splits)} символьных и {len(byte_splits)} байтовых разбиений."
)
print(
    f"Всего извлечено: {len(processor.single_banned)} одиночных токенов, "
    f"{processor.total_banned_seqs} байтовых путей и {len(processor.prefix_to_ban)} правил стыков для подавления; "
    f"{len(processor.boosted_start)} стартовых токенов и {len(processor.boosted_seqs)} цепочек для подсвечивания.\n"
)

normal_full, _ = generate(prompt, seed=43)
proc_full, proc_cont = generate(prompt, LogitsProcessorList([processor]), seed=43)
leaked = [r for r in banned_roots if r in proc_cont.lower()]

print(f"Входной промпт: {prompt}\n")
print("1. Без логит-процессора (обычная генерация):")
print(normal_full)
print("\n2. С логит-процессором (подавление технологий и уклон в инквизицию):")
print(proc_full)
print(f"\nПроверка нового текста: запрещенных корней не найдено ({len(leaked)})." if not leaked else f"\nНайдены корни: {leaked}")
