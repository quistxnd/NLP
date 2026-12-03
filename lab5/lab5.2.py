import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList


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
    def __init__(self, tokenizer, banned_roots, boosted_words, boost=5.0):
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

        for tid, bs in self.vocab_bytes.items():
            text = bs.decode("utf-8", errors="ignore").lower()
            if any(root in text for root in banned_roots):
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

            recent = set(row[-8:])
            for tid in self.boosted_start:
                if tid not in recent and scores[b, tid] != -float("inf"):
                    scores[b, tid] += self.boost

            for seq in self.boosted_seqs:
                for k in range(1, len(seq)):
                    if len(row) >= k and row[-k:] == list(seq[:k]):
                        if scores[b, seq[k]] != -float("inf"):
                            scores[b, seq[k]] += self.boost * 1.5
        return scores


banned_roots = (
    "компью интернет программ алгоритм робот процессор "
    "микросхем чип наук научн учен физик математ смартфон телефон "
    "технолог техник вычислит цифров сервер разрешен лицензи устройств аппарат"
).split()

boosted_words = (
    "ересь ереси еретик костер пламя молитва молитвы молитвой молиться "
    "покаяние святой священник церковь церкви дьявол сатана анафема грех "
    "сжечь очистить покарать крест божий спасение инквизиция"
).split()

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "ai-forever/rugpt3small_based_on_gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
model.eval()

processor = FullVocabInquisitorProcessor(tokenizer, banned_roots, boosted_words, boost=5.0)


def generate(prompt, lp=None, seed=43):
    torch.manual_seed(seed)
    inp = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inp, max_new_tokens=42, do_sample=True, temperature=0.85,
            top_k=40, top_p=0.9, repetition_penalty=1.15, no_repeat_ngram_size=3,
            logits_processor=lp, pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


sample_word = "компьютер"
char_splits = processor.find_all_splits(sample_word, as_bytes=False)
byte_splits = processor.find_all_splits(sample_word.encode("utf-8"), as_bytes=True)

prompt = "Вчера ученые создали новейший суперкомпьютер, который способен"

print("Лабораторная работа 5. Управление генерацией текста (полный перебор словаря BPE).\n")
print(
    f"Проверка алгоритма на слове '{sample_word}': стандартный encode() дает 1 путь, "
    f"поиск по словарю находит {len(char_splits)} символьных и {len(byte_splits)} байтовых разбиений."
)
print(
    f"Извлечено из словаря: {len(processor.single_banned)} одиночных токенов, "
    f"{processor.total_banned_seqs} байтовых последовательностей и {len(processor.prefix_to_ban)} правил стыков для подавления; "
    f"{len(processor.boosted_start)} стартовых токенов и {len(processor.boosted_seqs)} цепочек для подсвечивания.\n"
)
print(f"Входной промпт: {prompt}\n")

print("1. Обычная генерация модели:")
print(generate(prompt, seed=43))

print("\n2. Генерация с процессором (подавление технологий и уклон в инквизицию):")
print(generate(prompt, LogitsProcessorList([processor]), seed=43))
