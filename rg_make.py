"""Reasoning Gym task sets for KHAM-KL self-play (D-026). Train seeds and eval seeds never overlap:
train uses seed 1000+i, eval uses seed 1 (fixed). Writes jsonl with question, answer, task, metadata; the
verifier is reasoning_gym's own score_answer (independent of KHẢM)."""
import json, sys, types
sys.modules.setdefault("pycosat", types.ModuleType("pycosat"))
import reasoning_gym as rg

TASKS = ["basic_arithmetic", "chain_sum", "leg_counting", "gcd", "lcm", "count_bits", "base_conversion",
         "letter_counting", "calendar_arithmetic", "fraction_simplification", "decimal_arithmetic", "count_primes",
         "caesar_cipher", "group_anagrams", "isomorphic_strings", "word_sorting", "number_sorting", "spell_backward",
         "list_functions", "family_relationships", "gsm_symbolic", "time_intervals", "products", "prime_factorization",
         "power_function", "bitwise_arithmetic", "coin_flip", "dice", "letter_jumble", "string_manipulation"]


def make(out, seed, size):
    n = 0
    with open(out, "w") as f:
        for t in TASKS:
            try:
                ds = rg.create_dataset(t, size=size, seed=seed)
                for i, x in enumerate(ds):
                    f.write(json.dumps({"task": t, "i": i, "seed": seed, "question": x["question"], "answer": str(x["answer"]), "entry": x}, default=str) + "\n"); n += 1
            except Exception as e:
                print(t, "skip", type(e).__name__, str(e)[:80])
    print(out, n)


if __name__ == "__main__":
    make("/mnt/data/kham/rg/eval.jsonl", 1, 40)
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        make("/mnt/data/kham/rg/train.jsonl", 1000, 400)
