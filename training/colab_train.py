"""Fine-tune multilingual-e5-base so Hinglish and English questions find the right support passage.

Paste into one Google Colab cell (T4 GPU) and run. Generated data is saved after every
request, so rerunning resumes. Writes the model and report.json to /content/e5-supportpilot.
"""

import json
import re
import time
from pathlib import Path

import numpy as np

BASE = "intfloat/multilingual-e5-base"
GENERATORS = ["google/gemini-3.6-flash", "google/gemini-3.5-flash-lite"]
DATA = Path("/content/supportpilot_data.jsonl")  # delete to regenerate
OUT = "/content/e5-supportpilot"
HANDWRITTEN_FILE = Path("/content/eval_handwritten.json")  # overrides the inline copy
TARGET_PAIRS, BATCH, EPOCHS, LR, SEED = 2000, 64, 2, 2e-5, 42
EVAL_ROUNDS = 2

# Copy of training/eval_handwritten.json (from tests/). Evaluation only, never trained on.
HANDWRITTEN = r'''{"passages":[{"heading":"Your Account > Forgot password","text":"Click \"Forgot password\" on the sign-in page and enter your registered email. We send a reset link that expires in 30 minutes."},{"heading":"Your Account > Changing your address","text":"Saved addresses can be edited under Account, then Addresses. The address of an order that has already shipped cannot be changed."},{"heading":"Your Account > Deleting your account","text":"Email privacy@example.com from your registered email to delete your account. Deletion completes within 30 days."},{"heading":"Your Account > Contacting support","text":"Our support team is available Monday to Saturday, 9 am to 7 pm IST, by chat or at support@example.com."},{"heading":"Returns and Refunds > Return window","text":"You can return most items within 30 days of delivery. The item must be unused and in its original packaging with all tags attached."},{"heading":"Returns and Refunds > Refund timing","text":"Once our warehouse receives the returned item, we process the refund within 5 to 7 business days. The money goes back to the original payment method. UPI refunds usually arrive faster than card refunds."},{"heading":"Returns and Refunds > Non-returnable items","text":"Innerwear, personalised products, gift cards and opened software cannot be returned or refunded."},{"heading":"Returns and Refunds > Damaged or wrong item","text":"If you receive a damaged or wrong item, report it within 48 hours of delivery with photos. We arrange a free replacement or a full refund."},{"heading":"Shipping and Orders > Delivery time","text":"Standard delivery takes 3 to 5 business days in metro cities and 6 to 9 business days elsewhere in India."},{"heading":"Shipping and Orders > Delivery charges","text":"Delivery is free on orders above Rs 499. Orders below Rs 499 pay a delivery fee of Rs 49."},{"heading":"Shipping and Orders > Cash on delivery","text":"Cash on delivery (COD) is available on orders up to Rs 10,000. A COD handling fee of Rs 30 applies."},{"heading":"Shipping and Orders > Order tracking","text":"After dispatch we send a tracking link by SMS and email. You can also track the order from the My Orders page."},{"heading":"Shipping and Orders > Cancelling an order","text":"You can cancel an order for free any time before it is shipped. After dispatch it cannot be cancelled, but you can refuse the delivery."},{"heading":"Shipping and Orders > International shipping","text":"We currently ship only within India."},{"heading":null,"text":"Warranty Policy\nElectronics carry a one year manufacturer warranty from the date of\ndelivery. Keep the invoice to claim it."},{"heading":null,"text":"What the warranty does not cover\nPhysical damage, water damage and repairs by\nunauthorised service centres are not covered."}],
"queries":[{"q":"Refund kitne din mein aayega?","lang":"hi","gold":5},{"q":"Order cancel kaise karu?","lang":"hi","gold":12},{"q":"Delivery charge kitna lagta hai?","lang":"hi","gold":9},{"q":"Mera password bhool gaya, kya karu?","lang":"hi","gold":0},{"q":"Kya cash on delivery milta hai?","lang":"hi","gold":10},{"q":"Saman toota hua aaya hai, ab kya karna hoga?","lang":"hi","gold":7},{"q":"Kya aap India ke bahar bhi bhejte ho?","lang":"hi","gold":13},{"q":"Paani se kharab hua phone warranty mein cover hoga?","lang":"hi","gold":15},{"q":"How many days do I have to return a product?","lang":"en","gold":4},{"q":"When is your support team available?","lang":"en","gold":3},{"q":"How long is the warranty on electronics?","lang":"en","gold":14}],
"unanswerable":["What is the capital of France?","Mujhe biryani banane ki recipe batao","Who won the cricket world cup in 2011?","Aaj mausam kaisa rahega?","Kya EMI pe saman le sakte hain?","Do you offer gift wrapping?","Aapka store Pune mein kahan hai?","Can I pay with cryptocurrency?"]}'''

TRAIN_DOMAINS = [d.strip() for d in """
food delivery app, online grocery service, courier company, furniture rental service,
salon booking app, gym chain, diagnostic lab, online pharmacy, dental clinic, hospital,
health insurance provider, car insurance provider, retail bank, credit card issuer,
UPI payments app, stock broking app, personal loan lender, mobile network operator,
broadband provider, DTH TV service, electricity utility, piped gas utility,
ride hailing app, bus ticketing site, train catering service, airline, hotel chain,
holiday package agency, movie ticketing app, event ticketing platform, online course platform,
coaching institute, private school, coworking space, property rental portal,
housing society management app, car service centre, two-wheeler rental, laundry service,
pest control service, home repair marketplace, pet care service, wedding planning company,
SaaS accounting software, web hosting company, music streaming app
""".split(",")]
# Never used for training. Includes the online-shop domains that the tests/ docs belong to.
EVAL_DOMAINS = [
    "online fashion store", "online electronics store", "general e-commerce marketplace",
    "library membership service", "water purifier rental company", "solar panel installer",
    "driving school", "international money transfer service", "meal kit subscription",
    "self-storage company",
]
ANGLES = [
    "payments, billing and refunds", "booking, delivery, scheduling and cancellation",
    "account, login, privacy and contacting support", "warranty, damage, safety and eligibility",
    "pricing, plans, offers and fees", "timings, locations, coverage and required documents",
]
PROMPT = """You write data for a customer-support search system.
Business: a {domain} in India. Write 5 passages from its help docs, each on a different topic, mostly about {angle}.
Each passage: 1-4 sentences of English policy or how-to with concrete details (amounts, days, steps). Invented names only.
For each passage write customer questions that it answers: 3 in Hinglish (Hindi in Latin letters mixed with English) and 2 in English.
Real chat style: vary spellings (kaise/kese, nahi/nhi, paise/pese, kab/kb), some typos, some lowercase or without "?", and mostly do not reuse the passage's words.
{extra}Reply with JSON only:
{{"title": "help page title", "passages": [{{"section": "...", "text": "...", "hinglish": ["..."], "english": ["..."]}}]{field}}}"""
UNANSWERABLE = ("Also write 4 questions (2 Hinglish, 2 English) that a customer of this business "
                "might well ask but that NONE of your passages answer.\n")


def norm(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def passage_input(p):
    """Exactly what the app embeds: app/db.py store_document + app/embeddings.py."""
    return "passage: " + (f"{p['heading']}\n{p['text']}" if p["heading"] else p["text"])


def parse_reply(reply):
    """Model reply -> (passages, unanswerable questions). Raises if unusable."""
    obj = json.loads(reply[reply.index("{") : reply.rindex("}") + 1])
    passages = []
    for p in obj["passages"]:
        section, text = p["section"].strip(), p["text"].strip()
        heading = f"{obj['title'].strip()} > {section}"
        if len(text) % 7 == 0:  # some look like PDF page chunks: no heading, title in the text
            heading, text = None, f"{section}\n{text}"
        queries = [[q.strip(), lang] for lang, key in (("hi", "hinglish"), ("en", "english"))
                   for q in p[key] if q.strip()]
        passages.append({"heading": heading, "text": text, "queries": queries})
    return passages, [q.strip() for q in obj.get("unanswerable", []) if q.strip()]


def request(generate, prompt, sleep=time.sleep, tries=8):
    for attempt in range(tries):
        try:  # switch model every second failure
            return parse_reply(generate(prompt, model_name=GENERATORS[attempt // 2 % 2]))
        except Exception as e:  # rate limit, network, bad JSON
            wait = min(5 * 2**attempt, 120)
            print(f"  attempt {attempt + 1} failed ({type(e).__name__}: {e!s:.150}); wait {wait}s")
            sleep(wait)
    raise RuntimeError("Generation keeps failing. Progress is saved; rerun the cell later.")


def generate_data(generate, path, hand, target=TARGET_PAIRS, sleep=time.sleep):
    """Eval requests first, so that training data can be deduplicated against all eval text."""
    records = []
    if path.exists():
        content = path.read_text()
        for line in content.splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:
                pass  # line cut off by an interrupted run
        if content and not content.endswith("\n"):
            path.write_text(content + "\n")
    seen_p = {norm(p["text"]) for p in hand["passages"]}
    seen_q = {norm(q["q"]) for q in hand["queries"]} | {norm(q) for q in hand["unanswerable"]}
    for r in records:
        seen_p.update(norm(p["text"]) for p in r["passages"])
        seen_q.update(norm(q) for p in r["passages"] for q, _ in p["queries"])
        seen_q.update(map(norm, r["unanswerable"]))
    done = {(r["split"], r["call"]) for r in records}

    def new_question(q):
        key = norm(q)
        fresh = bool(key) and key not in seen_q
        seen_q.add(key)
        return fresh

    def run(split, call, domains):
        if (split, call) in done:
            return
        domain = domains[call % len(domains)]
        is_eval = split == "eval"
        prompt = PROMPT.format(
            domain=domain, angle=ANGLES[(call + call // len(domains)) % len(ANGLES)],
            extra=UNANSWERABLE if is_eval else "",
            field=', "unanswerable": ["..."]' if is_eval else "")
        passages, unanswerable = request(generate, prompt, sleep)
        kept = []
        for p in passages:
            if norm(p["text"]) not in seen_p:
                seen_p.add(norm(p["text"]))
                p["queries"] = [[q, lang] for q, lang in p["queries"] if new_question(q)]
                kept.append(p)
        record = {"split": split, "call": call, "domain": domain, "passages": kept,
                  "unanswerable": [q for q in unanswerable if new_question(q)] if is_eval else []}
        records.append(record)
        with path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def pairs():
        return sum(len(p["queries"]) for r in records if r["split"] == "train" for p in r["passages"])

    for call in range(len(EVAL_DOMAINS) * EVAL_ROUNDS):
        run("eval", call, EVAL_DOMAINS)
    for call in range(target // 8):  # hard cap, about 3x the requests needed
        if pairs() >= target:
            break
        run("train", call, TRAIN_DOMAINS)
        if call % 10 == 0:
            print(f"request {call}: {pairs()}/{target} training pairs")
    return records


def flatten(records, split):
    s = {"passages": [], "domains": [], "queries": [], "unanswerable": []}
    for r in (r for r in records if r["split"] == split):
        for p in r["passages"]:
            s["queries"] += [(q, lang, len(s["passages"]), r["domain"]) for q, lang in p["queries"]]
            s["passages"].append(passage_input(p))
            s["domains"].append(r["domain"])
        s["unanswerable"] += [(q, r["domain"]) for q in r["unanswerable"]]
    return s


def handwritten_set(hand):
    return {"passages": [passage_input(p) for p in hand["passages"]],
            "domains": ["shop"] * len(hand["passages"]),
            "queries": [(q["q"], q["lang"], q["gold"], "shop") for q in hand["queries"]],
            "unanswerable": [(q, "shop") for q in hand["unanswerable"]]}


def evaluate(encode, s):
    """Ranks over all passages; top similarity over the asking business's own passages."""
    questions = [q[0] for q in s["queries"]] + [q for q, _ in s["unanswerable"]]
    owners = [q[3] for q in s["queries"]] + [d for _, d in s["unanswerable"]]
    sims = encode(["query: " + q for q in questions]) @ encode(s["passages"]).T
    n = len(s["queries"])
    gold = [q[2] for q in s["queries"]]
    ranks = 1 + (sims[:n] > sims[np.arange(n), gold][:, None]).sum(1)
    out = {}
    for lang in ("en", "hi"):
        r = ranks[[q[1] == lang for q in s["queries"]]]
        out[lang] = {"n": len(r), "recall@1": float((r <= 1).mean()),
                     "recall@6": float((r <= 6).mean()), "mrr": float((1 / r).mean())}
    domains = np.array(s["domains"])
    top = [float(row[domains == d].max()) for row, d in zip(sims, owners)]
    out["answerable"], out["unanswerable"] = top[:n], top[n:]
    return out


def show(name, result, threshold):
    print(f"\n{name}")
    for lang in ("en", "hi"):
        print(f"  {lang}: " + "  ".join(f"{k}={v:.3f}" if k != "n" else f"n={v}"
                                        for k, v in result[lang].items()))
    for kind in ("answerable", "unanswerable"):
        p = np.percentile(result[kind], [1, 5, 50, 95, 99])
        print(f"  {kind:12} top similarity p1/p5/p50/p95/p99: " + " ".join(f"{x:.3f}" for x in p))
    kept = np.mean(np.array(result["answerable"]) >= threshold)
    rejected = np.mean(np.array(result["unanswerable"]) < threshold)
    print(f"  at {threshold}: {kept:.1%} answerable pass, {rejected:.1%} unanswerable rejected")


def suggest(result):
    """Keeps about 99% of answerable questions; the LLM does the rest of the refusing."""
    return float(np.floor(np.percentile(result["answerable"], 1) * 100) / 100)


def train(model, pairs):
    from datasets import Dataset
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments

    try:
        from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers
    except ImportError:  # sentence-transformers before 5.4
        from sentence_transformers.losses import MultipleNegativesRankingLoss
        from sentence_transformers.training_args import BatchSamplers

    args = SentenceTransformerTrainingArguments(
        output_dir="/content/e5-train", num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH, learning_rate=LR, weight_decay=0.01,
        warmup_steps=max(1, len(pairs) * EPOCHS // BATCH // 10), fp16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # no passage twice in a batch
        logging_steps=10, save_strategy="no", report_to="none", seed=SEED)
    data = Dataset.from_dict({"anchor": [q for q, _ in pairs], "positive": [p for _, p in pairs]})
    SentenceTransformerTrainer(model=model, args=args, train_dataset=data,
                               loss=MultipleNegativesRankingLoss(model)).train()


def main():
    import torch
    from google.colab import ai
    from sentence_transformers import SentenceTransformer

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU: Runtime > Change runtime type > T4 GPU.")
    source = HANDWRITTEN_FILE.read_text() if HANDWRITTEN_FILE.exists() else HANDWRITTEN
    hand = json.loads(source)
    records = generate_data(ai.generate_text, DATA, hand)
    sets = {"synthetic, held-out domains": flatten(records, "eval"),
            "hand-written (tests/)": handwritten_set(hand)}
    tr = flatten(records, "train")
    pairs = [("query: " + q, tr["passages"][i]) for q, _, i, _ in tr["queries"]]
    print(f"{len(pairs)} training pairs, {len(tr['passages'])} passages")

    model = SentenceTransformer(BASE, device="cuda")

    def encode(texts):
        return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    baseline = {name: evaluate(encode, s) for name, s in sets.items()}
    train(model, pairs)
    tuned = {name: evaluate(encode, s) for name, s in sets.items()}
    model.save_pretrained(OUT)

    report = {}
    for label, results in (("BASELINE", baseline), ("FINE-TUNED", tuned)):
        threshold = suggest(results["synthetic, held-out domains"])
        print(f"\n===== {label}: suggested MIN_SIMILARITY={threshold} =====")
        for name, result in results.items():
            show(name, result, threshold)
        report[label] = {"min_similarity": threshold, "results": results}
    Path(OUT, "report.json").write_text(json.dumps(report))
    print(f"\nSaved model and report.json to {OUT}")


if __name__ == "__main__":
    main()
