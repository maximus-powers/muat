import math
from statistics import mean


def harmonic(*values):
    if any(x < 0 for x in values) or not values:
        raise ValueError("Expected nonnegative scores")
    return 0.0 if min(values) == 0 else len(values) / sum(1 / x for x in values)


def summarize(cases, batch_size):
    result = {}
    for key in ("efficacy", "generalization", "specificity"):
        group = [case[key] for case in cases]
        result[key + "_acc"] = mean(mean(x[2] for x in g) for g in group)
        result[key + "_success"] = mean(mean(a < b for a, b, _ in g) for g in group)
        result[key + "_diff"] = mean(
            mean(math.exp(-a) - math.exp(-b) for a, b, _ in g) for g in group
        )
    groups = ("efficacy", "generalization", "specificity")
    result["preference_score"] = harmonic(*(result[k + "_success"] for k in groups))
    result["harmonic_score"] = harmonic(*(result[k + "_acc"] for k in groups))
    result["early_retention"] = mean(
        case["efficacy"][0][2] for case in cases[: 2 * batch_size]
    )
    result["cases"] = len(cases)
    return result


def predictions(model, tok, items):
    """Each item contains a prefix, preferred completion and alternative."""
    import torch

    prefixes = [x[0] for x in items]
    lengths = list(map(len, tok(prefixes)["input_ids"]))
    texts = [f"{p} {s}" for p, *choices in items for s in choices]
    targets = tok([" " + s for _, *choices in items for s in choices])["input_ids"]
    device = next(model.parameters()).device
    batch = tok(texts, padding=True, return_tensors="pt").to(device)
    rows, cols, ids = [], [], []
    for i, target in enumerate(targets):
        start = lengths[i // 2] - 1
        rows.extend([i] * len(target))
        cols.extend(range(start, start + len(target)))
        ids.extend(target)
    with torch.no_grad():
        logits = model(**batch).logits[rows, cols].float()
        labels = torch.tensor(ids, device=device)
        loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
        correct = (logits.argmax(-1) == labels).tolist()
        losses = loss.tolist()
    offset = 0
    scores = []
    for target in targets:
        end = offset + len(target)
        scores.append((mean(losses[offset:end]), all(correct[offset:end])))
        offset = end
    return [(a, b, ok) for (a, ok), (b, _) in zip(scores[::2], scores[1::2])]


def score(model, tok, records, batch_size, chunk=32):
    cases = []
    work = []
    for row in records:
        req = row["requested_rewrite"]
        a, b = req["target_new"]["str"], req["target_true"]["str"]
        case = {}
        cases.append(case)
        for key, prompts in (
            ("efficacy", [req["prompt"].format(req["subject"])]),
            ("generalization", row["paraphrase_prompts"]),
            ("specificity", row["neighborhood_prompts"]),
        ):
            case[key] = []
            choices = (b, a) if key == "specificity" else (a, b)
            work.extend((case[key], (p, *choices)) for p in prompts)
    work.sort(key=lambda pair: len(pair[1][0]))
    for start in range(0, len(work), chunk):
        groups, items = zip(*work[start:start + chunk])
        for group, pred in zip(groups, predictions(model, tok, items), strict=True):
            group.append(pred)
    return summarize(cases, batch_size)


def nll(model, tokens):
    import torch

    total = 0.0
    with torch.no_grad():
        for rows in tokens.split(8):
            rows = rows.to(next(model.parameters()).device)
            logits = model(rows, use_cache=False).logits[:, :-1]
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), rows[:, 1:].flatten(), reduction="none"
            )
            total += loss.double().sum().item()
    return total / tokens[:, 1:].numel()


def sample(records, count):
    """One midpoint per equal-width stratum of edit time."""
    n = min(count, len(records))
    return [records[(2 * i + 1) * len(records) // (2 * n)] for i in range(n)]


def generation(model, tok, records, count, resources):
    from experiments.py.eval_utils_counterfact import test_generation

    snips, vec = resources
    results = []
    for row in sample(records, count):
        req = row["requested_rewrite"]
        refs = snips[req["relation_id"]][req["target_new"]["id"]]
        if not refs:
            raise ValueError("Missing reference snippets")
        results.append(test_generation(
            model, tok, row["generation_prompts"],
            [r["text"] for r in refs], [], vec
        ))
    return {
        "generation_cases": len(results),
        **{
            k: mean(row[k] for row in results)
            for k in ("ngram_entropy", "reference_score")
        },
    }
