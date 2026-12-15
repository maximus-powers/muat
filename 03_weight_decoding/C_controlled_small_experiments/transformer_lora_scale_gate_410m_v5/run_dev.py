"""Stage 0 only. No evaluation split access."""

from design import DESIGN, FACTORS, FREEZE, configure
from hardware import load_model, session


def main():
    configure()
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    with session():
        from teachers import development, equivalence, parity, train

        model, ref, files = load_model()
        fit, val = development()
        report = equivalence(model.tokenizer, ref, fit, val)
        print("Tokenizer", report, flush=True)
        FACTORS.mkdir(exist_ok=True)
        factors, records = {}, {}
        for i, (key, rows) in enumerate(fit.items()):
            factors[key], records[key] = train(model, key, rows, i)
        assert sum(r["factor_bytes"] for r in records.values()) < 15 * 2**20
        key = next(iter(val))
        checks = parity(model, val[key][: DESIGN["batch"]], factors[key])
        print("Parity", checks, flush=True)
        from validation import validate

        validate(model, files, report, checks, factors, records, val)


if __name__ == "__main__":
    main()
