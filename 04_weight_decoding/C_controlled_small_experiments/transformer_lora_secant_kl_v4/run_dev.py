"""CPU development entry point. Only training and validation data are accessible."""

from protocol import OUT, historical, sources, write
from runtime import load_model, session


def main():
    with session():
        from development import run

        prior = historical()
        code = {k: v for k, v in sources().items() if "/tests/" not in k}
        model, files = load_model()
        run(model, files)
        assert prior == historical() and code == {k: sources()[k] for k in code}
        write(OUT / "development_inputs.json", {"historical": prior, "sources": code})


if __name__ == "__main__":
    main()
