"""Verify only. There is no unseal option here."""

from protocol import verify

if __name__ == "__main__":
    verify()
    print("Development freeze verified. Stage 2 remains sealed.")
