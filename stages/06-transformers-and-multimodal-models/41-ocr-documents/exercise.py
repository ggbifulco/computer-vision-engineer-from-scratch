"""From the text read to an amount you can trust

Instructions in README.md. Check your work with: python learn.py check 41
"""
import re


def cer(read, truth):
    """Smallest number of insertions, deletions and changes to turn read into truth, divided by len(truth)."""
    raise NotImplementedError("your turn")


def ctc_text(columns, alphabet):
    """Best class of each column -> text. Class 0 is the blank, class i is alphabet[i - 1]."""
    raise NotImplementedError("your turn")


def parse_amount(text):
    """'1.464,00' -> 146400 cents. Thousands need their dot, decimals are always two. Anything else -> None."""
    raise NotImplementedError("your turn")


def check_invoice(net, vat, total):
    """'ok' if the three texts are valid amounts and net + vat = total, otherwise 'person'."""
    raise NotImplementedError("your turn")
