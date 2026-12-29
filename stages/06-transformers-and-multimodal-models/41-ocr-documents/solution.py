"""From the text read to an amount you can trust: reference solution"""
import re


def cer(read, truth):
    """Smallest number of insertions, deletions and changes to turn read into truth, divided by len(truth)."""
    row = list(range(len(truth) + 1))
    for i, a in enumerate(read, 1):
        new = [i]
        for j, b in enumerate(truth, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (a != b)))
        row = new
    return row[-1] / len(truth)


def ctc_text(columns, alphabet):
    """Best class of each column -> text. Class 0 is the blank, class i is alphabet[i - 1]."""
    out, before = [], 0
    for c in columns:
        if c != before and c != 0:
            out.append(alphabet[c - 1])
        before = c
    return "".join(out)


def parse_amount(text):
    """'1.464,00' -> 146400 cents. Thousands need their dot, decimals are always two. Anything else -> None."""
    text = text.strip()
    if not re.fullmatch(r"[0-9]{1,3}(\.[0-9]{3})*,[0-9]{2}", text):
        return None
    return int(text.replace(".", "").replace(",", ""))


def check_invoice(net, vat, total):
    """'ok' if the three texts are valid amounts and net + vat = total, otherwise 'person'."""
    n, v, t = map(parse_amount, (net, vat, total))
    return "ok" if None not in (n, v, t) and n + v == t else "person"
