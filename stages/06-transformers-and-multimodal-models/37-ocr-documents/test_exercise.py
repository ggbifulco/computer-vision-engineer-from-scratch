from helpers import load

ex = load(__file__)

import pytest


def test_cer():
    assert ex.cer("1.250,00", "1.250,00") == 0
    assert ex.cer("1.260,00", "1.250,00") == pytest.approx(1 / 8)
    assert ex.cer("1250,00", "1.250,00") == pytest.approx(1 / 8)
    assert ex.cer("", "abc") == 1
    assert ex.cer("abcdef", "abc") == 1
    assert ex.cer("kitten", "sitting") == pytest.approx(3 / 7)


def test_ctc_text():
    abc = "0123456789"
    assert ex.ctc_text([0, 2, 2, 0, 1, 1], abc) == "10"
    assert ex.ctc_text([2, 0, 2, 0, 1, 0, 1], abc) == "1100"
    assert ex.ctc_text([4, 4, 0, 4], abc) == "33"
    assert ex.ctc_text([0, 0, 0], abc) == ""


@pytest.mark.parametrize("text, cents", [("1.464,00", 146400), ("0,05", 5), ("999,99", 99999), (" 12.345.678,90 ", 1234567890)])
def test_amounts(text, cents):
    assert ex.parse_amount(text) == cents


@pytest.mark.parametrize("text", ["1464,00", "1.464", "1,464.00", "14.64,00", "", "1.464,0O", "-3,00", "1.464,00 €"])
def test_not_amounts(text):
    assert ex.parse_amount(text) is None


def test_invoice():
    assert ex.check_invoice("1.200,00", "264,00", "1.464,00") == "ok"
    assert ex.check_invoice("0,10", "0,20", "0,30") == "ok"  # with floats 0.1 + 0.2 is not 0.3
    assert ex.check_invoice("1.200,00", "264,00", "1.484,00") == "person"
    assert ex.check_invoice("1200,00", "264,00", "1.464,00") == "person"
