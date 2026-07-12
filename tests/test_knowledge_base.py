from src.knowledge_base import lookup


def test_lookup_known_topic():
    assert "balance" in lookup("balance").lower()


def test_lookup_is_case_insensitive_and_substring():
    assert lookup("Account BALANCE query") == lookup("balance")


def test_lookup_unknown_falls_back_to_general():
    text = lookup("something totally unmapped")
    assert text == lookup("general")
    assert len(text) > 0
