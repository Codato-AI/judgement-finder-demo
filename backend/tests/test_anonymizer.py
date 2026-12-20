"""Tests for PII anonymization, focused on the ALL-CAPS NER blind spot."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.anonymizer import anonymize, _truecase_shouting


def test_truecase_shouting_preserves_length_and_non_run_text():
    text = "PETITIONER:\nRAJ KALI KUER\n\nVs.\n\nRESPONDENT:\nRAM RATTAN PANDEY\n"
    view = _truecase_shouting(text)
    assert len(view) == len(text)
    assert "Raj Kali Kuer" in view
    assert "Ram Rattan Pandey" in view
    assert "Vs." in view  # single words / non-runs untouched


def test_all_caps_name_gets_redacted():
    # Before the fix, spaCy's NER (casing-sensitive) never saw this name at all.
    text = "Counsel for the appellant, ANIL KUMAR VERMA, argued that the lower court erred."
    result = anonymize(text)
    assert "ANIL KUMAR VERMA" not in result.anonymized_text
    assert "Anil Kumar Verma" in result.pii_map.values()


def test_state_party_kept_and_petitioner_redacted():
    text = "SHRI OM PARKASH ... Petitioner\nVersus\nSTATE OF HARYANA ... Respondent\nCounsel for the State of Haryana."
    out = anonymize(text).anonymized_text
    assert "OM PARKASH" not in out
    assert "STATE OF HARYANA" in out and "State of Haryana" in out


def test_state_names_and_honorifics_are_not_persons():
    text = "IN THE HIGH COURT OF PUNJAB AND HARYANA AT CHANDIGARH. HON'BLE Mr. Justice Anil Kumar Verma."
    result = anonymize(text)
    assert "HARYANA" in result.anonymized_text
    assert not any(v.lower() in ("haryana", "hon'ble") for v in result.pii_map.values())
    assert "Anil Kumar Verma" not in result.anonymized_text


def test_name_redacted_at_every_mention_with_one_placeholder():
    text = ("Counsel for the appellant, Anil Kumar Verma, argued the appeal. The appeal is allowed.\n"
            "ANIL KUMAR VERMA\n2023.06.05 19:51 I attest to the accuracy of this order. anil kumar verma")
    r = anonymize(text)
    assert "anil" not in r.anonymized_text.lower()
    placeholder = next(k for k, v in r.pii_map.items() if v.lower() == "anil kumar verma")
    assert r.anonymized_text.count(placeholder) == 3


if __name__ == "__main__":
    test_truecase_shouting_preserves_length_and_non_run_text()
    test_all_caps_name_gets_redacted()
    test_state_party_kept_and_petitioner_redacted()
    test_state_names_and_honorifics_are_not_persons()
    test_name_redacted_at_every_mention_with_one_placeholder()
    print("anonymizer self-check passed")


def test_legal_model_adds_people_but_not_parties(monkeypatch):
    import spacy
    from pipeline import anonymizer
    fake = spacy.blank("en")
    fake.add_pipe("entity_ruler").add_patterns([
        {"label": "JUDGE", "pattern": "Xqzv"},
        {"label": "RESPONDENT", "pattern": [{"LOWER": "state"}, {"LOWER": "of"}, {"LOWER": "haryana"}]},
    ])
    monkeypatch.setattr(anonymizer, "_get_legal_nlp", lambda: fake)
    out = anonymize("Before Xqzv, J. The petitioner sued the State of Haryana. Xqzv dismissed it.").anonymized_text
    assert "Xqzv" not in out
    assert "State of Haryana" in out


def test_name_with_swallowed_timestamp_still_matches_other_mentions(monkeypatch):
    import spacy
    from pipeline import anonymizer
    fake = spacy.blank("en")
    fake.add_pipe("entity_ruler").add_patterns([{"label": "PERSON", "pattern": [{"TEXT": "ANURADHA"}, {"TEXT": "2021.04.23"}, {"TEXT": "16:40"}]}])
    monkeypatch.setattr(anonymizer, "_get_nlp", lambda: fake)
    monkeypatch.setattr(anonymizer, "_get_legal_nlp", lambda: False)
    out = anonymize("Disposed of.\n\nanuradha\n\nANURADHA 2021.04.23 16:40\nI attest to the accuracy.").anonymized_text
    assert "anuradha" not in out.lower()
    assert "2021.04.23 16:40" in out
