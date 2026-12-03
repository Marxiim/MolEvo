from molevo.chem.molecule import is_valid, canonical
from molevo.chem.conformer import smiles_to_sdf


def test_valid_and_invalid():
    assert is_valid("CCO")
    assert not is_valid("C(C")


def test_canonical():
    assert canonical("OCC") == canonical("CCO")


def test_sdf_for_aspirin():
    sdf = smiles_to_sdf("CC(=O)OC1=CC=CC=C1C(=O)O")
    assert sdf is not None and "V2000" in sdf