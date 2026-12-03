from rdkit import Chem


def is_valid(smiles: str) -> bool:
    return Chem.MolFromSmiles(smiles) is not None


def canonical(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol else None