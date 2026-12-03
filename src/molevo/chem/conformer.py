from rdkit import Chem
from rdkit.Chem import AllChem


def smiles_to_sdf(smiles: str, seed: int = 42) -> str | None:
    """Vraća SDF tekst s 3D koordinatama ili None ako ne uspije."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        return None
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    return Chem.MolToMolBlock(mol)