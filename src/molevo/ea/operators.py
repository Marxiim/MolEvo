from __future__ import annotations

import random

from rdkit import Chem
from rdkit.Chem import AllChem

from ..chem.molecule import canonical
from .individual import Individual


def _finalize(mol, max_heavy_atoms: int) -> str | None:
    """Sanitizira molekulu i vraća kanonski SMILES ili None ako je neispravna."""
    try:
        Chem.SanitizeMol(mol)
        smi = Chem.MolToSmiles(mol)
    except Exception:
        return None
    if "." in smi:                                    # raspala se na dijelove
        return None
    n = mol.GetNumHeavyAtoms()
    if n < 2 or n > max_heavy_atoms:
        return None
    return smi if Chem.MolFromSmiles(smi) is not None else None


class Mutation:
    """Male promjene molekule: dodaj / zamijeni / ukloni atom, promijeni vezu."""

    ELEMENTS = [6, 7, 8, 9, 16, 17]   # C, N, O, F, S, Cl

    def __init__(self, rng: random.Random | None = None, max_heavy_atoms: int = 40):
        self.rng = rng or random.Random()
        self.max_heavy_atoms = max_heavy_atoms

    def mutate(self, smiles: str, attempts: int = 30) -> str | None:
        original = canonical(smiles)
        ops = [self._add_atom, self._change_atom, self._remove_atom, self._change_bond]
        for _ in range(attempts):
            mol = Chem.RWMol(Chem.MolFromSmiles(smiles))
            if not self.rng.choice(ops)(mol):
                continue
            result = _finalize(mol, self.max_heavy_atoms)
            if result and result != original:
                return result
        return None

    def _add_atom(self, m: Chem.RWMol) -> bool:
        candidates = [a.GetIdx() for a in m.GetAtoms() if a.GetTotalNumHs() > 0]
        if not candidates:
            return False
        new = m.AddAtom(Chem.Atom(self.rng.choice(self.ELEMENTS)))
        m.AddBond(self.rng.choice(candidates), new, Chem.BondType.SINGLE)
        return True

    def _change_atom(self, m: Chem.RWMol) -> bool:
        atom = m.GetAtomWithIdx(self.rng.randrange(m.GetNumAtoms()))
        options = [z for z in self.ELEMENTS if z != atom.GetAtomicNum()]
        atom.SetAtomicNum(self.rng.choice(options))
        return True

    def _remove_atom(self, m: Chem.RWMol) -> bool:
        terminal = [a.GetIdx() for a in m.GetAtoms() if a.GetDegree() == 1]
        if not terminal or m.GetNumAtoms() <= 4:
            return False
        m.RemoveAtom(self.rng.choice(terminal))
        return True

    def _change_bond(self, m: Chem.RWMol) -> bool:
        bonds = [
            b for b in m.GetBonds()
            if not b.GetIsAromatic()
            and b.GetBondType() in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE)
        ]
        if not bonds:
            return False
        b = self.rng.choice(bonds)
        b.SetBondType(
            Chem.BondType.DOUBLE if b.GetBondType() == Chem.BondType.SINGLE
            else Chem.BondType.SINGLE
        )
        return True


class Crossover:
    """Presiječe po jednu vezu (izvan prstena) u oba roditelja i spoji dijelove."""

    RXN = AllChem.ReactionFromSmarts("[*:1]~[1*].[1*]~[*:2]>>[*:1]-[*:2]")

    def __init__(self, rng: random.Random | None = None, max_heavy_atoms: int = 40):
        self.rng = rng or random.Random()
        self.max_heavy_atoms = max_heavy_atoms

    def _cut(self, smiles: str) -> list:
        mol = Chem.MolFromSmiles(smiles)
        ids = [
            b.GetIdx() for b in mol.GetBonds()
            if not b.IsInRing()
            and b.GetBondType() == Chem.BondType.SINGLE
            and b.GetBeginAtom().GetDegree() > 1
            and b.GetEndAtom().GetDegree() > 1
        ]
        if not ids:
            return []
        cut = Chem.FragmentOnBonds(
            mol, [self.rng.choice(ids)], addDummies=True, dummyLabels=[(1, 1)]
        )
        return list(Chem.GetMolFrags(cut, asMols=True))

    def cross(self, smiles_a: str, smiles_b: str, attempts: int = 10) -> str | None:
        frags_a, frags_b = self._cut(smiles_a), self._cut(smiles_b)
        if len(frags_a) != 2 or len(frags_b) != 2:
            return None
        parents = {canonical(smiles_a), canonical(smiles_b)}
        for _ in range(attempts):
            x, y = self.rng.choice(frags_a), self.rng.choice(frags_b)
            for product_set in self.RXN.RunReactants((x, y)):
                result = _finalize(product_set[0], self.max_heavy_atoms)
                if result and result not in parents:
                    return result
        return None


class TournamentSelection:
    """Izvuče k nasumičnih jedinki i vrati onu s najvećom ocjenom."""

    def __init__(self, rng: random.Random | None = None, k: int = 2):
        self.rng = rng or random.Random()
        self.k = k

    def select(self, individuals: list[Individual]) -> Individual:
        contenders = self.rng.sample(individuals, min(self.k, len(individuals)))
        return max(contenders, key=lambda i: i.rating)