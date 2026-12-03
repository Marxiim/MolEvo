from rdkit import Chem
from rdkit.Chem import Descriptors

from .ea.engine import GeneticAlgorithm


def fake_rating(smiles: str) -> float:
    """Lažni 'čovjek': voli molekule mase oko 300."""
    mw = Descriptors.MolWt(Chem.MolFromSmiles(smiles))
    return max(0.0, 10 - abs(mw - 300) / 30)


if __name__ == "__main__":
    ga = GeneticAlgorithm(pop_size=8, seed=1)
    pop = ga.initial_population()
    for _ in range(10):
        for ind in pop.unrated():
            ind.rating = fake_rating(ind.smiles)
        print(f"gen {pop.generation:2d}  best {pop.best().rating:5.2f}  "
              f"mean {pop.mean_rating():5.2f}  {pop.best().smiles}")
        pop = ga.next_generation(pop)