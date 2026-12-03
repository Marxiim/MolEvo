from __future__ import annotations

import random

from ..chem.conformer import smiles_to_sdf
from ..chem.fragments import SEED_MOLECULES
from ..chem.molecule import canonical
from .individual import Individual
from .operators import Crossover, Mutation, TournamentSelection
from .population import Population


class GeneticAlgorithm:
    """Jednokriterijski GA koji radi korak po korak.

    Ne zove fitness funkciju sam: stane i čeka da se populaciji postave ocjene
    (od čovjeka), pa se pozove next_generation().
    """

    def __init__(
        self,
        pop_size: int = 8,
        n_elite: int = 2,
        crossover_rate: float = 0.6,
        mutation_rate: float = 0.8,
        seed: int | None = None,
        seed_smiles: list[str] | None = None,
        max_heavy_atoms: int = 40,
    ):
        self.pop_size = pop_size
        self.n_elite = n_elite
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.seed_smiles = seed_smiles or SEED_MOLECULES
        self.rng = random.Random(seed)
        self.mutation = Mutation(self.rng, max_heavy_atoms)
        self.crossover = Crossover(self.rng, max_heavy_atoms)
        self.selection = TournamentSelection(self.rng, k=2)
        self.history: list[dict] = []

    # --- pomoćne metode ---
    def _make_individual(self, smiles, generation, parents=()):
        smiles = canonical(smiles)
        if smiles is None:
            return None
        sdf = smiles_to_sdf(smiles)
        if sdf is None:                     # ne može se složiti u 3D -> odbaci
            return None
        return Individual(smiles, sdf=sdf, generation=generation, parents=tuple(parents))

    def _newcomer(self, seen: set[str], generation: int):
        """Nova jedinka: mutacija nasumične početne molekule."""
        for _ in range(50):
            smi = self.mutation.mutate(self.rng.choice(self.seed_smiles))
            if smi and smi not in seen:
                ind = self._make_individual(smi, generation)
                if ind:
                    return ind
        return None

    def _record(self, pop: Population) -> None:
        best = pop.best()
        self.history.append({
            "generation": pop.generation,
            "best": best.rating,
            "mean": pop.mean_rating(),
            "best_smiles": best.smiles,
        })

    # --- glavno sučelje ---
    def initial_population(self) -> Population:
        individuals, seen = [], set()
        starters = self.rng.sample(self.seed_smiles, min(self.pop_size, len(self.seed_smiles)))
        for smi in starters:
            ind = self._make_individual(smi, 0)
            if ind and ind.smiles not in seen:
                seen.add(ind.smiles)
                individuals.append(ind)
        while len(individuals) < self.pop_size:
            ind = self._newcomer(seen, 0)
            if ind is None:
                break
            seen.add(ind.smiles)
            individuals.append(ind)
        return Population(individuals, generation=0)

    def next_generation(self, pop: Population) -> Population:
        ranked = pop.sorted_by_rating()       # baca grešku ako nešto nije ocijenjeno
        self._record(pop)
        gen = pop.generation + 1

        # elitizam: najbolji prelaze dalje (zadržavaju ocjenu, ne ocjenjuju se ponovno)
        children = [
            Individual(i.smiles, i.rating, i.sdf, i.generation, i.parents)
            for i in ranked[: self.n_elite]
        ]
        seen = {c.smiles for c in children}

        attempts = 0
        while len(children) < self.pop_size and attempts < 500:
            attempts += 1
            p1, p2 = self.selection.select(ranked), self.selection.select(ranked)
            smi, parents = p1.smiles, (p1.smiles,)
            if self.rng.random() < self.crossover_rate and p1.smiles != p2.smiles:
                crossed = self.crossover.cross(p1.smiles, p2.smiles)
                if crossed:
                    smi, parents = crossed, (p1.smiles, p2.smiles)
            if self.rng.random() < self.mutation_rate or smi in seen:
                mutated = self.mutation.mutate(smi)
                if mutated:
                    smi = mutated
            if smi in seen:
                continue
            ind = self._make_individual(smi, gen, parents)
            if ind and ind.smiles not in seen:
                seen.add(ind.smiles)
                children.append(ind)

        while len(children) < self.pop_size:   # rezerva ako operatori zakažu
            ind = self._newcomer(seen, gen)
            if ind is None:
                break
            seen.add(ind.smiles)
            children.append(ind)

        return Population(children, generation=gen)