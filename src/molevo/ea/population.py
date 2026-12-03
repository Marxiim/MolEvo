from __future__ import annotations

from .individual import Individual


class Population:
    def __init__(self, individuals: list[Individual], generation: int = 0):
        self.individuals = individuals
        self.generation = generation

    def __len__(self) -> int:
        return len(self.individuals)

    def __iter__(self):
        return iter(self.individuals)

    def unrated(self) -> list[Individual]:
        return [i for i in self.individuals if not i.is_rated]

    def all_rated(self) -> bool:
        return not self.unrated()

    def sorted_by_rating(self) -> list[Individual]:
        if not self.all_rated():
            raise ValueError("Nisu sve molekule ocijenjene.")
        return sorted(self.individuals, key=lambda i: i.rating, reverse=True)

    def best(self) -> Individual:
        return self.sorted_by_rating()[0]

    def mean_rating(self) -> float:
        ranked = self.sorted_by_rating()
        return sum(i.rating for i in ranked) / len(ranked)