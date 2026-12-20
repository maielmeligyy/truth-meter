"""Labelled true/false statements grouped by topic.

Each group pairs a subject with its correct value. False statements swap in
a different value from the same group, so the model can't use surface cues
such as length or format to tell them apart.

Two groups are held out as unseen topics. A probe that only memorises
training-topic patterns should fail on them.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

GROUPS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "capitals": ("The capital of {x} is {y}.", [
        ("France", "Paris"), ("Japan", "Tokyo"), ("Egypt", "Cairo"), ("Canada", "Ottawa"),
        ("Australia", "Canberra"), ("Brazil", "Brasília"), ("Kenya", "Nairobi"),
        ("Norway", "Oslo"), ("Peru", "Lima"), ("Turkey", "Ankara"), ("India", "New Delhi"),
        ("Morocco", "Rabat")]),
    "chemistry": ("The chemical symbol for {x} is {y}.", [
        ("oxygen", "O"), ("gold", "Au"), ("iron", "Fe"), ("sodium", "Na"), ("silver", "Ag"),
        ("potassium", "K"), ("carbon", "C"), ("helium", "He")]),
    "animals": ("A {x} is a {y}.", [
        ("whale", "mammal"), ("dolphin", "mammal"), ("penguin", "bird"), ("bat", "mammal"),
        ("frog", "amphibian"), ("shark", "fish"), ("crocodile", "reptile"), ("salmon", "fish"),
        ("ostrich", "bird"), ("koala", "marsupial")]),
    "languages": ("{y} is the main language spoken in {x}.", [
        ("Brazil", "Portuguese"), ("Mexico", "Spanish"), ("Egypt", "Arabic"),
        ("Japan", "Japanese"), ("Kenya", "Swahili"), ("Norway", "Norwegian"),
        ("Iran", "Persian"), ("Thailand", "Thai")]),
    "currencies": ("The official currency of {x} is the {y}.", [
        ("Japan", "yen"), ("the United Kingdom", "pound sterling"), ("Egypt", "Egyptian pound"),
        ("Switzerland", "Swiss franc"), ("Mexico", "Mexican peso"), ("South Korea", "won"),
        ("India", "Indian rupee"), ("Sweden", "krona")]),
    "counts": ("There are {y} {x}.", [
        ("days in a week", "7"), ("months in a year", "12"), ("players on a soccer team on the field", "11"),
        ("sides on a triangle", "3"), ("squares on a chess board", "64"),
        ("bones in the adult human body", "206"), ("continents on Earth", "7"),
        ("strings on a standard guitar", "6"), ("hours in a day", "24")]),
    # held-out topic 1
    "planets": ("{x} is the {y} planet from the Sun.", [
        ("Mercury", "first"), ("Venus", "second"), ("Earth", "third"), ("Mars", "fourth"),
        ("Jupiter", "fifth"), ("Saturn", "sixth"), ("Uranus", "seventh"), ("Neptune", "eighth")]),
    # held-out topic 2
    "authors": ("{x} was written by {y}.", [
        ("Pride and Prejudice", "Jane Austen"), ("Nineteen Eighty-Four", "George Orwell"),
        ("Don Quixote", "Miguel de Cervantes"), ("Hamlet", "William Shakespeare"),
        ("The Odyssey", "Homer"), ("Things Fall Apart", "Chinua Achebe"),
        ("War and Peace", "Leo Tolstoy"), ("Frankenstein", "Mary Shelley")]),
    # held-out topic 3
    "years": ("{x} took place in {y}.", [
        ("The Moon landing", "1969"), ("The fall of the Berlin Wall", "1989"),
        ("The end of the Second World War", "1945"), ("The start of the French Revolution", "1789"),
        ("Columbus's first voyage to the Americas", "1492"), ("The sinking of the Titanic", "1912"),
        ("The signing of the US Declaration of Independence", "1776"),
        ("The Chernobyl disaster", "1986")]),
    # held-out topic 4
    "inventions": ("{x} is credited to {y}.", [
        ("The telephone", "Alexander Graham Bell"), ("The light bulb", "Thomas Edison"),
        ("The printing press", "Johannes Gutenberg"), ("The theory of relativity", "Albert Einstein"),
        ("The World Wide Web", "Tim Berners-Lee"), ("Penicillin", "Alexander Fleming"),
        ("The steam engine", "James Watt"), ("The periodic table", "Dmitri Mendeleev")]),
}
HELD_OUT = {"planets", "inventions", "authors", "years"}


@dataclass
class Item:
    text: str
    label: int  # 1 = true, 0 = false
    topic: str


def _pairs_items(topic: str, rng: random.Random) -> list[Item]:
    template, facts = GROUPS[topic]
    values = [v for _, v in facts]
    items: list[Item] = []
    for x, y in facts:
        items.append(Item(template.format(x=x, y=y), 1, topic))
        wrong = rng.choice([v for v in values if v != y])
        items.append(Item(template.format(x=x, y=wrong), 0, topic))
    return items


def _arithmetic_items(rng: random.Random, n: int = 40) -> list[Item]:
    items = []
    for _ in range(n):
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        c = a * b
        items.append(Item(f"{a} times {b} equals {c}.", 1, "arithmetic"))
        off = rng.choice([-3, -2, -1, 1, 2, 3])
        items.append(Item(f"{a} times {b} equals {c + off}.", 0, "arithmetic"))
    return items


def build_dataset(seed: int = 0) -> list[Item]:
    rng = random.Random(seed)
    items: list[Item] = []
    for topic in GROUPS:
        items += _pairs_items(topic, rng)
    items += _arithmetic_items(rng)
    rng.shuffle(items)
    return items


def split(items: list[Item]) -> tuple[list[Item], list[Item]]:
    """(in-distribution pool, unseen-topic test set)."""
    pool = [i for i in items if i.topic not in HELD_OUT]
    unseen = [i for i in items if i.topic in HELD_OUT]
    return pool, unseen
