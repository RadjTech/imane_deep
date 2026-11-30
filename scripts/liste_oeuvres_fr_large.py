#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Liste des œuvres du corpus élargi « français plus large » (C12, PLAN_ECHELLE.md).

Règles : auteurs morts AVANT 1910 (vérifiés un par un), œuvres originales françaises
(pas de traductions), prose (pas de poésie, pas de théâtre), variété de genres :
romans, essais, histoire, sciences, voyages, XVIIIᵉ siècle (part modérée).

Format : (auteur, année_de_mort, titre wikisource, [titres alternatifs]).
Les deux auteurs de TEST (Erckmann-Chatrian, Barbey d'Aurevilly) sont dans
TEST_OEUVRES et ne doivent JAMAIS entrer dans le corpus d'entraînement.

Le collecteur (scripts/collecteur_echelle.py) essaie les titres dans l'ordre
(titre_resolu + sous_pages gèrent hubs, tomes et redirections) ; les échecs sont
consignés et corrigés par vagues — aucun titre inventé.
"""

# (auteur, mort, titre, [alternatives]) — corpus d'ENTRAÎNEMENT
OEUVRES = [
    # --- romans (déjà 14 dans fr1m, élargissement) ---
    ("Balzac", 1850, "Le Cousin Pons"),
    ("Balzac", 1850, "La Peau de chagrin"),
    ("Balzac", 1850, "Le Colonel Chabert"),
    ("Balzac", 1850, "Ursule Mirouët"),
    ("Balzac", 1850, "Le Médecin de campagne"),
    ("Flaubert", 1880, "Salammbô"),
    ("Flaubert", 1880, "L'Éducation sentimentale"),
    ("Flaubert", 1880, "Un cœur simple"),
    ("Hugo", 1885, "Les Misérables", ["Les Misérables/Tome 1"]),
    ("Hugo", 1885, "L'Homme qui rit"),
    ("Hugo", 1885, "Claude Gueux"),
    ("Dumas", 1870, "Les Trois Mousquetaires"),
    ("Dumas", 1870, "Le Comte de Monte-Cristo", ["Le Comte de Monte-Cristo/Tome 1"]),
    ("Dumas", 1870, "Vingt ans après"),
    ("Dumas", 1870, "La Dame de Monsoreau"),
    ("Zola", 1902, "L'Assommoir"),
    ("Zola", 1902, "Au Bonheur des Dames"),
    ("Zola", 1902, "La Curée"),
    ("Zola", 1902, "Le Ventre de Paris"),
    ("Zola", 1902, "La Bête humaine"),
    ("Zola", 1902, "Nana"),
    ("Zola", 1902, "Pot-Bouille"),
    ("Zola", 1902, "Une page d'amour"),
    ("Maupassant", 1893, "Une vie"),
    ("Maupassant", 1893, "Mont-Oriol"),
    ("Maupassant", 1893, "Fort comme la mort"),
    ("Maupassant", 1893, "Notre cœur"),
    ("Maupassant", 1893, "Boule de Suif"),
    ("Verne", 1905, "Michel Strogoff"),
    ("Verne", 1905, "Les Enfants du capitaine Grant", ["Les Enfants du capitaine Grant/Tome 1"]),
    ("Verne", 1905, "Robur-le-Conquérant"),
    ("Verne", 1905, "Le Château des Carpathes"),
    ("Verne", 1905, "César Cascabel"),
    ("Sand", 1876, "Consuelo", ["Consuelo/Tome 1"]),
    ("Sand", 1876, "Le Meunier d'Angibault"),
    ("Sand", 1876, "Jeanne"),
    ("Daudet", 1897, "Le Nabab"),
    ("Daudet", 1897, "Fromont jeune et Risler aîné"),
    ("Daudet", 1897, "Jack"),
    ("Stendhal", 1842, "La Chartreuse de Parme"),
    ("Stendhal", 1842, "Lucien Leuwen"),
    ("Vallès", 1885, "L'Enfant"),
    ("Vallès", 1885, "Le Bachelier"),
    ("Vallès", 1885, "L'Insurgé"),
    ("Sue", 1857, "Le Juif errant", ["Le Juif errant/Tome 1"]),
    ("Sue", 1857, "Les Mystères de Paris", ["Les Mystères de Paris/Tome 1"]),
    ("Féval", 1887, "Le Bossu"),
    ("Ponson du Terrail", 1871, "Les Exploits de Rocambole", ["Rocambole"]),
    ("Gaboriau", 1873, "L'Affaire Lerouge"),
    ("Gaboriau", 1873, "Le Dossier n° 113"),
    ("Gautier", 1872, "Le Capitaine Fracasse"),
    ("Gautier", 1872, "Voyage en Espagne"),
    ("Gautier", 1872, "Histoire du romantisme"),
    ("Murger", 1861, "Scènes de la vie de bohème"),
    ("Cahun", 1900, "Les Aventures du capitaine Mago"),
    ("Schwob", 1905, "Vies imaginaires"),
    # --- essais, philosophie, critique ---
    ("Taine", 1893, "Les Origines de la France contemporaine", ["Les Origines de la France contemporaine/Tome 1", "L'Ancien Régime"]),
    ("Taine", 1893, "Philosophie de l'art"),
    ("Taine", 1893, "Voyage en Italie", ["Voyage en Italie/Tome 1"]),
    ("Taine", 1893, "Notes sur l'Angleterre"),
    ("Taine", 1893, "De l'idéal dans l'art"),
    ("Renan", 1892, "Vie de Jésus"),
    ("Renan", 1892, "Souvenirs d'enfance et de jeunesse"),
    ("Renan", 1892, "Prière sur l'Acropole"),
    ("Guizot", 1874, "Histoire générale de la civilisation en Europe"),
    ("Guizot", 1874, "Histoire de la civilisation en France", ["Histoire de la civilisation en France/Tome 1"]),
    ("Thiers", 1877, "Histoire de la Révolution française", ["Histoire de la Révolution française/Tome 1"]),
    ("Mignet", 1884, "Histoire de la Révolution française"),
    ("Tocqueville", 1859, "De la démocratie en Amérique", ["De la démocratie en Amérique/Tome 1"]),
    ("Tocqueville", 1859, "L'Ancien Régime et la Révolution"),
    ("Fustel de Coulanges", 1889, "La Cité antique"),
    ("Sainte-Beuve", 1869, "Port-Royal", ["Port-Royal/Tome 1"]),
    ("Sainte-Beuve", 1869, "Causeries du lundi", ["Causeries du lundi/Tome 1"]),
    ("Proudhon", 1865, "Qu'est-ce que la propriété ?"),
    ("Proudhon", 1865, "Du principe fédératif"),
    ("Proudhon", 1865, "Les Confessions d'un révolutionnaire"),
    ("Comte", 1857, "Discours sur l'esprit positif"),
    ("Cournot", 1877, "Souvenirs"),
    ("Guyau", 1888, "Esquisse d'une morale sans obligation ni sanction"),
    ("Blanqui", 1881, "L'Éternité par les astres"),
    # --- histoire, sciences, voyages, nature ---
    ("Michelet", 1874, "Histoire de la Révolution française", ["Histoire de la Révolution française/Tome 1"]),
    ("Michelet", 1874, "L'Oiseau"),
    ("Michelet", 1874, "La Mer"),
    ("Claude Bernard", 1878, "Introduction à l'étude de la médecine expérimentale"),
    ("Cuvier", 1832, "Discours sur les révolutions de la surface du globe"),
    ("Arago", 1853, "Astronomie populaire", ["Astronomie populaire/Tome 1"]),
    ("Reclus", 1905, "La Terre", ["La Terre/Tome 1"]),
    ("Reclus", 1905, "Histoire d'une montagne"),
    # --- XVIIIe siècle (part modérée, prose) ---
    ("Lesage", 1747, "Gil Blas", ["Gil Blas/Tome 1"]),
    ("Prévost", 1763, "Histoire du Chevalier des Grieux et de Manon Lescaut"),
    ("Voltaire", 1778, "Candide"),
    ("Voltaire", 1778, "Zadig"),
    ("Voltaire", 1778, "Lettres philosophiques"),
    ("Diderot", 1784, "Jacques le fataliste et son maître"),
    ("Diderot", 1784, "Le Neveu de Rameau"),
    ("Rousseau", 1778, "Du contrat social"),
    ("Rousseau", 1778, "Les Confessions", ["Les Confessions/Tome 1"]),
    ("Rousseau", 1778, "Rêveries du promeneur solitaire"),
    ("Laclos", 1803, "Les Liaisons dangereuses"),
    ("Bernardin de Saint-Pierre", 1814, "Paul et Virginie"),
    ("Chateaubriand", 1848, "Atala"),
    ("Chateaubriand", 1848, "René"),
    ("Chateaubriand", 1848, "Le Génie du christianisme", ["Le Génie du christianisme/Tome 1"]),
    ("Chateaubriand", 1848, "Mémoires d'outre-tombe", ["Mémoires d'outre-tombe/Tome 1"]),
    ("Constant", 1830, "Adolphe"),
    ("Constant", 1830, "De l'esprit de conquête et de l'usurpation"),
    ("Vigny", 1863, "Cinq-Mars"),
    ("Vigny", 1863, "Servitude et grandeur militaires"),
    ("Musset", 1857, "La Confession d'un enfant du siècle"),
    ("Nerval", 1855, "Aurélia"),
    ("Nerval", 1855, "Les Filles du feu"),
    ("Nerval", 1855, "Voyage en Orient", ["Voyage en Orient/Tome 1"]),
    ("Lamartine", 1869, "Les Confidences"),
    ("Bougainville", 1811, "Voyage autour du monde"),
    ("Caillié", 1838, "Journal d'un voyage à Tombouctou et à Jenné"),
    ("Volney", 1820, "Les Ruines, ou méditations sur les révolutions des empires"),
    ("Volney", 1820, "Voyage en Égypte et en Syrie"),
    ("Staël", 1817, "Corinne", ["Corinne/Tome 1"]),
]

# (auteur, mort, titre, [alternatives]) — jeu de TEST : auteurs ABSENTS du corpus
# d'entraînement ci-dessus, JAMAIS mélangés (comme Huysmans/About dans C7).
TEST_OEUVRES = [
    ("Erckmann-Chatrian", 1899, "Le Conscrit de 1813"),
    ("Erckmann-Chatrian", 1899, "Madame Thérèse"),
    ("Barbey d'Aurevilly", 1889, "Les Diaboliques"),
    ("Barbey d'Aurevilly", 1889, "Un prêtre marié"),
]


def verifie():
    """Garde-fou : personne n'est mort après 1910 ; pas d'auteur de test dans le corpus."""
    probleme = []
    for liste, nom in ((OEUVRES, "corpus"), (TEST_OEUVRES, "test")):
        for e in liste:
            auteur, mort = e[0], e[1]
            if mort > 1910:
                probleme.append(f"{nom} : {auteur} (mort {mort} > 1910)")
    entrainement = {e[0] for e in OEUVRES}
    test = {e[0] for e in TEST_OEUVRES}
    chevauchement = entrainement & test
    if chevauchement:
        probleme.append(f"auteurs à la fois dans le corpus et le test : {chevauchement}")
    return probleme


if __name__ == "__main__":
    pb = verifie()
    print(f"{len(OEUVRES)} œuvres de corpus, {len(TEST_OEUVRES)} de test")
    print("garde-fou :", "✔ (aucun mort après 1910, test séparé)" if not pb else pb)
