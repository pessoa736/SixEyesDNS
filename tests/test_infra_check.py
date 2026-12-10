"""Lista de nomes no formato de infraestrutura real (source.infra_check)."""

from source.features import normalize_domain
from source.infra_check import CATEGORIES, INFRA, check_list


def test_list_is_valid_unique_and_categorized() -> None:
    check_list()
    assert {category for category, _, _ in INFRA} == set(CATEGORIES)


def test_list_has_names_longer_than_the_tranco_test() -> None:
    # O teste do v3 quase não tem nome com subdomínio: a lista precisa deles.
    names = [normalize_domain(domain) for _, _, domain in INFRA]
    assert sum(name.count(".") >= 2 for name in names) >= 20
