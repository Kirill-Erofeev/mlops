from preprocess import HEADERS, clean_text, merge_offers, parse_offer


def cells(description):
    values = [
        "/card/sale__flat__7",
        "4-комн.",
        "75,2 м²",
        "5/8 эт.",
        "15 000 000 ₽",
        description,
        "Москва",
    ]
    return dict(zip(HEADERS.values(), values, strict=True))


def test_keep_filled_description_and_parse_numbers():
    for order in [("", "балкон"), ("балкон", "")]:
        offers, seen, invalid = merge_offers(map(cells, order))
        assert (seen, invalid) == (2, 0)
        assert offers == [
            dict(
                id="7",
                area=75.2,
                rooms=4,
                floor=5,
                total_floors=8,
                price=15000000,
                description="балкон",
            )
        ]


def test_reject_invalid_floor_or_other_region():
    assert parse_offer({**cells(""), HEADERS["floor"]: "9/8 эт."}) is None
    assert parse_offer({**cells(""), HEADERS["location"]: "Московская область"}) is None


def test_contact_filter():
    assert clean_text("метро test@example.invalid https://example.org 1234567890") == "метро"
