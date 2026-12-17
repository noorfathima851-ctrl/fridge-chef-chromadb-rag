from chef_compare import RecipeSuggestion, retrieve_matching_recipes

def test_semantic_retrieval_matches_dairy_and_oats():
    result = retrieve_matching_recipes("dairy and oats")
    assert "Curd Oats Bowl" in result

def test_exact_retrieval_matches_masala_toast():
    result = retrieve_matching_recipes("bread, boiled potato")
    assert "Midnight Mysore Masala Toast" in result

def test_out_of_domain_returns_no_match():
    result = retrieve_matching_recipes("chocolate, avocado, strawberry")
    assert result == "NO_MATCHING_RECIPE"

def test_pydantic_schema_validation():
    sample = RecipeSuggestion(
        dish_name="Midnight Mysore Masala Toast",
        ingredients_used=["bread", "boiled potato", "green chutney"],
        instructions="Mash potato and toast on bread.",
        source_note="Recipe found in the Recipe Book",
    )
    assert sample.dish_name == "Midnight Mysore Masala Toast"
    assert isinstance(sample.ingredients_used, list)
