def refine_search_space(search_space, llm_output):
    """
    Update search space with Gemini suggestions
    """
    search_space["units"] = llm_output.get("units", search_space["units"])
    search_space["dropout"] = llm_output.get("dropout", search_space["dropout"])
    return search_space
