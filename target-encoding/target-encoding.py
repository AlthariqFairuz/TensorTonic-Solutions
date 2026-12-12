def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    sum, count = {}, {}
    
    for cat, y in zip(categories, targets):
        sum[cat] = sum.get(cat, 0) + y  # track cat - score pair
        count[cat] = count.get(cat, 0) + 1  # track occurence

    return [sum[cat] / count[cat] for cat in categories]
