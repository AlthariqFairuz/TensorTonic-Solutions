def random_forest_vote(predictions: list) -> list:
    """
    Returns the majority-vote label for every sample.
    """
    # Write code here
    n_trees = len(predictions)
    n_samples = len(predictions[0])
    res = []
    for i in range(n_samples):
        curr_sample = {}
        for j in range(n_trees):
            pred = predictions[j][i]
            curr_sample[pred] = curr_sample.get(pred, 0) + 1
        mx = max(curr_sample.values())
        res.append(min(val for val, count in curr_sample.items() if count == mx))

    return res