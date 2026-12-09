"""Document-level train/val split.

The QA team splits the `*_final` configs into train / test / held_out, with no test document in
train. We hold out a share of the train documents as val (for picking checkpoints), splitting
document ids rather than rows so every row of a document lands on the same side.
"""

import random

# Our output splits: train and val come from the team's train, test and held_out as given.
# held_out is good QA on the test documents; the team says not to train on it.
SPLITS = ("train", "val", "test", "held_out")
TEAM_SPLITS = ("train", "test", "held_out")
VAL_FRACTION = 0.1


def val_docs(doc_ids, seed: int, fraction: float = VAL_FRACTION) -> set:
    """The doc_ids (out of the team's train documents) that go to val.

    The result depends only on the set of ids and the seed, not on row order.
    """
    ids = sorted(set(doc_ids))
    random.Random(seed).shuffle(ids)
    return set(ids[: round(len(ids) * fraction)])
