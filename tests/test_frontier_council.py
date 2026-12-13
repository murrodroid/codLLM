from dataclasses import replace

import numpy as np
import pandas as pd

from codllm.config import Config
from codllm.evaluation.splitting import grouped_split, validate_group_integrity


def test_three_council_members_share_sealed_partitions():
    frame = pd.DataFrame({
        "row_uid": [f"r{i:05}" for i in range(4000)],
        "source_id": "archive",
        "record_id": (np.arange(4000) // 2).astype(str),
        "cod_key": (np.arange(4000) // 4).astype(str),
    })
    cfg = Config(evaluation_protocol="cod", train_size=.94, val_size=.025,
                 test_size=.025, council_calibration_size=.01, data_seed=777)
    members = []
    for member in (1, 2, 3):
        model = replace(cfg, council_member=member, seed=776 + member)
        splits = grouped_split(frame.sample(frac=1, random_state=member), model)
        validate_group_integrity(splits, model)
        parts = [set(part.row_uid) for part in (splits.train, splits.val, splits.calibration, splits.test)]
        assert [len(part) for part in parts] == [3760, 100, 40, 100]
        assert set.union(*parts) == set(frame.row_uid)
        for previous in members:
            assert previous[2:] == parts[2:]
            assert previous[1] <= parts[0] and parts[1] <= previous[0]
        members.append(parts)
