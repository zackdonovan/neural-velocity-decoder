import unittest
import numpy as np
from demo import row_keys


class RowIdentity(unittest.TestCase):
    def test_rotated_trial_identity_with_unchanged_times(self):
        trials = [dict(trial_id=i, source_trial_row=i, valid_target_bins=[6],
                       maze_id=1, trial_version=0) for i in [9, 11]]
        data = dict(trial_id=[9, 11], source_trial_row=[9, 11], bin_index=[6, 6],
                    bin_end=np.array([2., 4.]))
        self.assertEqual(row_keys(data, trials), [(1, 0, 6)]*2)
        data["trial_id"] = [11, 9]
        with self.assertRaisesRegex(ValueError, "identity"):
            row_keys(data, trials)
