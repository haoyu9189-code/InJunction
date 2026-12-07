import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import final_eval  # noqa: E402


def _write_class(folder, name, centre, n, rng, width=50):
    dist = np.tile(np.linspace(0, 2, width), (n, 1))
    cond = centre + rng.normal(0, 0.1, (n, width))
    np.savez(os.path.join(folder, f"{name}.npz"), distance_array=dist, conductance_array=cond,
             length_array=np.full(n, 1.0), additional_length=n)


def test_true_partition_beats_merges_and_splits(tmp_path):
    rng = np.random.default_rng(0)
    for name, centre in (("A", -3.0), ("B", -4.5), ("C", -6.0)):
        _write_class(tmp_path, name, centre, 60, rng)
    dist, cond, length, labels, names = final_eval.load_class_folder(str(tmp_path))
    assert names == ["A", "B", "C"]
    assert cond.shape == (180, 50) and np.bincount(labels).tolist() == [60, 60, 60]

    rows, ari = final_eval.evaluate_partition(cond, labels, names)
    final = rows[0]
    assert final[0] == "final" and final[1] == 3
    for name, k, ch, sil, db in rows[1:]:
        assert ch < final[2], name
        assert sil < final[3], name
        assert db > final[4], name
    assert all(v > 0.99 for v in ari.values())

    png = final_eval.save_report(str(tmp_path / "out"), cond, labels, names, rows, ari)
    assert os.path.exists(png)
    assert os.path.exists(tmp_path / "out" / "final_partition_metrics.png")
    assert os.path.exists(tmp_path / "out" / "final_partition_metrics.csv")


def test_rejects_single_file_and_mismatched_shapes(tmp_path):
    rng = np.random.default_rng(1)
    _write_class(tmp_path, "A", -3.0, 10, rng)
    with pytest.raises(ValueError, match="at least two"):
        final_eval.load_class_folder(str(tmp_path))
    _write_class(tmp_path, "B", -5.0, 10, rng, width=40)
    with pytest.raises(ValueError, match="shapes"):
        final_eval.load_class_folder(str(tmp_path))
