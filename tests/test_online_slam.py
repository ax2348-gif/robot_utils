"""Replay geometry only. No robot connection or local atlas needed."""

import json

import numpy as np
import pytest

from robot_utils.frontend.slam.online import OnlineMap, optimize
from robot_utils.frontend.slam.registration import rel, tf


def world():
    rng = np.random.default_rng(77)
    a = rng.uniform(-np.pi, np.pi, 550)
    return np.c_[rng.uniform([-1, -1, 0.2], [1, 1, 1.45], (len(a), 3)), np.cos(a), np.sin(a), np.zeros(len(a))]


def anchored():
    atlas = world()
    extra = atlas[:20].copy()
    extra[:, 0] += 3.0
    visible = np.vstack([atlas, extra])
    graph = OnlineMap(atlas, seed=[0.07, -0.08, 0.02])
    for i in range(4):
        pose = np.array([0.14 * i, 0.015 * i, 0.03 * i])
        scan = tf(visible, rel(pose, np.zeros(3)))
        assert graph.ingest(i, 1, pose, scan)
        if i < 3:
            assert not graph.status()["aligned"] and len(graph.additions()) == 0
    assert graph.status()["aligned"]
    np.testing.assert_allclose(graph.x[-1], pose, atol=0.005)
    return graph


def test_candidate_export(tmp_path):
    g = anchored()
    out = tmp_path / "map.npz"
    assert g.save(out) > 0
    with np.load(out, allow_pickle=False) as obj:
        assert json.loads(str(obj["status"]))["aligned"]
        assert obj["added_xyz_normals"][:, 0].min() > 1.9
        assert (obj["anchors"] == [0, 3]).all()
    with pytest.raises(FileExistsError):
        g.save(out)


@pytest.mark.parametrize("change", ["epoch", "clock", "gap", "jump", "pickup", "empty", "nan"])
def test_loss_quarantines_everything(change):
    g = anchored()
    stamp, epoch, pose, cloud = 4, 1, g.raw[-1].copy(), g.scans[-1].copy()
    if change == "epoch":
        epoch += 1
    if change == "clock":
        stamp = 3
    if change == "gap":
        stamp = 80
    if change == "jump":
        pose[0] += 1
    if change == "pickup":
        cloud[:, 1] += 4
    if change == "empty":
        cloud = cloud[:0]
    if change == "nan":
        pose[0] = np.nan
    assert not g.ingest(stamp, epoch, pose, cloud)
    assert g.lost and not g.status()["aligned"] and not len(g.additions())
    assert not g.ingest(5, 1, g.raw[-1], g.scans[-1])


def test_stationary_views_are_not_independent():
    a = world()
    g = OnlineMap(a)
    assert g.ingest(0, 0, np.zeros(3), a)
    for i in range(1, 75):
        assert not g.ingest(i, 0, np.zeros(3), a)
    assert len(g.scans) == 1 and not g.anchors and not g.lost


def test_graph_updates_old_pose_and_resists_outlier():
    x = [np.zeros(3), np.array([0.1, 0.0, 0.0]), np.array([1.0, 0.0, 0.02])]
    info = np.eye(3) * 1e4
    edges = [
        (0, 1, np.zeros(3), info, False),
        (1, 2, np.array([1.0, 0.0, 0.0]), info, False),
        (0, 2, np.array([1.03, 0.0, 0.0]), info, True),
        (0, 2, np.array([-5.0, 0.0, 0.0]), info, True),
    ]
    p = optimize(x, edges)
    assert 0 < p[1][0] < 0.02 and 1.01 < p[2][0] < 1.03


def test_rejected_map_jump():
    g = anchored()
    g._anchor(4, g.x[-1] + [0.25, 0, 0])
    assert g.lost and not len(g.additions())
