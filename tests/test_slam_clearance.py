import numpy as np
import pytest
from robot_utils.frontend.slam.clearance import WindowGrid, HALF, CORNER, Refused, arc


def test_tight_aisle_uses_straight_square_and_relaxes_preference():
    base = np.ones((40, 100), int)
    base[16:24, :] = 0
    grid = WindowGrid(base, np.zeros(2), .06)
    a, b = np.array([.6,1.2]), np.array([5.4,1.2])
    path = grid.route(a,b,0.,.15,0.)
    assert grid.gap(path,0.)[0] == pytest.approx(.24-HALF)
    assert grid.safe(path,0.)
    assert not grid.safe(path,np.pi/4)
    assert not grid.safe(path[:2],0.,pivot=True)
    with pytest.raises(Refused):
        grid.route(a,b,np.pi/2,.15,0.)


def test_two_passages():
    base = np.zeros((100,120),int)
    base[:,55:65] = 100
    base[34:46,55:65] = 0
    base[65:85,55:65] = 0
    grid = WindowGrid(base, np.zeros(2), .06)
    a, b = np.array([1.,2.4]), np.array([6.,2.4])
    short = grid.route(a,b,0.,.05,0.)
    assert arc(short)[-1] == pytest.approx(5)
    assert grid.gap(short,0.)[0] == pytest.approx(.36-HALF)
    wide = grid.route(a,b,0.,.5,0.)
    assert wide[:,1].max() > 4
    assert grid.gap(wide,0.)[0] == pytest.approx(.60-HALF,abs=.001)
    assert grid.safe(wide,0.)
    assert grid.cost(wide,2.) > grid.cost(wide,0.)
    base[34:46,55:65] = -1
    base[65:85,55:65] = -1
    with pytest.raises(Refused):
        WindowGrid(base,np.zeros(2),.06).route(a,b,0.,0.,0.)


def test_offset_approach_to_narrow_aisle():
    base = np.zeros((90, 120), int)
    base[:,45:75] = 100
    base[41:49,45:75] = 0
    grid = WindowGrid(base, np.zeros(2), .06)
    from robot_utils.frontend.slam.lidar import local_window, motion_window, headings
    grid.lead_m, _ = motion_window(dict(max_speed=.3, max_accel=.5, max_jerk=2., max_distance=3.))
    start, target = np.array([1.2,1.2]), np.array([6.,4.2])
    path = grid.route(start, target, 0., .1, 0.)
    assert grid.gap(path,0.)[0] == pytest.approx(.24-HALF, abs=.0001)
    assert np.allclose(path[(path[:,0]>=2.7)&(path[:,0]<=4.5),1], 2.7)
    assert grid.safe(path,0.)
    angles, _ = headings(path,0.)
    for i,xy in enumerate(path[:-1]):
        pose = np.r_[xy,angles[max(0,i-1)]]
        _,window,yaw = local_window(path,pose,i,grid.lead_m)
        assert grid.safe(window,pose[2],commanded=yaw)
