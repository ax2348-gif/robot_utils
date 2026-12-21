"""Base-only clearance search for live navigation. Distances in metres."""

import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, distance_transform_cdt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree

from ...nodes.swerve.constants import FRAME
from .mapping import Grid, Refused, require
from .registration import rot, wrap
from .trajectory import arc, spline

HALF = FRAME / 2
CORNER = math.hypot(HALF, HALF)


def segment_gap(path, tree, box, radius):
    """Minimum gap from each swept disk segment to axis-aligned boxes or points."""
    a, b = path[:-1], path[1:]
    mid = (a + b) / 2
    length = np.linalg.norm(b - a, axis=1)
    nearest = tree.query(mid)[0]
    # Only boxes capable of improving the global minimum need exact checks.
    upper = nearest.min()
    lists = tree.query_ball_point(mid, upper + box * math.sqrt(2) + length / 2 + 1e-9)
    i = np.repeat(np.arange(len(a)), [len(v) for v in lists])
    centres = tree.data[np.concatenate(lists).astype(int)]
    u, v = a[i] - centres, b[i] - centres
    delta = v - u
    dd = np.maximum(np.sum(delta**2, axis=1), 1e-24)
    # Closest pair is an endpoint and a box face or a corner and the segment.
    closest = np.minimum(np.sum(np.maximum(abs(u)-box, 0)**2,axis=1),
                         np.sum(np.maximum(abs(v)-box, 0)**2,axis=1))
    for corner in ([(0, 0)] if not box else [(-box,-box), (-box,box), (box,-box), (box,box)]):
        rel = u - corner
        t = np.clip(-np.sum(rel * delta, axis=1) / dd, 0, 1)
        closest = np.minimum(closest, np.sum((rel + delta*t[:, None])**2, axis=1))
    # Intersections of long shortcut chords with box interiors.
    if box:
        with np.errstate(divide="ignore", invalid="ignore"):
            lo = np.divide(-box-u, delta, out=np.full_like(u,-np.inf), where=delta!=0)
            hi = np.divide(box-u, delta, out=np.full_like(u,np.inf), where=delta!=0)
        enter = np.maximum(np.minimum(lo,hi).max(axis=1), 0)
        leave = np.minimum(np.maximum(lo,hi).min(axis=1), 1)
        closest[(enter <= leave) & ~np.any((delta==0) & (abs(u)>box),axis=1)] = 0
    j = closest.argmin()
    return float(np.sqrt(closest[j]) - radius), int(i[j])


def sweep_gap(path, tree, box, initial, pivot=False, commanded=None):
    """Use the tighter of the corner sweep and yaw-bounded rectangular sweep."""
    disk = segment_gap(path, tree, box, CORNER)
    if pivot:
        return disk
    delta = path[-1] - path[0]
    yaw = math.atan2(delta[1], delta[0])
    angles = [yaw if initial is None else initial]
    if commanded is None:
        edges = np.diff(path, axis=0)
        moves = edges[np.linalg.norm(edges, axis=1)>1e-9]
        angles.extend(np.arctan2(moves[:,1], moves[:,0]))
    else:
        angles.append(commanded)
    spread = float(np.max(abs(wrap(np.asarray(angles)-yaw))))
    if spread >= math.pi/4:
        return disk
    half = HALF * (math.cos(spread)+math.sin(spread))
    axes = rot(yaw)
    positions = np.einsum("ij,kj->ik", path-path[0], axes)
    lower, upper = positions.min(axis=0), positions.max(axis=0)
    centre = path[0] + ((upper+lower)/2) @ axes
    extent = (upper-lower)/2 + half
    ids = tree.query_ball_point(centre, np.linalg.norm(extent) + tree.query(centre)[0] + box*math.sqrt(2))
    rel = tree.data[ids] - centre
    local = np.einsum('ij,kj->ik', rel, axes)
    # Separating axes for a rectangle and axis-aligned map cells.
    gaps = abs(local) - extent - box*abs(axes).sum(axis=1)
    other = abs(rel) - box - np.einsum("i,ij->j",extent,abs(axes))
    sep = np.maximum(gaps.max(axis=1), other.max(axis=1))
    # Vertex-to-face distances give the exact Euclidean gap for disjoint boxes.
    dist = np.full(len(ids), np.inf)
    for sign in ((1,1),(1,-1),(-1,1),(-1,-1)):
        d = np.maximum(abs(local + (box*np.array(sign)) @ axes.T) - extent, 0)
        e = np.maximum(abs(rel - (extent*sign) @ axes) - box, 0)
        dist = np.minimum(dist, np.minimum(np.linalg.norm(d,axis=1),np.linalg.norm(e,axis=1)))
    dist[sep <= 0] = sep[sep <= 0]
    j = dist.argmin()
    return max(disk, (float(dist[j]), int(np.argmin(np.linalg.norm(path - tree.data[ids[j]],axis=1)))))


def route_gap(path, tree, box, initial, pivot=False, commanded=None):
    whole = sweep_gap(path, tree, box, initial, pivot, commanded)
    if pivot or commanded is not None or len(path) < 3:
        return whole
    # Straight runs may go through slots narrower than the turning circle.
    # Reserve turning circles at each direction change, not along the runs.
    edges = np.diff(path, axis=0)
    angles = np.arctan2(edges[:,1], edges[:,0])
    cuts = np.flatnonzero(abs(wrap(np.diff(angles))) > 1e-8) + 1
    if not len(cuts):
        return whole
    points = path[cuts]
    # For each pivot compute clearance to the nearest map cell face.
    dist = tree.query(points)[0]
    ids = tree.query_ball_point(points, dist.min()+math.sqrt(2)*box+1e-9)
    rows = np.repeat(np.arange(len(points)), [len(xs) for xs in ids])
    delta = points[rows]-tree.data[np.concatenate(ids).astype(int)]
    spare = np.linalg.norm(np.maximum(abs(delta)-box,0),axis=1)-CORNER
    j = spare.argmin()
    best = float(spare[j]), int(cuts[rows[j]])
    if best[0] <= whole[0]+1e-9:
        return whole
    for a,b in zip(np.r_[0,cuts],np.r_[cuts,len(path)-1]):
        gap,i = sweep_gap(path[a:b+1], tree, box, initial if a==0 else None)
        best = min(best, (gap,int(a+i)))
        if best[0] <= whole[0]+1e-9:
            return whole
    return max(whole,best)


def bridges(turn, aligned, lead=0):
    """Join turnable vertices across uninterrupted straight-only spans."""
    ids = np.arange(turn.size).reshape(turn.shape)
    for t,a,n in ((turn,aligned,ids),(turn.T,aligned.T,ids.T)):
        starts = np.diff(t.astype(np.int8),axis=1)
        y,x = np.nonzero(starts==-1)
        y2,x2 = np.nonzero(starts==1)
        # Ignore the first entry and final exit on each scanline.
        use = (y[:-1]==y2[1:])
        y,x,end = y[:-1][use], x[:-1][use], x2[1:][use]+1
        bad = np.cumsum(~a,axis=1)
        keep = bad[y,end]==bad[y,x]
        y,x,end = y[keep],x[keep],end[keep]
        if lead:
            # Extend a straight crossing by one command window where the
            # adjacent room permits. Do not widen the required passage.
            for _ in range(lead):
                x -= t[y,x-1]
                end += t[y,end+1]
        yield n[y,x],n[y,end]


class WindowGrid(Grid):
    lead_m = 0.0

    def __init__(self, base, origin, resolution):
        super().__init__(base, origin, resolution)
        # Include the exterior. Only boundary cells can be closest to free space.
        blocked = np.pad(base != 0, 1, constant_values=True)
        boundary = blocked & cv2.dilate((~blocked).astype('uint8'), np.ones((3,3),np.uint8)).astype(bool)
        self.walls = cKDTree(self.world(np.argwhere(boundary)[:, ::-1]-1))
        self.obstacles = None

    def gap(self, path, initial=None, live=True, pivot=False, commanded=None):
        xy = self.index(path)
        if np.any(xy<0) or np.any(xy >= [self.w, self.h]):
            return -HALF, 0
        blocked = np.flatnonzero(self.base[xy[:,1],xy[:,0]] != 0)
        if len(blocked):
            return -HALF, int(blocked[0])
        wall = route_gap(path, self.walls, self.res/2, initial, pivot, commanded)
        if not live or self.obstacles is None:
            return wall
        return min(wall, route_gap(path, self.obstacles, 0, initial, pivot, commanded))

    def safe(self, path, initial, pivot=False, commanded=None):
        return self.gap(path, initial, live=False, pivot=pivot, commanded=commanded)[0] >= -1e-9

    def lattice(self):
        # Include cell edges and centres. The EDT is exact at these vertices
        # because every nearest point on an occupied box lies on this lattice.
        occupied = np.zeros((2*self.h+1, 2*self.w+1), np.uint8)
        occupied[1::2,1::2] = self.base != 0
        occupied = cv2.dilate(occupied, np.ones((3,3),np.uint8))
        occupied[[0,-1],:] = occupied[:,[0,-1]] = 1
        step = self.res/2
        gap = distance_transform_edt(occupied==0)*step - CORNER
        aligned = distance_transform_cdt(occupied==0, metric="chessboard")*step - HALF
        if self.obstacles is not None:
            y,x = np.where(aligned>=0)
            point_gap = self.obstacles.query(self.origin+np.c_[x,y]*step,p=np.inf)[0]-HALF
            aligned[y,x] = np.minimum(aligned[y,x],point_gap)
            y,x = np.where(gap>=0)
            gap[y,x] = np.minimum(gap[y,x], self.obstacles.query(self.origin+np.c_[x,y]*step)[0]-CORNER)
        return gap, aligned

    def route(self, start, target, initial, margin, weight):
        require(np.linalg.norm(target-start)>1e-5, "Already at destination")
        for point, label in ((start, "Start"), (target, "Destination")):
            x,y = self.index(point)
            require(0<=x<self.w and 0<=y<self.h and self.base[y,x]==0,
                    f"{label} centre outside mapped floor")
        direct = spline([start,target], 1/3)
        best, _ = self.gap(direct, initial)
        if best >= margin and not weight:
            return direct
        gap, aligned = self.lattice()
        step = self.res/2
        h,w = gap.shape
        # Exact start and target connect to the surrounding lattice nodes.
        ends = []
        for point in (start, target):
            pos = (point-self.origin)/step
            nodes = []
            for x in set((math.floor(pos[0]), math.ceil(pos[0]))):
                for y in set((math.floor(pos[1]), math.ceil(pos[1]))):
                    if 0<=x<w and 0<=y<h and gap[y,x]>=0:
                        dest = self.origin + np.array([x,y])*step
                        cap = self.gap(np.array([point,dest]),pivot=True)[0]
                        if cap>=0:
                            nodes.append((x,y,cap))
            ends.append(nodes)

        def connected(value):
            turn = gap>=value
            count, labels = cv2.connectedComponents(turn.astype(np.uint8), connectivity=4)
            left,right = [[labels[y,x] for x,y,c in group if c>=value and turn[y,x]] for group in ends]
            if not left or not right:
                return False
            if set(left).intersection(right):
                return True
            pairs = [(labels.flat[a], labels.flat[b]) for a,b in bridges(turn, aligned>=value)]
            u,v = (np.concatenate(pair) for pair in zip(*pairs))
            graph = csr_matrix((np.ones(len(u)), (u,v)),shape=(count,count))
            _, groups = connected_components(graph,directed=False)
            return bool(set(groups[left]).intersection(groups[right]))

        if not connected(0):
            require(best>=0,"No connected mapped passage for the base and its turns")
            return direct
        # Lexicographic objective. Find the widest connected threshold capped
        # at the request, then minimize weighted travel at that threshold.
        threshold = margin
        if not connected(margin):
            levels = np.unique(np.r_[gap[(gap>=0)&(gap<margin)],aligned[(aligned>=0)&(aligned<margin)],0.,[c for group in ends for _,_,c in group]])
            lo, hi = 0, len(levels)
            while hi-lo>1:
                mid = (lo+hi)//2
                if connected(levels[mid]):
                    lo = mid
                else:
                    hi = mid
            threshold = levels[lo]
        if best>=threshold and not weight:
            return direct
        ok = gap>=threshold
        y,x = np.where(ok)
        src, dst, costs = [], [], []
        def edge(a,b,length):
            src.append(a)
            dst.append(b)
            spare = np.minimum(gap.ravel()[a],gap.ravel()[b])
            costs.append(length*(1+weight*HALF/(HALF+spare)))
        for dx,dy in ((1,0),(0,1),(1,1),(-1,1)):
            valid = ok[y+dy,x+dx]
            if dx and dy:
                valid &= ok[y,x+dx] & ok[y+dy,x]
            a = y[valid]*w+x[valid]
            edge(a,a+dy*w+dx,step*math.hypot(dx,dy))
        for a,b in bridges(ok,aligned>=threshold, math.ceil(self.lead_m/step)):
            length = step*np.hypot(a//w-b//w, a%w-b%w)
            src.append(a)
            dst.append(b)
            costs.append(length*(1+weight*HALF/(HALF+threshold)))
        for k,group in enumerate(ends):
            for x,y,cap in group:
                if cap>=threshold:
                    src.append([gap.size+k])
                    dst.append([y*w+x])
                    costs.append([np.linalg.norm(self.origin+np.array([x,y])*step-(start,target)[k])*(1+weight*HALF/(HALF+cap))])
        graph = csr_matrix((np.concatenate(costs),(np.concatenate(src),np.concatenate(dst))),shape=(gap.size+2,)*2)
        _,prev = dijkstra(graph,directed=False,indices=gap.size,return_predecessors=True)
        chain = []
        node = prev[-1]
        while node != gap.size:
            require(node>=0,"No connected path in clearance graph")
            chain.append(node)
            node = prev[node]
        y,x = np.divmod(chain[::-1],w)
        raw = np.vstack((start,self.origin+np.c_[x,y]*step,target))
        raw = raw[np.r_[True,np.linalg.norm(np.diff(raw,axis=0),axis=1)>1e-8]]
        # Simplify without spending the bottleneck margin. A tight corner
        # may admit no rounded spline. Keep the checked polyline in that case.
        knots=[raw[0]]
        i=0
        while i<len(raw)-1:
            j=i+1
            for jump in range(2,len(raw)-i):
                if self.gap(raw[[i,i+jump]],pivot=True)[0]+1e-9 < threshold:
                    break
                j=i+jump
            knots.append(raw[j])
            i=j
        if len(knots)==2 and not weight and best>=threshold:
            return direct
        candidates = [direct] if best>=0 else []
        for shoulder in (.42,.20,.08):
            curve=spline(knots,shoulder)
            if self.gap(curve,initial)[0]+1e-9>=threshold:
                candidates.append(curve)
                break
        for points in (np.array(knots),raw):
            pieces=[np.linspace(a,b,max(1,math.ceil(np.linalg.norm(b-a)/.02)),endpoint=False)
                    for a,b in zip(points,points[1:])]
            candidates.append(np.vstack([*pieces,points[-1]]))
        valid=[p for p in candidates if self.gap(p,initial)[0]+1e-9>=min(margin,max(threshold,best))]
        require(valid,"No collision-free connection through sampled live returns")
        return min(valid,key=lambda p:self.cost(p,weight))

    def cost(self,path,weight):
        ds = np.linalg.norm(np.diff(path,axis=0),axis=1)
        if not weight:
            return float(ds.sum())
        mid = (path[:-1]+path[1:])/2
        spare = self.walls.query(mid)[0] - self.res/math.sqrt(2) - CORNER
        if self.obstacles is not None:
            spare = np.minimum(spare,self.obstacles.query(mid)[0]-CORNER)
        return float(ds @ (1+weight*HALF/(HALF+np.maximum(0,spare))))

    def plan(self,start,target,radius=None,turn=0.):
        return self.route(start,target,None,0.,0.)
