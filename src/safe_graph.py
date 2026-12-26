"""OpenStreetMap Pedestrian Graph Builder & Static Infrastructure Risk Scorer.

Implements the static graph layer G = (V, E) of the Master's Thesis architecture:
  - Fetches walkable street networks within <= 3 km from the OpenStreetMap Overpass API
    (with local JSON caching in data/osm_cache/ so repeated routes solve in < 15 ms).
  - Splits OSM ways at shared intersections into directed topological edges.
  - Computes Static Infrastructure Risk R_static(e) in [0, 1] from OSM highway hierarchy,
    sidewalk availability, lane count, lighting, and walking surface quality.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
from pathlib import Path
import time

import httpx

from .navigation import angle_diff, bearing_deg, haversine_m

log = logging.getLogger("edge-nav.safe_graph")

ROOT = Path(__file__).resolve().parents[1]
OSM_CACHE_DIR = ROOT / "data" / "osm_cache"
OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
OVERPASS_TIMEOUT_S = 14.0
CACHE_TTL_S = 7 * 24 * 3600  # Cache downloaded local street tiles for 7 days
_HTTP_CLIENT = httpx.Client(
    timeout=OVERPASS_TIMEOUT_S,
    headers={"User-Agent": "cambodia-edge-nav/0.3 (assistive safe-routing research)"},
    limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
)
_GRID_CELL_DEG = 0.001  # ~111 m spatial bucket for O(1) nearest_node lookups


def fast_dist_m(lat1: float, lon1: float, lat2: float, lon2: float, cos_lat: float) -> float:
    """Fast equirectangular distance approximation (<0.05% error within 3 km, ~6x faster than haversine)."""
    dy = (lat2 - lat1) * 111320.0
    dx = (lon2 - lon1) * 111320.0 * cos_lat
    return math.hypot(dx, dy)

# Base road-hierarchy pedestrian traffic risk (0 = dedicated footpath, 1 = high-speed arterial)
HIGHWAY_BASE_RISK: dict[str, float] = {
    "footway": 0.04,
    "pedestrian": 0.04,
    "corridor": 0.04,
    "path": 0.08,
    "living_street": 0.10,
    "cycleway": 0.14,
    "steps": 0.18,
    "service": 0.16,
    "track": 0.20,
    "residential": 0.22,
    "unclassified": 0.28,
    "tertiary_link": 0.38,
    "tertiary": 0.42,
    "secondary_link": 0.62,
    "secondary": 0.66,
    "primary_link": 0.82,
    "primary": 0.86,
    "trunk_link": 0.92,
    "trunk": 0.95,
}

NON_WALKABLE_HIGHWAYS = {"motorway", "motorway_link", "proposed", "construction", "raceway"}
HIGH_RISK_HIGHWAYS = {"trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
GOOD_SIDEWALK_TAGS = {"both", "yes", "left", "right", "separate"}
NO_SIDEWALK_TAGS = {"no", "none"}
ROUGH_SURFACES = {"unpaved", "dirt", "earth", "ground", "gravel", "fine_gravel", "mud", "sand", "grass"}


def compute_static_road_risk(tags: dict[str, str]) -> tuple[float, bool]:
    """Compute R_static(e) in [0.02, 1.00] and whether edge counts as high-risk arterial exposure."""
    hw = (tags.get("highway") or "residential").lower().strip()
    base = HIGHWAY_BASE_RISK.get(hw, 0.32)

    sidewalk = (tags.get("sidewalk") or tags.get("footway") or "").lower().strip()
    sw_mod = 0.0
    if sidewalk in GOOD_SIDEWALK_TAGS:
        sw_mod = -0.15
    elif sidewalk in NO_SIDEWALK_TAGS:
        sw_mod = +0.20
    elif hw in {"primary", "trunk"}:
        # Untreated arterial roads in Phnom Penh frequently have encroached or discontinuous walkways
        sw_mod = +0.08

    lanes_mod = 0.0
    try:
        lanes = int(str(tags.get("lanes", "0")).split(";")[0].strip())
        if lanes >= 4:
            lanes_mod = 0.10
        elif lanes == 3:
            lanes_mod = 0.05
    except ValueError:
        pass

    crossing = (tags.get("crossing") or "").lower().strip()
    cross_mod = 0.0
    if crossing in {"uncontrolled", "unmarked"} and hw in HIGH_RISK_HIGHWAYS:
        cross_mod = 0.18
    elif crossing in {"traffic_signals", "zebra", "marked"}:
        cross_mod = -0.05

    surface = (tags.get("surface") or "").lower().strip()
    surf_mod = 0.12 if surface in ROUGH_SURFACES else 0.0
    lit_mod = -0.03 if (tags.get("lit") or "").lower().strip() == "yes" else 0.0

    risk = max(0.02, min(1.0, round(base + sw_mod + lanes_mod + cross_mod + surf_mod + lit_mod, 4)))
    is_high_risk = (hw in HIGH_RISK_HIGHWAYS and sidewalk not in GOOD_SIDEWALK_TAGS) or risk >= 0.62
    return risk, is_high_risk


def _is_walkable_way(tags: dict[str, str]) -> bool:
    hw = (tags.get("highway") or "").lower().strip()
    if not hw or hw in NON_WALKABLE_HIGHWAYS:
        return False
    foot = (tags.get("foot") or "").lower().strip()
    access = (tags.get("access") or "").lower().strip()
    if foot in {"no", "private"}:
        return False
    if access in {"no", "private"} and foot not in {"yes", "designated", "permissive"}:
        return False
    return True


@dataclass(slots=True)
class GraphEdge:
    edge_id: str
    u: int
    v: int
    lat1: float
    lon1: float
    lat2: float
    lon2: float
    length_m: float
    bearing: float
    highway: str
    name: str
    static_risk: float
    is_high_risk: bool
    has_sidewalk: bool


@dataclass
class PedestrianGraph:
    nodes: dict[int, tuple[float, float]] = field(default_factory=dict)
    adj: dict[int, list[GraphEdge]] = field(default_factory=dict)
    edges: list[GraphEdge] = field(default_factory=list)
    _node_grid: dict[tuple[int, int], list[int]] | None = field(default=None, repr=False)
    _grid_count: int = field(default=0, repr=False)
    _main_nodes: set[int] | None = field(default=None, repr=False)

    def _ensure_main_component(self) -> set[int]:
        """Identify the largest connected component so origin/dest never snap to isolated courtyard/campus islands."""
        if self._main_nodes is not None and self._grid_count == len(self.nodes):
            return self._main_nodes
        visited: set[int] = set()
        best_comp: set[int] = set()
        for start in self.nodes:
            if start in visited or not self.adj.get(start):
                continue
            comp: set[int] = set()
            stack = [start]
            visited.add(start)
            while stack:
                u = stack.pop()
                comp.add(u)
                for e in self.adj.get(u, ()):
                    if e.v not in visited:
                        visited.add(e.v)
                        stack.append(e.v)
            if len(comp) > len(best_comp):
                best_comp = comp
        self._main_nodes = best_comp
        return best_comp

    def _ensure_grid(self) -> dict[tuple[int, int], list[int]]:
        if self._node_grid is not None and self._grid_count == len(self.nodes):
            return self._node_grid
        main = self._ensure_main_component()
        grid: dict[tuple[int, int], list[int]] = {}
        for nid in main:
            nlat, nlon = self.nodes[nid]
            cell = (int(math.floor(nlat / _GRID_CELL_DEG)), int(math.floor(nlon / _GRID_CELL_DEG)))
            grid.setdefault(cell, []).append(nid)
        self._node_grid = grid
        self._grid_count = len(self.nodes)
        return grid

    def add_node(self, nid: int, lat: float, lon: float) -> None:
        self.nodes[nid] = (lat, lon)
        if nid not in self.adj:
            self.adj[nid] = []

    def add_bidirectional_segment(
        self,
        u: int,
        v: int,
        way_id: str | int,
        tags: dict[str, str],
    ) -> None:
        if u == v or u not in self.nodes or v not in self.nodes:
            return
        lat1, lon1 = self.nodes[u]
        lat2, lon2 = self.nodes[v]
        dist = haversine_m(lat1, lon1, lat2, lon2)
        if dist < 0.4:
            return

        hw = (tags.get("highway") or "residential").lower().strip()
        name = (tags.get("name:km") or tags.get("name") or tags.get("name:en") or "").strip()
        risk, high_risk = compute_static_road_risk(tags)
        has_sw = (tags.get("sidewalk") or "").lower().strip() in GOOD_SIDEWALK_TAGS

        fwd = GraphEdge(
            edge_id=f"{way_id}:{u}->{v}",
            u=u,
            v=v,
            lat1=lat1,
            lon1=lon1,
            lat2=lat2,
            lon2=lon2,
            length_m=dist,
            bearing=bearing_deg(lat1, lon1, lat2, lon2),
            highway=hw,
            name=name,
            static_risk=risk,
            is_high_risk=high_risk,
            has_sidewalk=has_sw,
        )
        rev = GraphEdge(
            edge_id=f"{way_id}:{v}->{u}",
            u=v,
            v=u,
            lat1=lat2,
            lon1=lon2,
            lat2=lat1,
            lon2=lon1,
            length_m=dist,
            bearing=bearing_deg(lat2, lon2, lat1, lon1),
            highway=hw,
            name=name,
            static_risk=risk,
            is_high_risk=high_risk,
            has_sidewalk=has_sw,
        )
        self.adj[u].append(fwd)
        self.adj[v].append(rev)
        self.edges.append(fwd)
        self.edges.append(rev)

    def nearest_node(self, lat: float, lon: float) -> tuple[int | None, float]:
        """Return (nearest_node_id, distance_m) among vertices with at least one outgoing edge."""
        grid = self._ensure_grid()
        cos_lat = math.cos(math.radians(lat))
        cx = int(math.floor(lat / _GRID_CELL_DEG))
        cy = int(math.floor(lon / _GRID_CELL_DEG))
        best_id: int | None = None
        best_d = float("inf")

        for radius in (1, 3):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    for nid in grid.get((cx + dx, cy + dy), ()):
                        nlat, nlon = self.nodes[nid]
                        d = fast_dist_m(lat, lon, nlat, nlon, cos_lat)
                        if d < best_d:
                            best_d = d
                            best_id = nid
            if best_id is not None:
                return best_id, haversine_m(lat, lon, *self.nodes[best_id])

        main = self._ensure_main_component()
        for nid in (main or self.nodes):
            if not self.adj.get(nid):
                continue
            nlat, nlon = self.nodes[nid]
            d = fast_dist_m(lat, lon, nlat, nlon, cos_lat)
            if d < best_d:
                best_d = d
                best_id = nid
        if best_id is None:
            return None, float("inf")
        return best_id, haversine_m(lat, lon, *self.nodes[best_id])

    def match_edge(
        self,
        lat: float,
        lon: float,
        heading_deg: float | None = None,
        max_dist_m: float = 35.0,
    ) -> tuple[GraphEdge | None, float]:
        """Snap a GPS / projected hazard coordinate to the closest aligned directed street edge."""
        k = math.pi / 180.0 * 6371000.0
        kx = k * math.cos(math.radians(lat))

        best_edge: GraphEdge | None = None
        best_score = float("inf")
        best_cross = float("inf")

        for e in self.edges:
            if heading_deg is not None and abs(angle_diff(heading_deg, e.bearing)) > 70.0:
                continue
            bx = (e.lon2 - e.lon1) * kx
            by = (e.lat2 - e.lat1) * k
            px = (lon - e.lon1) * kx
            py = (lat - e.lat1) * k
            seg2 = bx * bx + by * by
            t = 0.0 if seg2 <= 1e-9 else max(0.0, min(1.0, (px * bx + py * by) / seg2))
            cross = math.hypot(px - t * bx, py - t * by)
            if cross > max_dist_m:
                continue
            ang_pen = (abs(angle_diff(heading_deg, e.bearing)) * 0.12) if heading_deg is not None else 0.0
            score = cross + ang_pen
            if score < best_score:
                best_score = score
                best_cross = cross
                best_edge = e

        return best_edge, best_cross


def build_graph_from_overpass_json(data: dict) -> PedestrianGraph:
    """Parse raw Overpass JSON elements (`node` and `way`) into a walkable PedestrianGraph."""
    raw_nodes: dict[int, tuple[float, float]] = {}
    ways: list[dict] = []

    for el in data.get("elements") or []:
        etype = el.get("type")
        if etype == "node" and "lat" in el and "lon" in el:
            raw_nodes[int(el["id"])] = (float(el["lat"]), float(el["lon"]))
        elif etype == "way":
            tags = el.get("tags") or {}
            if _is_walkable_way(tags) and len(el.get("nodes") or []) >= 2:
                ways.append(el)

    graph = PedestrianGraph()
    for way in ways:
        nids = [int(n) for n in way["nodes"] if int(n) in raw_nodes]
        for nid in nids:
            if nid not in graph.nodes:
                lat, lon = raw_nodes[nid]
                graph.add_node(nid, lat, lon)
        tags = way.get("tags") or {}
        wid = way.get("id", "w")
        for u, v in zip(nids, nids[1:]):
            graph.add_bidirectional_segment(u, v, wid, tags)

    return graph


def _bbox_for_route(o_lat: float, o_lon: float, d_lat: float, d_lon: float, pad_m: float = 420.0) -> tuple[float, float, float, float]:
    """Quantize bounding box to ~0.004 deg (~440 m) grid so nearby searches hit the local disk cache."""
    mid_lat = (o_lat + d_lat) * 0.5
    dlat = pad_m / 111320.0
    dlon = pad_m / (111320.0 * max(0.2, math.cos(math.radians(mid_lat))))
    south = math.floor((min(o_lat, d_lat) - dlat) * 250.0) / 250.0
    north = math.ceil((max(o_lat, d_lat) + dlat) * 250.0) / 250.0
    west = math.floor((min(o_lon, d_lon) - dlon) * 250.0) / 250.0
    east = math.ceil((max(o_lon, d_lon) + dlon) * 250.0) / 250.0
    return round(south, 4), round(west, 4), round(north, 4), round(east, 4)


_MEM_GRAPH_CACHE: dict[str, tuple[float, PedestrianGraph]] = {}


def fetch_osm_pedestrian_graph(
    o_lat: float,
    o_lon: float,
    d_lat: float,
    d_lon: float,
    use_cache: bool = True,
) -> PedestrianGraph:
    """Download or load cached OpenStreetMap walkable street graph covering origin & destination."""
    south, west, north, east = _bbox_for_route(o_lat, o_lon, d_lat, d_lon)
    key = f"{south:.4f}_{west:.4f}_{north:.4f}_{east:.4f}"

    now = time.time()
    if use_cache and key in _MEM_GRAPH_CACHE:
        ts, g = _MEM_GRAPH_CACHE[key]
        if now - ts < CACHE_TTL_S and g.edges:
            return g

    OSM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    cache_path = OSM_CACHE_DIR / f"osm_walk_{digest}.json"

    if use_cache and cache_path.exists():
        try:
            if now - cache_path.stat().st_mtime < CACHE_TTL_S:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                g = build_graph_from_overpass_json(raw)
                if g.edges:
                    _MEM_GRAPH_CACHE[key] = (now, g)
                    return g
        except Exception as exc:
            log.warning("Failed reading cached OSM tile %s: %s", cache_path.name, exc)

    query = (
        f"[out:json][timeout:12];"
        f"(way[\"highway\"]({south},{west},{north},{east}););"
        f"out body;>;out skel qt;"
    )

    def _fetch_one(url: str) -> tuple[dict, PedestrianGraph]:
        r = _HTTP_CLIENT.post(url, data={"data": query})
        r.raise_for_status()
        payload = r.json()
        g = build_graph_from_overpass_json(payload)
        if not g.edges:
            raise ValueError("Overpass returned empty street graph")
        return payload, g

    last_err: Exception | None = None
    with ThreadPoolExecutor(max_workers=len(OVERPASS_URLS)) as pool:
        futures = {pool.submit(_fetch_one, url): url for url in OVERPASS_URLS}
        for fut in as_completed(futures):
            url = futures[fut]
            try:
                payload, g = fut.result()
                if use_cache:
                    try:
                        cache_path.write_text(json.dumps(payload), encoding="utf-8")
                    except Exception:
                        pass
                _MEM_GRAPH_CACHE[key] = (now, g)
                return g
            except Exception as exc:
                last_err = exc
                log.warning("Overpass fetch failed via %s: %s", url, exc)

    raise RuntimeError(f"Could not fetch OSM pedestrian graph: {last_err}")
