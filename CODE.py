#!/usr/bin/env python3
"""
m_paper_final.py

Final single-file improved Chandigarh before/after visualization with:
 - Haversine distances, Clarke-Wright with capacity
 - Assignment heuristics: greedy / simulated_dqn_like / balanced
 - Circle-scatter with CO2 proxy, heatmap, sector grid
 - Exports routes to GeoJSON, writes summary
 - Interactive legend, per-route analytics popups
 - Client-side "Export (print)" button and GeoJSON download buttons

Outputs:
 - chandigarh_map_before_after_final.html
 - sectors.geojson
 - routes_before.geojson
 - routes_after.geojson
 - before_after_summary.txt
"""

import math
import random
import json
from pathlib import Path
from datetime import datetime

import osmnx as ox
import networkx as nx
import folium
from folium.plugins import HeatMap
import geopandas as gpd
from shapely.geometry import box, mapping, LineString

# -----------------------
# USER PARAMETERS
# -----------------------
PLACE_NAME = "Chandigarh, India"
NUM_VEHICLES = 12
NUM_CUSTOMERS = 70
VEH_CAPACITY = 4
ASSIGNMENT_METHOD = "simulated_dqn_like"  # 'greedy'|'simulated_dqn_like'|'balanced'
EMISSION_G_PER_KM = 120.0  # g CO2 per vehicle-km (proxy)
OUT_HTML = "chandigarh_map_before_after_final.html"
OUT_SECTORS = "sectors.geojson"
OUT_BEFORE_GEOJSON = "routes_before.geojson"
OUT_AFTER_GEOJSON = "routes_after.geojson"
OUT_SUMMARY = "before_after_summary.txt"
SECTOR_COLS = 8
SECTOR_ROWS = 8
RANDOM_SEED = 42

# -----------------------
# Utilities
# -----------------------
random.seed(RANDOM_SEED)

def haversine_km(a, b):
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = math.radians(b[0]), math.radians(b[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    R = 6371.0
    hav = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return 2 * R * math.asin(math.sqrt(hav))

def compute_route_length_km_coords(coord_list):
    if not coord_list or len(coord_list) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(coord_list[:-1], coord_list[1:]):
        total += haversine_km(a, b)
    return total

# -----------------------
# OSMnx helpers
# -----------------------
def download_graph(place_name=PLACE_NAME, network_type="drive"):
    print(f"Downloading OSM graph for {place_name} ...")
    G = ox.graph_from_place(place_name, network_type=network_type)
    return G

def graph_gdfs(G):
    nodes_gdf, edges_gdf = ox.graph_to_gdfs(G, nodes=True, edges=True)
    return nodes_gdf, edges_gdf

def sample_points_on_graph(G, n):
    pts = []
    nodes = list(G.nodes())
    for _ in range(n):
        node = random.choice(nodes)
        data = G.nodes[node]
        lat = data.get('y') if 'y' in data else data.get('lat')
        lon = data.get('x') if 'x' in data else data.get('lon')
        pts.append((lat, lon))
    return pts

def nearest_node_on_graph(G, latlon):
    try:
        return ox.get_nearest_node(G, latlon)
    except Exception:
        try:
            return ox.distance.nearest_nodes(G, latlon[1], latlon[0])
        except Exception:
            # brute-force
            best = None
            bestd = float('inf')
            for n in G.nodes():
                d = G.nodes[n]
                ny = d.get('y') if 'y' in d else d.get('lat')
                nx_ = d.get('x') if 'x' in d else d.get('lon')
                if ny is None or nx_ is None:
                    continue
                dist = haversine_km((ny, nx_), latlon)
                if dist < bestd:
                    bestd = dist
                    best = n
            return best

def nodes_to_latlon(G, nodes):
    return [(G.nodes[n].get('y'), G.nodes[n].get('x')) for n in nodes]

def compute_route(G, u, v, weight='length'):
    try:
        return nx.shortest_path(G, u, v, weight=weight)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None

# -----------------------
# Sector grid
# -----------------------
def make_sector_grid(gdf_nodes, nx_cols=SECTOR_COLS, ny_rows=SECTOR_ROWS):
    minx, miny, maxx, maxy = gdf_nodes.total_bounds
    width = maxx - minx
    height = maxy - miny
    cell_w = width / nx_cols
    cell_h = height / ny_rows
    polys = []
    sector_ids = []
    idx = 1
    for r in range(ny_rows):
        for c in range(nx_cols):
            x0 = minx + c * cell_w
            x1 = minx + (c + 1) * cell_w
            y0 = miny + r * cell_h
            y1 = miny + (r + 1) * cell_h
            polys.append(box(x0, y0, x1, y1))
            sector_ids.append(idx)
            idx += 1
    gdf = gpd.GeoDataFrame({"sector_id": sector_ids, "geometry": polys}, crs="epsg:4326")
    return gdf

# -----------------------
# Clarke-Wright (haversine)
# -----------------------
def build_haversine_matrix(locations):
    ids = list(locations.keys())
    D = {i: {} for i in ids}
    for i in ids:
        for j in ids:
            D[i][j] = haversine_km(locations[i], locations[j])
    return D

def clarke_wright_haversine(locations, depot_id=0, vehicle_capacity=VEH_CAPACITY):
    D = build_haversine_matrix(locations)
    customers = [i for i in locations.keys() if i != depot_id]
    routes = {c: [depot_id, c, depot_id] for c in customers}
    savings = []
    for i in customers:
        for j in customers:
            if i >= j:
                continue
            s = D[depot_id][i] + D[depot_id][j] - D[i][j]
            savings.append((s, i, j))
    savings.sort(reverse=True, key=lambda x: x[0])

    def route_load(route):
        return max(0, len(route) - 2)

    def find_key(node):
        for k, r in routes.items():
            if node in r:
                return k, r
        return None, None

    for s, i, j in savings:
        key_i, ri = find_key(i)
        key_j, rj = find_key(j)
        if key_i is None or key_j is None or key_i == key_j:
            continue
        ri_first, ri_last = ri[1], ri[-2]
        rj_first, rj_last = rj[1], rj[-2]
        merged = None
        if ri_last == i and rj_first == j:
            if route_load(ri) + route_load(rj) <= vehicle_capacity:
                merged = ri[:-1] + rj[1:]
        elif rj_last == j and ri_first == i:
            if route_load(ri) + route_load(rj) <= vehicle_capacity:
                merged = rj[:-1] + ri[1:]
        else:
            # try reversals
            if ri_first == i and rj_first == j:
                ri_rev = [depot_id] + list(reversed(ri[1:-1])) + [depot_id]
                if ri_rev[-2] == i and rj_first == j and route_load(ri_rev) + route_load(rj) <= vehicle_capacity:
                    merged = ri_rev[:-1] + rj[1:]
            if merged is None:
                if ri_last == i and rj_last == j:
                    rj_rev = [depot_id] + list(reversed(rj[1:-1])) + [depot_id]
                    if ri_last == i and rj_rev[1] == j and route_load(ri) + route_load(rj_rev) <= vehicle_capacity:
                        merged = ri[:-1] + rj_rev[1:]
        if merged:
            for rem in [key_i, key_j]:
                if rem in routes:
                    del routes[rem]
            routes[merged[1]] = merged
    return list(routes.values())

# -----------------------
# Assignment heuristics
# -----------------------
def greedy_assignment(vehicles, customers, capacity=VEH_CAPACITY):
    assigned = {i: [] for i in range(len(vehicles))}
    remaining = set(range(len(customers)))
    for c in list(remaining):
        best_v = None
        best_d = float('inf')
        for vi, vpos in enumerate(vehicles):
            if len(assigned[vi]) >= capacity:
                continue
            d = haversine_km(vpos, customers[c])
            if d < best_d:
                best_d = d
                best_v = vi
        if best_v is not None:
            assigned[best_v].append(c)
            remaining.remove(c)
    return assigned

def simulated_dqn_like_assignment(vehicles, customers, capacity=VEH_CAPACITY):
    assigned = {i: [] for i in range(len(vehicles))}
    order = list(range(len(customers)))
    random.shuffle(order)
    alpha = 1.0
    beta = 1.0
    for c in order:
        best_v = None
        best_score = float('inf')
        for vi, vpos in enumerate(vehicles):
            if len(assigned[vi]) >= capacity:
                continue
            d = haversine_km(vpos, customers[c])
            load = len(assigned[vi])
            score = alpha * d + beta * (load / capacity)
            if score < best_score:
                best_score = score
                best_v = vi
        if best_v is not None:
            assigned[best_v].append(c)
    return assigned

def balanced_assignment(vehicles, customers, capacity=VEH_CAPACITY):
    assigned = {i: [] for i in range(len(vehicles))}
    dist_map = {}
    for cidx, cpos in enumerate(customers):
        dist_map[cidx] = sorted([(vi, haversine_km(cpos, vehicles[vi])) for vi in range(len(vehicles))], key=lambda x: x[1])
    for c in sorted(dist_map.keys(), key=lambda k: dist_map[k][0][1]):
        for vi, _ in dist_map[c]:
            if len(assigned[vi]) < capacity:
                assigned[vi].append(c)
                break
    return assigned

def choose_assignment(method, vehicles, customers, capacity=VEH_CAPACITY):
    if method == "greedy":
        return greedy_assignment(vehicles, customers, capacity)
    if method == "simulated_dqn_like":
        return simulated_dqn_like_assignment(vehicles, customers, capacity)
    if method == "balanced":
        return balanced_assignment(vehicles, customers, capacity)
    return greedy_assignment(vehicles, customers, capacity)

# -----------------------
# Stitch & routes builders
# -----------------------
def stitch_route_osm(G, waypoint_coords):
    stitched = []
    for a, b in zip(waypoint_coords[:-1], waypoint_coords[1:]):
        try:
            na = nearest_node_on_graph(G, a)
            nb = nearest_node_on_graph(G, b)
            r = compute_route(G, na, nb, weight="length")
            if not r:
                continue
            latlon = nodes_to_latlon(G, r)
            if stitched and stitched[-1] == latlon[0]:
                stitched.extend(latlon[1:])
            else:
                stitched.extend(latlon)
        except Exception:
            continue
    return stitched

def build_before_routes(G, vehicles, customers, assignments, depot):
    routes = []
    for vi, cust_indices in assignments.items():
        if not cust_indices:
            continue
        order = []
        current = vehicles[vi]
        remaining = set(cust_indices)
        while remaining:
            best = min(remaining, key=lambda ci: haversine_km(current, customers[ci]))
            order.append(best)
            current = customers[best]
            remaining.remove(best)
        waypoints = [vehicles[vi]] + [customers[idx] for idx in order] + [depot]
        coords = stitch_route_osm(G, waypoints)
        if coords:
            km = compute_route_length_km_coords(coords)
            routes.append({"vehicle": vi, "coords": coords, "customer_indices": order, "km": km})
    return routes

def build_after_routes(G, vehicles, customers, assignments, depot):
    routes = []
    for vi, cust_indices in assignments.items():
        if not cust_indices:
            continue
        locs = {0: vehicles[vi]}
        idx_map = {}
        idx = 1
        for ci in cust_indices:
            locs[idx] = customers[ci]
            idx_map[idx] = ci
            idx += 1
        cw_routes = clarke_wright_haversine(locs, depot_id=0, vehicle_capacity=VEH_CAPACITY)
        for r in cw_routes:
            waypoints = [locs[i] for i in r]
            if waypoints[-1] != depot:
                waypoints.append(depot)
            coords = stitch_route_osm(G, waypoints)
            if coords:
                km = compute_route_length_km_coords(coords)
                custs = [idx_map.get(i, None) for i in r if i != 0]
                routes.append({"vehicle": vi, "coords": coords, "customer_indices": [c for c in custs if c is not None], "km": km})
    return routes

# -----------------------
# GeoJSON export
# -----------------------
def export_routes_geojson(route_list, path):
    features = []
    for r in route_list:
        ls = LineString([(lon, lat) for lat, lon in r["coords"]])
        feat = {
            "type": "Feature",
            "geometry": mapping(ls),
            "properties": {
                "vehicle": r["vehicle"],
                "customers": r["customer_indices"],
                "km": r["km"]
            }
        }
        features.append(feat)
    fc = {"type": "FeatureCollection", "features": features}
    Path(path).write_text(json.dumps(fc))
    print(f"Saved GeoJSON routes to {path}")

# -----------------------
# Main
# -----------------------
def main():
    print("Starting final map generation...")
    G = download_graph()
    nodes_gdf, edges_gdf = graph_gdfs(G)

    sectors_gdf = make_sector_grid(nodes_gdf, nx_cols=SECTOR_COLS, ny_rows=SECTOR_ROWS)
    sectors_gdf.to_file(OUT_SECTORS, driver="GeoJSON")
    print(f"Wrote sectors to {OUT_SECTORS}")

    vehicles = sample_points_on_graph(G, NUM_VEHICLES)
    customers = sample_points_on_graph(G, NUM_CUSTOMERS)

    minx, miny, maxx, maxy = nodes_gdf.total_bounds
    depot_lat = (miny + maxy) / 2
    depot_lon = (minx + maxx) / 2
    depot = (depot_lat, depot_lon)

    assignments_before = choose_assignment("greedy", vehicles, customers, VEH_CAPACITY)
    assignments_after = choose_assignment(ASSIGNMENT_METHOD, vehicles, customers, VEH_CAPACITY)

    routes_before = build_before_routes(G, vehicles, customers, assignments_before, depot)
    routes_after = build_after_routes(G, vehicles, customers, assignments_after, depot)

    export_routes_geojson(routes_before, OUT_BEFORE_GEOJSON)
    export_routes_geojson(routes_after, OUT_AFTER_GEOJSON)

    total_km_before = sum(r["km"] for r in routes_before)
    total_km_after = sum(r["km"] for r in routes_after)
    total_co2_before = total_km_before * (EMISSION_G_PER_KM / 1000.0)
    total_co2_after = total_km_after * (EMISSION_G_PER_KM / 1000.0)

    m = folium.Map(location=[depot_lat, depot_lon], zoom_start=12, tiles="CartoDB positron")

    # roads (light)
    road_layer = folium.FeatureGroup(name="OSM roads", show=False)
    for _, row in edges_gdf.iterrows():
        geom = row.geometry
        if geom is None:
            continue
        try:
            if geom.geom_type == "LineString":
                coords = [(y, x) for x, y in geom.coords]
                folium.PolyLine(coords, weight=1.0, opacity=0.2).add_to(road_layer)
            else:
                for part in geom:
                    coords = [(y, x) for x, y in part.coords]
                    folium.PolyLine(coords, weight=1.0, opacity=0.2).add_to(road_layer)
        except Exception:
            continue
    m.add_child(road_layer)

    # sectors
    sector_layer = folium.FeatureGroup(name="Sectors", show=True)
    for _, row in sectors_gdf.iterrows():
        folium.GeoJson(mapping(row.geometry),
                       tooltip=f"Sector {int(row.sector_id)}",
                       style_function=lambda feat: {"color": "#2b7bba", "weight": 1, "fillOpacity": 0.01}
                       ).add_to(sector_layer)
    m.add_child(sector_layer)

    # depot + vehicles
    folium.Marker([depot_lat, depot_lon], icon=folium.Icon(color="red", icon="home"), popup="Depot").add_to(m)
    vehicle_layer = folium.FeatureGroup(name="Vehicles", show=False)
    for vi, (lat, lon) in enumerate(vehicles):
        folium.CircleMarker([lat, lon], radius=5, color="blue", fill=True, fill_opacity=0.9, popup=f"Vehicle {vi}").add_to(vehicle_layer)
    m.add_child(vehicle_layer)

    # customers circle scatter (size & color encode distance/CO2 proxy)
    cust_layer = folium.FeatureGroup(name="Requests (circle scatter)", show=True)
    cust_props = []
    for idx, c in enumerate(customers):
        dist_km = haversine_km(c, depot)
        proxy_km = dist_km * 2.0
        co2_kg = proxy_km * (EMISSION_G_PER_KM / 1000.0)
        r = int(max(3, min(14, (14 - dist_km * 6))))
        if co2_kg < 0.5:
            color = "#66c2a5"
        elif co2_kg < 1.5:
            color = "#fc8d62"
        else:
            color = "#e34a33"
        popup_html = f"Req {idx+1}<br>Dist to depot: {dist_km:.2f} km<br>CO2 proxy(kg): {co2_kg:.2f}"
        folium.CircleMarker([c[0], c[1]], radius=r, color=None, fill=True,
                            fill_color=color, fill_opacity=0.55,
                            popup=popup_html).add_to(cust_layer)
        cust_props.append({"idx": idx, "latlon": c, "dist_km": dist_km, "co2_kg": co2_kg})
    m.add_child(cust_layer)

    # heatmap
    heat_layer = folium.FeatureGroup(name="Request heatmap", show=False)
    HeatMap([[c[0], c[1]] for c in customers], radius=12, blur=8, max_zoom=13).add_to(heat_layer)
    m.add_child(heat_layer)

    # before layer with per-route analytics popup (orange)
    before_layer = folium.FeatureGroup(name="Before: Greedy Routes", show=True)
    for r in routes_before:
        saved_pct = 0.0
        # find comparable after route for same vehicle (sum km of after vehicle routes)
        after_km_for_vehicle = sum(a["km"] for a in routes_after if a["vehicle"] == r["vehicle"])
        if after_km_for_vehicle > 0:
            saved_pct = max(0.0, (r["km"] - after_km_for_vehicle) / r["km"] * 100.0)
        popup = (f"Veh {r['vehicle']}<br>customers: {len(r['customer_indices'])}"
                 f"<br>km: {r['km']:.2f} km<br>CO2 proxy: {(r['km']*(EMISSION_G_PER_KM/1000.0)):.2f} kg"
                 f"<br>Estimated saved vs after (vehicle-level): {saved_pct:.1f}%")
        folium.PolyLine(r["coords"], color="#f28f3b", weight=3, opacity=0.9, popup=popup).add_to(before_layer)
    m.add_child(before_layer)

    # after layer with per-route analytics (green/blue)
    after_layer = folium.FeatureGroup(name="After: Optimized Routes", show=True)
    colors = ["#2ca02c", "#1f77b4", "#9467bd", "#d62728", "#8c564b", "#e377c2"]
    for idx, r in enumerate(routes_after):
        color = colors[idx % len(colors)]
        # compute baseline for that vehicle (sum before km for same vehicle)
        before_km_for_vehicle = sum(b["km"] for b in routes_before if b["vehicle"] == r["vehicle"])
        saved_pct = 0.0
        if before_km_for_vehicle > 0:
            saved_pct = max(0.0, (before_km_for_vehicle - r["km"]) / before_km_for_vehicle * 100.0)
        popup = (f"Veh {r['vehicle']}<br>customers: {len(r['customer_indices'])}"
                 f"<br>km: {r['km']:.2f} km<br>CO2 proxy: {(r['km']*(EMISSION_G_PER_KM/1000.0)):.2f} kg"
                 f"<br>Estimated saved vs before (vehicle-level): {saved_pct:.1f}%")
        folium.PolyLine(r["coords"], color=color, weight=4, opacity=0.95, popup=popup).add_to(after_layer)
    m.add_child(after_layer)

    # small info panel and interactive legend HTML
    legend_html = f"""
    <div id="map-legend" style="position: fixed;
         bottom: 10px; left: 10px; width: 320px; height: 215px;
         background-color: white; z-index:9999; padding:10px; border:2px solid gray; border-radius:6px; font-size:13px;">
      <b>Before / After Transit Visualization</b><br>
      Assignment: before=greedy, after={ASSIGNMENT_METHOD}<br>
      Vehicles: {NUM_VEHICLES} &nbsp;&nbsp; Customers: {NUM_CUSTOMERS} <br>
      Vehicle capacity: {VEH_CAPACITY}<br><hr style="margin:6px 0;">
      <b>Circles (requests)</b>: size ~ proximity to center; color = CO₂ proxy<br>
      <span style="display:inline-block;width:12px;height:12px;background:#66c2a5;margin-right:6px"></span> low CO₂ &nbsp;
      <span style="display:inline-block;width:12px;height:12px;background:#fc8d62;margin-right:6px"></span> mid CO₂ &nbsp;
      <span style="display:inline-block;width:12px;height:12px;background:#e34a33;margin-right:6px"></span> high CO₂<br>
      <hr style="margin:6px 0;">
      <button onclick="downloadGeoJSON('{OUT_BEFORE_GEOJSON}')" style="margin:4px;">Download Before GeoJSON</button>
      <button onclick="downloadGeoJSON('{OUT_AFTER_GEOJSON}')" style="margin:4px;">Download After GeoJSON</button>
      <button onclick="window.print()" style="margin:4px;">Export / Print Map</button>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    # Add JS function to fetch downloadable GeoJSON files (they were exported by the script into same folder)
    js_download = f"""
    <script>
    function downloadGeoJSON(filename) {{
        // Try to fetch file relative to HTML location and trigger download
        fetch(filename).then(resp => {{
            if (!resp.ok) {{
                alert("GeoJSON file not found: " + filename + "\\n(Ensure the HTML and the geojson file are in same folder.)");
                return;
            }}
            return resp.blob();
        }}).then(blob => {{
            if (!blob) return;
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = filename;
            document.body.appendChild(a);
            a.click();
            a.remove();
            URL.revokeObjectURL(url);
        }}).catch(err => {{
            alert("Error downloading: " + err);
        }});
    }}
    </script>
    """
    m.get_root().html.add_child(folium.Element(js_download))

    # Layer control and save
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(OUT_HTML)
    print(f"Saved interactive map: {OUT_HTML}")

    # summary (also write file)
    summary_lines = [
        f"Run at: {datetime.utcnow().isoformat()} UTC",
        f"Assignment before: greedy",
        f"Assignment after: {ASSIGNMENT_METHOD}",
        f"Vehicles: {NUM_VEHICLES}, Customers: {NUM_CUSTOMERS}, Capacity: {VEH_CAPACITY}",
        f"Total KM before: {total_km_before:.2f} km",
        f"Total KM after:  {total_km_after:.2f} km",
        f"Total CO2 before (kg): {total_co2_before:.2f}",
        f"Total CO2 after  (kg): {total_co2_after:.2f}",
        f"Files: {OUT_BEFORE_GEOJSON}, {OUT_AFTER_GEOJSON}, {OUT_HTML}"
    ]
    Path(OUT_SUMMARY).write_text("\n".join(summary_lines))
    print("Summary written to", OUT_SUMMARY)
    print("\n".join(summary_lines))
    print("Done. Open the HTML and use the legend, popups, download buttons, and Export/Print.")

if __name__ == "__main__":
    main()
