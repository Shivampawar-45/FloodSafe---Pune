import heapq
from flood_detection import PUNE_NODES, PUNE_EDGES, compute_flood_risks, get_risk_level

def dijkstra(graph, start, end, risks, flood_weight):
    dist = {n: float("inf") for n in graph}
    dist[start] = 0
    prev = {n: None for n in graph}
    pq = [(0, start)]
    while pq:
        cost, u = heapq.heappop(pq)
        if cost > dist[u]:
            continue
        if u == end:
            break
        for v, km in graph.get(u, {}).items():
            penalty = risks.get(v, 0) * flood_weight
            nc = dist[u] + km + penalty
            if nc < dist[v]:
                dist[v] = nc
                prev[v] = u
                heapq.heappush(pq, (nc, v))
    path = []
    node = end
    while node:
        path.append(node)
        node = prev[node]
    path.reverse()
    return path if path and path[0] == start else []

def path_stats(path, risks):
    km = sum(
        (PUNE_EDGES.get(path[i], {}).get(path[i+1], 0))
        for i in range(len(path)-1)
    )
    scores = [risks.get(n, 0) for n in path]
    flooded = [n for n in path if risks.get(n, 0) >= 0.55]
    return {
        "distance_km": round(km, 2),
        "eta_minutes": round(km / 30 * 60, 1),
        "max_risk": round(max(scores), 3),
        "flooded_nodes": flooded,
        "risk_level": get_risk_level(max(scores))
    }

def find_routes(source, destination, rainfall_mm=65.0):
    risks = compute_flood_risks(rainfall_mm)
    p1 = dijkstra(PUNE_EDGES, source, destination, risks, 0)
    p2 = dijkstra(PUNE_EDGES, source, destination, risks, 15)
    p3 = dijkstra(PUNE_EDGES, source, destination, risks, 6)
    paths = []
    seen = []
    for p in [p1, p2, p3]:
        if p and p not in seen:
            paths.append(p)
            seen.append(p)
    while len(paths) < 3 and paths:
        paths.append(paths[-1])
    labels = ["Fastest Route", "Safest Route", "Balanced Route"]
    routes = []
    for i, path in enumerate(paths[:3]):
        s = path_stats(path, risks)
        routes.append({"label": labels[i], "path": path, **s})
    return {
        "source": source,
        "destination": destination,
        "rainfall_mm_hr": rainfall_mm,
        "flood_risks": risks,
        "routes": routes
    }
