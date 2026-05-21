import heapq
from dataclasses import dataclass
from typing import List, Tuple, Set, Dict, Optional


@dataclass
class Node:
    x: int
    y: int
    z: int
    g: float = 0
    h: float = 0
    f: float = 0
    parent: Optional['Node'] = None
    
    def __lt__(self, other):
        return self.f < other.f
    
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y and self.z == other.z
    
    def __hash__(self):
        return hash((self.x, self.y, self.z))
    
    def to_tuple(self):
        return (self.x, self.y, self.z)


class AStar3D:
    def __init__(self, grid_resolution: float = 5.0, min_height: float = 2.0):
        self.grid_resolution = grid_resolution
        self.min_height = min_height
        
        self.directions = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    self.directions.append((dx, dy, dz))
    
    def _world_to_grid(self, x: float, y: float, z: float) -> Tuple[int, int, int]:
        return (
            int(x / self.grid_resolution),
            int(y / self.grid_resolution),
            int(z / self.grid_resolution)
        )
    
    def _grid_to_world(self, gx: int, gy: int, gz: int) -> Tuple[float, float, float]:
        return (
            gx * self.grid_resolution + self.grid_resolution / 2,
            max(self.min_height, gy * self.grid_resolution + self.grid_resolution / 2),
            gz * self.grid_resolution + self.grid_resolution / 2
        )
    
    def _heuristic(self, a: Tuple[int, int, int], b: Tuple[int, int, int]) -> float:
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        dz = abs(a[2] - b[2])
        return (dx + dy + dz) * self.grid_resolution
    
    def _is_valid(self, node: Tuple[int, int, int], bounds: Tuple[float, float, float],
                  obstacles: Set[Tuple[int, int, int]]) -> bool:
        gx, gy, gz = node
        max_x = int(bounds[0] / self.grid_resolution)
        max_y = int(bounds[1] / self.grid_resolution)
        max_z = int(bounds[2] / self.grid_resolution)
        
        if gx < 0 or gx >= max_x or gy < 0 or gy >= max_y or gz < 0 or gz >= max_z:
            return False
        
        if gy * self.grid_resolution < self.min_height:
            return False
        
        if node in obstacles:
            return False
        
        return True
    
    def plan_path(self, start: Tuple[float, float, float], 
                  goal: Tuple[float, float, float],
                  bounds: Tuple[float, float, float],
                  obstacles: List[Tuple[float, float, float, float]],
                  max_iterations: int = 5000) -> List[Tuple[float, float, float]]:
        start_grid = self._world_to_grid(*start)
        goal_grid = self._world_to_grid(*goal)
        
        obstacle_set: Set[Tuple[int, int, int]] = set()
        for ox, oy, oz, radius in obstacles:
            ogx, ogy, ogz = self._world_to_grid(ox, oy, oz)
            grid_radius = max(1, int(radius / self.grid_resolution) + 1)
            for dx in range(-grid_radius, grid_radius + 1):
                for dy in range(-grid_radius, grid_radius + 1):
                    for dz in range(-grid_radius, grid_radius + 1):
                        dist = (dx**2 + dy**2 + dz**2) ** 0.5
                        if dist <= grid_radius:
                            obstacle_set.add((ogx + dx, ogy + dy, ogz + dz))
        
        start_node = Node(*start_grid)
        goal_node = Node(*goal_grid)
        
        open_list: List[Node] = []
        open_set: Dict[Tuple[int, int, int], Node] = {}
        closed_set: Set[Tuple[int, int, int]] = set()
        
        start_node.h = self._heuristic(start_grid, goal_grid)
        start_node.f = start_node.h
        
        heapq.heappush(open_list, start_node)
        open_set[start_node.to_tuple()] = start_node
        
        iterations = 0
        
        while open_list and iterations < max_iterations:
            iterations += 1
            current = heapq.heappop(open_list)
            current_tuple = current.to_tuple()
            
            if current_tuple in closed_set:
                continue
            
            if current_tuple == goal_grid:
                path = []
                node = current
                while node is not None:
                    world_pos = self._grid_to_world(node.x, node.y, node.z)
                    path.append(world_pos)
                    node = node.parent
                path.reverse()
                return self._smooth_path(path)
            
            closed_set.add(current_tuple)
            
            for dx, dy, dz in self.directions:
                neighbor_tuple = (current.x + dx, current.y + dy, current.z + dz)
                
                if neighbor_tuple in closed_set:
                    continue
                
                if not self._is_valid(neighbor_tuple, bounds, obstacle_set):
                    continue
                
                step_cost = self.grid_resolution * (dx**2 + dy**2 + dz**2) ** 0.5
                g = current.g + step_cost
                
                existing_node = open_set.get(neighbor_tuple)
                if existing_node is None or g < existing_node.g:
                    neighbor = Node(*neighbor_tuple, g=g, parent=current)
                    neighbor.h = self._heuristic(neighbor_tuple, goal_grid)
                    neighbor.f = neighbor.g + neighbor.h
                    
                    if existing_node:
                        existing_node.g = g
                        existing_node.f = neighbor.f
                        existing_node.parent = current
                    else:
                        heapq.heappush(open_list, neighbor)
                        open_set[neighbor_tuple] = neighbor
        
        return []
    
    def _smooth_path(self, path: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        if len(path) < 3:
            return path
        
        smoothed = [path[0]]
        
        for i in range(1, len(path) - 1):
            prev = smoothed[-1]
            curr = path[i]
            next_p = path[i + 1]
            
            v1 = (curr[0] - prev[0], curr[1] - prev[1], curr[2] - prev[2])
            v2 = (next_p[0] - curr[0], next_p[1] - curr[1], next_p[2] - curr[2])
            
            dot = v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]
            len1 = (v1[0]**2 + v1[1]**2 + v1[2]**2) ** 0.5
            len2 = (v2[0]**2 + v2[1]**2 + v2[2]**2) ** 0.5
            
            if len1 == 0 or len2 == 0:
                smoothed.append(curr)
                continue
            
            angle = abs(dot / (len1 * len2))
            
            if angle < 0.98:
                smoothed.append(curr)
        
        smoothed.append(path[-1])
        return smoothed


class PathPlanner:
    def __init__(self, grid_resolution: float = 4.0):
        self.astar = AStar3D(grid_resolution=grid_resolution)
    
    def find_detour(self, start: Tuple[float, float, float],
                    original_goal: Tuple[float, float, float],
                    bounds: Tuple[float, float, float],
                    collision_point: Tuple[float, float, float],
                    other_drones: List[Tuple[float, float, float]],
                    collision_radius: float = 8.0) -> List[Tuple[float, float, float]]:
        obstacles = []
        
        obstacles.append((collision_point[0], collision_point[1], collision_point[2], collision_radius))
        
        for pos in other_drones:
            dist = ((pos[0] - start[0])**2 + (pos[1] - start[1])**2 + (pos[2] - start[2])**2) ** 0.5
            if dist > 2:
                obstacles.append((pos[0], pos[1], pos[2], 5.0))
        
        path = self.astar.plan_path(start, original_goal, bounds, obstacles)
        
        if not path:
            mid_point = (
                (start[0] + original_goal[0]) / 2,
                max(5.0, (start[1] + original_goal[1]) / 2 + 10),
                (start[2] + original_goal[2]) / 2
            )
            path1 = self.astar.plan_path(start, mid_point, bounds, obstacles)
            path2 = self.astar.plan_path(mid_point, original_goal, bounds, obstacles)
            if path1 and path2:
                path = path1 + path2[1:]
            elif path1:
                path = path1
        
        return path
