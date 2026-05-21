import asyncio
import json
import random
import time
import websockets
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Set
from astar import PathPlanner

WAREHOUSE_WIDTH = 200.0
WAREHOUSE_HEIGHT = 80.0
WAREHOUSE_DEPTH = 150.0
DRONE_COUNT = 60
UPDATE_INTERVAL = 0.05
COLLISION_COOLDOWN = 3.0

path_planner = PathPlanner(grid_resolution=4.0)


@dataclass
class Drone:
    id: str
    x: float
    y: float
    z: float
    vx: float = 0
    vy: float = 0
    vz: float = 0
    battery: float = 100.0
    target_x: float = 0
    target_y: float = 0
    target_z: float = 0
    waypoints: List[Tuple[float, float, float]] = field(default_factory=list)
    current_waypoint_index: int = 0
    is_avoiding: bool = False
    last_collision_time: float = 0
    path_transition_progress: float = 0
    original_target: Tuple[float, float, float] = None

    def update(self, dt: float, all_drones: List['Drone']):
        self.battery = max(0.0, self.battery - dt * 0.1)
        if self.battery <= 0:
            self.vx = self.vy = self.vz = 0
            return

        if self.is_avoiding and self.waypoints:
            if self.current_waypoint_index < len(self.waypoints):
                target = self.waypoints[self.current_waypoint_index]
                self._move_towards(target, dt, speed=12.0)
                
                dist = self._distance_to(target)
                if dist < 2.0:
                    self.current_waypoint_index += 1
            else:
                self.is_avoiding = False
                self.waypoints = []
                self.current_waypoint_index = 0
                if self.original_target:
                    self.target_x, self.target_y, self.target_z = self.original_target
                    self.original_target = None
        else:
            self._move_towards((self.target_x, self.target_y, self.target_z), dt, speed=8.0)
            
            dist = self._distance_to((self.target_x, self.target_y, self.target_z))
            if dist < 1.0:
                self._set_random_target()

        self._apply_bounds()

    def _move_towards(self, target: Tuple[float, float, float], dt: float, speed: float):
        dx = target[0] - self.x
        dy = target[1] - self.y
        dz = target[2] - self.z
        dist = (dx**2 + dy**2 + dz**2) ** 0.5

        if dist > 0.1:
            self.vx = (dx / dist) * speed
            self.vy = (dy / dist) * speed
            self.vz = (dz / dist) * speed

        self.x += self.vx * dt
        self.y += self.vy * dt
        self.z += self.vz * dt

    def _distance_to(self, target: Tuple[float, float, float]) -> float:
        return ((self.x - target[0])**2 + (self.y - target[1])**2 + (self.z - target[2])**2) ** 0.5

    def _set_random_target(self):
        self.target_x = random.uniform(10, WAREHOUSE_WIDTH - 10)
        self.target_y = random.uniform(5, WAREHOUSE_HEIGHT - 5)
        self.target_z = random.uniform(10, WAREHOUSE_DEPTH - 10)

    def _apply_bounds(self):
        self.x = max(2, min(WAREHOUSE_WIDTH - 2, self.x))
        self.y = max(3, min(WAREHOUSE_HEIGHT - 2, self.y))
        self.z = max(2, min(WAREHOUSE_DEPTH - 2, self.z))

    def start_avoidance(self, collision_point: Tuple[float, float, float], other_drones: List['Drone']):
        current_time = time.time()
        if current_time - self.last_collision_time < COLLISION_COOLDOWN:
            return None
            
        self.last_collision_time = current_time
        
        if self.original_target is None:
            self.original_target = (self.target_x, self.target_y, self.target_z)
        
        start = (self.x, self.y, self.z)
        goal = (self.target_x, self.target_y, self.target_z)
        bounds = (WAREHOUSE_WIDTH, WAREHOUSE_HEIGHT, WAREHOUSE_DEPTH)
        
        others = [(d.x, d.y, d.z) for d in other_drones if d.id != self.id]
        
        path = path_planner.find_detour(
            start=start,
            original_goal=goal,
            bounds=bounds,
            collision_point=collision_point,
            other_drones=others
        )
        
        if path and len(path) > 1:
            self.waypoints = path
            self.current_waypoint_index = 1
            self.is_avoiding = True
            return path
        
        return None

    def to_dict(self):
        return {
            "id": self.id,
            "position": {"x": self.x, "y": self.y, "z": self.z},
            "velocity": {"x": self.vx, "y": self.vy, "z": self.vz},
            "battery": self.battery,
            "timestamp": int(time.time() * 1000),
            "is_avoiding": self.is_avoiding
        }


drones: List[Drone] = []
drone_map: Dict[str, Drone] = {}
connected_clients: Set[websockets.WebSocketServerProtocol] = set()


def init_drones():
    drones.clear()
    drone_map.clear()
    for i in range(DRONE_COUNT):
        drone = Drone(
            id=f"drone-{i:02d}",
            x=random.uniform(15, WAREHOUSE_WIDTH - 15),
            y=random.uniform(8, WAREHOUSE_HEIGHT - 8),
            z=random.uniform(15, WAREHOUSE_DEPTH - 15),
        )
        drone._set_random_target()
        drones.append(drone)
        drone_map[drone.id] = drone


async def broadcast(message: str):
    if connected_clients:
        disconnected = set()
        for client in connected_clients:
            try:
                await client.send(message)
            except:
                disconnected.add(client)
        connected_clients.difference_update(disconnected)


async def handle_collision_feedback(data: dict):
    alerts = data.get("alerts", [])
    processed_drones = set()
    
    for alert in alerts:
        drone_a_id = alert.get("drone_a_id")
        drone_b_id = alert.get("drone_b_id")
        collision_point = alert.get("collision_point", {})
        cp = (
            collision_point.get("x", 0),
            collision_point.get("y", 0),
            collision_point.get("z", 0)
        )
        
        trajectory_updates = []
        
        for drone_id in [drone_a_id, drone_b_id]:
            if drone_id and drone_id in drone_map and drone_id not in processed_drones:
                drone = drone_map[drone_id]
                path = drone.start_avoidance(cp, drones)
                
                if path:
                    processed_drones.add(drone_id)
                    waypoints = [
                        {"position": {"x": p[0], "y": p[1], "z": p[2]}, "speed": 12.0}
                        for p in path
                    ]
                    trajectory_updates.append({
                        "drone_id": drone_id,
                        "waypoints": waypoints,
                        "timestamp": int(time.time() * 1000),
                        "transition_duration": 2.0
                    })
        
        if trajectory_updates:
            update_msg = json.dumps({
                "type": "trajectory_update",
                "updates": trajectory_updates,
                "batch_timestamp": int(time.time() * 1000)
            })
            await broadcast(update_msg)


async def handle_client(websocket: websockets.WebSocketServerProtocol):
    print(f"Client connected: {websocket.remote_address}")
    connected_clients.add(websocket)
    
    try:
        await websocket.send(
            json.dumps(
                {
                    "type": "config",
                    "warehouse": {
                        "width": WAREHOUSE_WIDTH,
                        "height": WAREHOUSE_HEIGHT,
                        "depth": WAREHOUSE_DEPTH,
                    },
                }
            )
        )

        async def receive_loop():
            try:
                async for message in websocket:
                    try:
                        data = json.loads(message)
                        msg_type = data.get("type")
                        
                        if msg_type == "collision_feedback":
                            await handle_collision_feedback(data)
                    except json.JSONDecodeError:
                        print(f"Invalid JSON from {websocket.remote_address}")
            except websockets.exceptions.ConnectionClosed:
                pass
        
        receive_task = asyncio.create_task(receive_loop())

        last_time = time.time()
        while True:
            current_time = time.time()
            dt = current_time - last_time
            last_time = current_time

            for drone in drones:
                drone.update(dt, drones)

            batch = {
                "type": "drone_batch",
                "drones": [d.to_dict() for d in drones],
                "batch_timestamp": int(current_time * 1000),
            }

            await broadcast(json.dumps(batch))
            await asyncio.sleep(UPDATE_INTERVAL)

    except websockets.exceptions.ConnectionClosed:
        print(f"Client disconnected: {websocket.remote_address}")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        connected_clients.discard(websocket)
        receive_task.cancel()


async def main():
    init_drones()
    print(f"Drone simulation server starting on ws://0.0.0.0:8765")
    print(f"Simulating {DRONE_COUNT} drones in {WAREHOUSE_WIDTH}x{WAREHOUSE_HEIGHT}x{WAREHOUSE_DEPTH} warehouse")
    print(f"A* Path Planner initialized with 4m grid resolution")
    async with websockets.serve(handle_client, "0.0.0.0", 8765):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
