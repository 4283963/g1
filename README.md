# Industrial Drone Dispatch & Real-time Trajectory Rendering System

A multi-module system for simulating and visualizing industrial AGV drones in a 3D warehouse environment with real-time collision detection using WebGPU Compute Shaders.

## Architecture

### 1. `shared-protocol/`
- Protobuf definitions for drone state, collision alerts, and batch messages
- Standardizes communication between backend and frontend

### 2. `backend-stream/` (Python)
- WebSocket server simulating multiple drones in a 3D warehouse space
- Generates realistic drone movement patterns with battery consumption
- Streams drone state data at 20Hz to connected clients

### 3. `frontend-webgpu/` (Native WebGPU)
- High-performance 3D rendering of industrial warehouse environment
- **Compute Shader-based AABB collision detection** - runs entirely on GPU
- Real-time drone trajectory visualization
- Interactive camera controls

## Key Features

- **GPU-Accelerated Collision Detection**: Uses WebGPU Compute Shaders to calculate AABB bounding boxes and detect potential collisions in parallel
- **Real-time Data Streaming**: 20Hz update rate from backend simulation
- **Interactive 3D View**: Orbit camera with pan, zoom, and WASD controls
- **Battery Monitoring**: Visual battery indicators for each drone
- **Collision Alerts**: Visual warnings when drones are at risk of collision

## Getting Started

### Prerequisites
- Python 3.8+
- Node.js 18+
- A WebGPU-capable browser (Chrome 113+, Edge 113+, Safari 17+)

### Start Backend Simulation
```bash
./start-backend.sh
```
Runs on `ws://localhost:8765`

### Start Frontend
```bash
./start-frontend.sh
```
Open `http://localhost:8080` in your browser

## Controls

- **Mouse Drag**: Rotate camera view
- **Shift + Drag**: Pan camera
- **Scroll Wheel**: Zoom in/out
- **WASD Keys**: Pan camera
