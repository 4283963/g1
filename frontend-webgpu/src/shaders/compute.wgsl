struct DroneData {
    position: vec3f,
    padding: f32,
    velocity: vec3f,
    battery: f32,
};

struct AABB {
    min: vec3f,
    pad1: f32,
    max: vec3f,
    pad2: f32,
    center: vec3f,
    pad3: f32,
};

struct CollisionPair {
    indexA: u32,
    indexB: u32,
    distance: f32,
    pad: f32,
    collisionPoint: vec3f,
    pad2: f32,
};

@group(0) @binding(0) var<storage, read> droneData: array<DroneData>;
@group(0) @binding(1) var<storage, read_write> aabbData: array<AABB>;
@group(0) @binding(2) var<storage, read_write> collisionPairs: array<CollisionPair>;
@group(0) @binding(3) var<storage, read_write> collisionCount: atomic<u32>;

const DRONE_RADIUS: f32 = 2.0;
const COLLISION_THRESHOLD: f32 = 5.0;

@compute @workgroup_size(128)
fn computeAABB(@builtin(global_invocation_id) globalId: vec3u) {
    let idx = globalId.x;
    let droneCount = arrayLength(&droneData);
    
    if (idx >= droneCount) {
        return;
    }
    
    let pos = droneData[idx].position;
    var aabb: AABB;
    aabb.min = pos - vec3f(DRONE_RADIUS, DRONE_RADIUS, DRONE_RADIUS);
    aabb.max = pos + vec3f(DRONE_RADIUS, DRONE_RADIUS, DRONE_RADIUS);
    aabb.center = pos;
    
    aabbData[idx] = aabb;
}

@compute @workgroup_size(64)
fn computeCollisions(@builtin(global_invocation_id) globalId: vec3u) {
    let idx = globalId.x;
    let droneCount = arrayLength(&droneData);
    
    if (idx >= droneCount) {
        return;
    }
    
    let aabbA = aabbData[idx];
    let centerA = aabbA.center;
    
    for (var j = idx + 1u; j < droneCount; j++) {
        let aabbB = aabbData[j];
        let centerB = aabbB.center;
        
        let distX = abs(centerA.x - centerB.x);
        let distY = abs(centerA.y - centerB.y);
        let distZ = abs(centerA.z - centerB.z);
        
        if (distX < COLLISION_THRESHOLD && distY < COLLISION_THRESHOLD && distZ < COLLISION_THRESHOLD) {
            let overlap = all(
                aabbA.min <= aabbB.max && aabbA.max >= aabbB.min
            );
            
            if (overlap) {
                let distance = sqrt(distX * distX + distY * distY + distZ * distZ);
                
                if (distance < COLLISION_THRESHOLD) {
                    let pairIdx = atomicAdd(&collisionCount, 1u);
                    if (pairIdx < arrayLength(&collisionPairs)) {
                        var pair: CollisionPair;
                        pair.indexA = idx;
                        pair.indexB = j;
                        pair.distance = distance;
                        pair.collisionPoint = (centerA + centerB) * 0.5;
                        collisionPairs[pairIdx] = pair;
                    }
                }
            }
        }
    }
}
