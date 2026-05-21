import { mat4Perspective, mat4LookAt, mat4Multiply } from './math.js';

const MAX_DRONES = 256;
const MAX_COLLISIONS = 512;
const DRONE_SIZE = 1.5;
const MAX_WAYPOINTS_PER_DRONE = 32;
const MAX_TRAJECTORY_LINES = 2048;

let device, context, format;
let uniformBuffer, uniformBindGroup;
let droneVertexBuffer, droneColorBuffer;
let instanceBuffer;
let warehouseVertexBuffer, warehouseIndexBuffer, warehouseIndexCount;
let gridVertexBuffer, gridVertexCount;
let droneStorageBuffer, aabbStorageBuffer, collisionStorageBuffer, collisionCountBuffer;
let computeBindGroup;
let renderPipeline, linePipeline, droneInstancedPipeline, trajectoryPipeline;
let computeAABBPipeline, computeCollisionPipeline;

let depthTexture = null;
let depthTextureView = null;

let collisionCountStaging = null;
let collisionDataStaging = null;
let stagingBuffers = [];
let currentStagingIndex = 0;
const STAGING_BUFFER_COUNT = 3;

let droneDataArray = null;
let instanceDataArray = null;

let isReadingCollisions = false;
let pendingCollisionRead = false;

let trajectoryVertexBuffer = null;
let trajectoryVertexData = null;
let trajectoryVertexCount = 0;

let droneTrajectories = new Map();
let lastCollisionFeedback = 0;
const COLLISION_FEEDBACK_INTERVAL = 500;

let camera = {
    position: [120, 80, 120],
    target: [50, 25, 40],
    up: [0, 1, 0],
    fov: Math.PI / 4,
    aspect: 1,
    near: 0.1,
    far: 500
};

let controls = {
    isDragging: false,
    lastX: 0,
    lastY: 0,
    yaw: -Math.PI / 4,
    pitch: -0.4,
    distance: 150,
    panX: 0,
    panY: 0
};

let drones = [];
let droneMap = new Map();
let collisions = [];
let warehouseConfig = { width: 200, height: 80, depth: 150 };
let ws = null;
let frameCount = 0;
let lastFpsTime = performance.now();

const canvas = document.getElementById('canvas');

function catmullRom(p0, p1, p2, p3, t) {
    const t2 = t * t;
    const t3 = t2 * t;
    
    return [
        0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2*p0[0] - 5*p1[0] + 4*p2[0] - p3[0]) * t2 + (-p0[0] + 3*p1[0] - 3*p2[0] + p3[0]) * t3),
        0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2*p0[1] - 5*p1[1] + 4*p2[1] - p3[1]) * t2 + (-p0[1] + 3*p1[1] - 3*p2[1] + p3[1]) * t3),
        0.5 * ((2 * p1[2]) + (-p0[2] + p2[2]) * t + (2*p0[2] - 5*p1[2] + 4*p2[2] - p3[2]) * t2 + (-p0[2] + 3*p1[2] - 3*p2[2] + p3[2]) * t3)
    ];
}

function lerp(a, b, t) {
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

async function initWebGPU() {
    if (!navigator.gpu) {
        throw new Error('WebGPU not supported');
    }
    
    const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance'
    });
    if (!adapter) {
        throw new Error('No GPU adapter found');
    }
    
    device = await adapter.requestDevice({
        requiredLimits: {
            maxStorageBufferBindingSize: 16 * 1024 * 1024,
            maxBufferSize: 16 * 1024 * 1024
        }
    });
    
    device.lost.then((info) => {
        console.warn('Device lost:', info.message);
        if (info.reason !== 'destroyed') {
            setTimeout(() => location.reload(), 1000);
        }
    });
    
    context = canvas.getContext('webgpu');
    format = navigator.gpu.getPreferredCanvasFormat();
    
    context.configure({
        device,
        format,
        alphaMode: 'premultiplied'
    });
    
    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);
}

function resizeCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = window.innerWidth * dpr;
    canvas.height = window.innerHeight * dpr;
    canvas.style.width = window.innerWidth + 'px';
    canvas.style.height = window.innerHeight + 'px';
    camera.aspect = canvas.width / canvas.height;
    
    if (depthTexture) {
        depthTexture.destroy();
    }
    
    depthTexture = device.createTexture({
        size: [canvas.width, canvas.height],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT
    });
    depthTextureView = depthTexture.createView();
}

async function loadShader(url) {
    const response = await fetch(url);
    return await response.text();
}

function createWarehouse() {
    const w = warehouseConfig.width;
    const h = warehouseConfig.height;
    const d = warehouseConfig.depth;
    
    const vertices = new Float32Array([
        -1, 0, -1, 0.15, 0.15, 0.2,
         1, 0, -1, 0.15, 0.15, 0.2,
         1, 0,  1, 0.15, 0.15, 0.2,
        -1, 0,  1, 0.15, 0.15, 0.2,
        
        -1, h, -1, 0.1, 0.1, 0.15,
         1, h, -1, 0.1, 0.1, 0.15,
         1, h,  1, 0.1, 0.1, 0.15,
        -1, h,  1, 0.1, 0.1, 0.15,
    ]);
    
    const scaleMat = (sx, sy, sz) => {
        const m = new Float32Array(16);
        m[0] = sx; m[5] = sy; m[10] = sz; m[15] = 1;
        return m;
    };
    
    const translateMat = (tx, ty, tz) => {
        const m = new Float32Array(16);
        m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
        m[12] = tx; m[13] = ty; m[14] = tz;
        return m;
    };
    
    const multiply = (a, b) => {
        const result = new Float32Array(16);
        for (let i = 0; i < 4; i++) {
            for (let j = 0; j < 4; j++) {
                result[i * 4 + j] = 
                    a[i * 4] * b[j] +
                    a[i * 4 + 1] * b[4 + j] +
                    a[i * 4 + 2] * b[8 + j] +
                    a[i * 4 + 3] * b[12 + j];
            }
        }
        return result;
    };
    
    const transformVertex = (v, m) => {
        const x = v[0], y = v[1], z = v[2];
        return [
            m[0] * x + m[4] * y + m[8] * z + m[12],
            m[1] * x + m[5] * y + m[9] * z + m[13],
            m[2] * x + m[6] * y + m[10] * z + m[14]
        ];
    };
    
    const walls = [];
    
    const floorTransform = multiply(translateMat(w/2, 0, d/2), scaleMat(w/2, 1, d/2));
    for (let i = 0; i < 4; i++) {
        const v = vertices.slice(i * 6, i * 6 + 3);
        const transformed = transformVertex(v, floorTransform);
        walls.push(...transformed, 0.12, 0.12, 0.18);
    }
    
    const ceilingTransform = multiply(translateMat(w/2, h, d/2), scaleMat(w/2, 1, d/2));
    for (let i = 0; i < 4; i++) {
        const v = vertices.slice(i * 6, i * 6 + 3);
        const transformed = transformVertex(v, ceilingTransform);
        walls.push(...transformed, 0.08, 0.08, 0.12);
    }
    
    const wallThickness = 0.5;
    
    const backWallTransform = multiply(translateMat(w/2, h/2, 0), scaleMat(w/2, h/2, wallThickness));
    for (let i = 0; i < 4; i++) {
        const v = vertices.slice(i * 6, i * 6 + 3);
        const transformed = transformVertex(v, backWallTransform);
        walls.push(...transformed, 0.1, 0.12, 0.15);
    }
    
    const frontWallTransform = multiply(translateMat(w/2, h/2, d), scaleMat(w/2, h/2, wallThickness));
    for (let i = 0; i < 4; i++) {
        const v = vertices.slice(i * 6, i * 6 + 3);
        const transformed = transformVertex(v, frontWallTransform);
        walls.push(...transformed, 0.1, 0.12, 0.15);
    }
    
    const leftWallTransform = multiply(translateMat(0, h/2, d/2), scaleMat(wallThickness, h/2, d/2));
    for (let i = 0; i < 4; i++) {
        const v = vertices.slice(i * 6, i * 6 + 3);
        const transformed = transformVertex(v, leftWallTransform);
        walls.push(...transformed, 0.11, 0.13, 0.16);
    }
    
    const rightWallTransform = multiply(translateMat(w, h/2, d/2), scaleMat(wallThickness, h/2, d/2));
    for (let i = 0; i < 4; i++) {
        const v = vertices.slice(i * 6, i * 6 + 3);
        const transformed = transformVertex(v, rightWallTransform);
        walls.push(...transformed, 0.11, 0.13, 0.16);
    }
    
    const indices = new Uint16Array([
        0, 1, 2, 0, 2, 3,
        4, 6, 5, 4, 7, 6,
        8, 9, 10, 8, 10, 11,
        12, 14, 13, 12, 15, 14,
        16, 17, 18, 16, 18, 19,
        20, 22, 21, 20, 23, 22,
    ]);
    
    if (warehouseVertexBuffer) {
        warehouseVertexBuffer.destroy();
        warehouseIndexBuffer.destroy();
    }
    
    warehouseVertexBuffer = device.createBuffer({
        size: walls.byteLength,
        usage: GPUBufferUsage.VERTEX,
        mappedAtCreation: true
    });
    new Float32Array(warehouseVertexBuffer.getMappedRange()).set(walls);
    warehouseVertexBuffer.unmap();
    
    warehouseIndexBuffer = device.createBuffer({
        size: indices.byteLength,
        usage: GPUBufferUsage.INDEX,
        mappedAtCreation: true
    });
    new Uint16Array(warehouseIndexBuffer.getMappedRange()).set(indices);
    warehouseIndexBuffer.unmap();
    
    warehouseIndexCount = indices.length;
    
    createGrid();
}

function createGrid() {
    const w = warehouseConfig.width;
    const d = warehouseConfig.depth;
    const gridSize = 5;
    
    const vertices = [];
    const gridColor = [0.2, 0.3, 0.5];
    
    for (let x = 0; x <= w; x += gridSize) {
        vertices.push(x, 0.02, 0, ...gridColor);
        vertices.push(x, 0.02, d, ...gridColor);
    }
    
    for (let z = 0; z <= d; z += gridSize) {
        vertices.push(0, 0.02, z, ...gridColor);
        vertices.push(w, 0.02, z, ...gridColor);
    }
    
    const gridData = new Float32Array(vertices);
    
    if (gridVertexBuffer) {
        gridVertexBuffer.destroy();
    }
    
    gridVertexBuffer = device.createBuffer({
        size: gridData.byteLength,
        usage: GPUBufferUsage.VERTEX,
        mappedAtCreation: true
    });
    new Float32Array(gridVertexBuffer.getMappedRange()).set(gridData);
    gridVertexBuffer.unmap();
    
    gridVertexCount = vertices.length / 6;
}

function createDroneGeometry() {
    const s = DRONE_SIZE;
    const vertices = new Float32Array([
        -s * 0.8, 0, -s * 0.3,
         s * 0.8, 0, -s * 0.3,
         s * 0.8, 0,  s * 0.3,
        -s * 0.8, 0,  s * 0.3,
        
        0, s * 0.4, 0,
        
        -s, -s * 0.1, -s,
         s, -s * 0.1, -s,
         s, -s * 0.1,  s,
        -s, -s * 0.1,  s,
    ]);
    
    const colors = new Float32Array([
        0.3, 0.6, 1.0,
        0.3, 0.6, 1.0,
        0.3, 0.6, 1.0,
        0.3, 0.6, 1.0,
        0.8, 0.8, 0.3,
        0.2, 0.4, 0.8,
        0.2, 0.4, 0.8,
        0.2, 0.4, 0.8,
        0.2, 0.4, 0.8,
    ]);
    
    droneVertexBuffer = device.createBuffer({
        size: vertices.byteLength,
        usage: GPUBufferUsage.VERTEX,
        mappedAtCreation: true
    });
    new Float32Array(droneVertexBuffer.getMappedRange()).set(vertices);
    droneVertexBuffer.unmap();
    
    droneColorBuffer = device.createBuffer({
        size: colors.byteLength,
        usage: GPUBufferUsage.VERTEX,
        mappedAtCreation: true
    });
    new Float32Array(droneColorBuffer.getMappedRange()).set(colors);
    droneColorBuffer.unmap();
    
    const instanceStride = 8;
    instanceBuffer = device.createBuffer({
        size: MAX_DRONES * instanceStride * 4,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST
    });
    
    droneDataArray = new Float32Array(MAX_DRONES * 8);
    instanceDataArray = new Float32Array(MAX_DRONES * 8);
}

function createBuffers() {
    const droneStride = 8;
    droneStorageBuffer = device.createBuffer({
        size: MAX_DRONES * droneStride * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    });
    
    const aabbStride = 12;
    aabbStorageBuffer = device.createBuffer({
        size: MAX_DRONES * aabbStride * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    });
    
    const collisionStride = 8;
    collisionStorageBuffer = device.createBuffer({
        size: MAX_COLLISIONS * collisionStride * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    });
    
    collisionCountBuffer = device.createBuffer({
        size: 256,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    });
    
    uniformBuffer = device.createBuffer({
        size: 20 * 4,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
    
    for (let i = 0; i < STAGING_BUFFER_COUNT; i++) {
        stagingBuffers.push({
            count: device.createBuffer({
                size: 256,
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
            }),
            data: device.createBuffer({
                size: MAX_COLLISIONS * 32,
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
            }),
            busy: false
        });
    }
    
    trajectoryVertexData = new Float32Array(MAX_TRAJECTORY_LINES * 6);
    trajectoryVertexBuffer = device.createBuffer({
        size: trajectoryVertexData.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST
    });
}

async function createPipelines() {
    const vertexShaderCode = await loadShader('./src/shaders/vertex.wgsl');
    const fragmentShaderCode = await loadShader('./src/shaders/fragment.wgsl');
    const lineShaderCode = await loadShader('./src/shaders/line_vertex.wgsl');
    const computeShaderCode = await loadShader('./src/shaders/compute.wgsl');
    
    const vertexShader = device.createShaderModule({ code: vertexShaderCode });
    const fragmentShader = device.createShaderModule({ code: fragmentShaderCode });
    const lineShader = device.createShaderModule({ code: lineShaderCode });
    const computeShader = device.createShaderModule({ code: computeShaderCode });
    
    const bindGroupLayout = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }
        ]
    });
    
    uniformBindGroup = device.createBindGroup({
        layout: bindGroupLayout,
        entries: [
            { binding: 0, resource: { buffer: uniformBuffer } }
        ]
    });
    
    const pipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [bindGroupLayout]
    });
    
    renderPipeline = device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: {
            module: vertexShader,
            entryPoint: 'vs_main',
            buffers: [
                {
                    arrayStride: 6 * 4,
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x3' },
                        { shaderLocation: 1, offset: 3 * 4, format: 'float32x3' }
                    ]
                }
            ]
        },
        fragment: {
            module: fragmentShader,
            entryPoint: 'fs_main',
            targets: [{ format }]
        },
        primitive: {
            topology: 'triangle-list',
            cullMode: 'back'
        },
        depthStencil: {
            depthWriteEnabled: true,
            depthCompare: 'less',
            format: 'depth24plus'
        }
    });
    
    droneInstancedPipeline = device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: {
            module: vertexShader,
            entryPoint: 'vs_drone',
            buffers: [
                {
                    arrayStride: 3 * 4,
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x3' }
                    ]
                },
                {
                    arrayStride: 3 * 4,
                    attributes: [
                        { shaderLocation: 1, offset: 0, format: 'float32x3' }
                    ]
                },
                {
                    arrayStride: 8 * 4,
                    stepMode: 'instance',
                    attributes: [
                        { shaderLocation: 2, offset: 0, format: 'float32x3' },
                        { shaderLocation: 3, offset: 3 * 4, format: 'float32x3' },
                        { shaderLocation: 4, offset: 6 * 4, format: 'float32' }
                    ]
                }
            ]
        },
        fragment: {
            module: fragmentShader,
            entryPoint: 'fs_main',
            targets: [{ format }]
        },
        primitive: {
            topology: 'triangle-strip',
            cullMode: 'none'
        },
        depthStencil: {
            depthWriteEnabled: true,
            depthCompare: 'less',
            format: 'depth24plus'
        }
    });
    
    linePipeline = device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: {
            module: lineShader,
            entryPoint: 'vs_line',
            buffers: [
                {
                    arrayStride: 6 * 4,
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x3' },
                        { shaderLocation: 1, offset: 3 * 4, format: 'float32x3' }
                    ]
                }
            ]
        },
        fragment: {
            module: lineShader,
            entryPoint: 'fs_line',
            targets: [{ format, blend: {
                color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                alpha: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }
            }}]
        },
        primitive: {
            topology: 'line-list'
        },
        depthStencil: {
            depthWriteEnabled: true,
            depthCompare: 'less',
            format: 'depth24plus'
        }
    });
    
    trajectoryPipeline = device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: {
            module: lineShader,
            entryPoint: 'vs_line',
            buffers: [
                {
                    arrayStride: 6 * 4,
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x3' },
                        { shaderLocation: 1, offset: 3 * 4, format: 'float32x3' }
                    ]
                }
            ]
        },
        fragment: {
            module: lineShader,
            entryPoint: 'fs_line',
            targets: [{ format, blend: {
                color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                alpha: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }
            }}]
        },
        primitive: {
            topology: 'line-strip'
        },
        depthStencil: {
            depthWriteEnabled: false,
            depthCompare: 'less',
            format: 'depth24plus'
        }
    });
    
    const computeBindGroupLayout = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
        ]
    });
    
    computeBindGroup = device.createBindGroup({
        layout: computeBindGroupLayout,
        entries: [
            { binding: 0, resource: { buffer: droneStorageBuffer } },
            { binding: 1, resource: { buffer: aabbStorageBuffer } },
            { binding: 2, resource: { buffer: collisionStorageBuffer } },
            { binding: 3, resource: { buffer: collisionCountBuffer } }
        ]
    });
    
    const computePipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [computeBindGroupLayout]
    });
    
    computeAABBPipeline = device.createComputePipeline({
        layout: computePipelineLayout,
        compute: {
            module: computeShader,
            entryPoint: 'computeAABB'
        }
    });
    
    computeCollisionPipeline = device.createComputePipeline({
        layout: computePipelineLayout,
        compute: {
            module: computeShader,
            entryPoint: 'computeCollisions'
        }
    });
}

function updateCamera() {
    const target = [
        warehouseConfig.width / 2 + controls.panX,
        warehouseConfig.height / 2 + controls.panY,
        warehouseConfig.depth / 2
    ];
    
    camera.target = target;
    
    const offsetX = Math.sin(controls.yaw) * Math.cos(controls.pitch) * controls.distance;
    const offsetY = Math.sin(controls.pitch) * controls.distance;
    const offsetZ = Math.cos(controls.yaw) * Math.cos(controls.pitch) * controls.distance;
    
    camera.position = [
        target[0] + offsetX,
        target[1] - offsetY,
        target[2] + offsetZ
    ];
}

function updateUniforms() {
    const proj = mat4Perspective(camera.fov, camera.aspect, camera.near, camera.far);
    const view = mat4LookAt(camera.position, camera.target, camera.up);
    const viewProj = mat4Multiply(proj, view);
    
    const data = new Float32Array(20);
    data.set(viewProj, 0);
    data[16] = warehouseConfig.width;
    data[17] = warehouseConfig.height;
    data[18] = warehouseConfig.depth;
    
    device.queue.writeBuffer(uniformBuffer, 0, data);
}

function updateDroneBuffers() {
    const droneCount = drones.length;
    if (droneCount === 0) return;
    
    const effectiveCount = Math.min(droneCount, MAX_DRONES);
    
    const collisionSet = new Set();
    for (const col of collisions) {
        collisionSet.add(col.indexA);
        collisionSet.add(col.indexB);
    }
    
    for (let i = 0; i < effectiveCount; i++) {
        const drone = drones[i];
        const baseOffset = i * 8;
        
        droneDataArray[baseOffset] = drone.position.x;
        droneDataArray[baseOffset + 1] = drone.position.y;
        droneDataArray[baseOffset + 2] = drone.position.z;
        droneDataArray[baseOffset + 3] = 0;
        
        droneDataArray[baseOffset + 4] = drone.velocity.x;
        droneDataArray[baseOffset + 5] = drone.velocity.y;
        droneDataArray[baseOffset + 6] = drone.velocity.z;
        droneDataArray[baseOffset + 7] = drone.battery;
        
        instanceDataArray[baseOffset] = drone.position.x;
        instanceDataArray[baseOffset + 1] = drone.position.y;
        instanceDataArray[baseOffset + 2] = drone.position.z;
        
        if (collisionSet.has(i)) {
            instanceDataArray[baseOffset + 3] = 1.0;
            instanceDataArray[baseOffset + 4] = 0.2;
            instanceDataArray[baseOffset + 5] = 0.2;
        } else if (drone.is_avoiding) {
            instanceDataArray[baseOffset + 3] = 1.0;
            instanceDataArray[baseOffset + 4] = 0.6;
            instanceDataArray[baseOffset + 5] = 0.2;
        } else {
            const batteryRatio = drone.battery / 100;
            instanceDataArray[baseOffset + 3] = 0.3 + (1 - batteryRatio) * 0.3;
            instanceDataArray[baseOffset + 4] = 0.5 + batteryRatio * 0.3;
            instanceDataArray[baseOffset + 5] = 1.0;
        }
        
        instanceDataArray[baseOffset + 6] = 1.0 + (drone.battery / 100) * 0.3;
        instanceDataArray[baseOffset + 7] = 0;
    }
    
    const droneBytes = effectiveCount * 8 * 4;
    device.queue.writeBuffer(droneStorageBuffer, 0, droneDataArray, 0, droneBytes / 4);
    device.queue.writeBuffer(instanceBuffer, 0, instanceDataArray, 0, droneBytes / 4);
}

function updateTrajectoryBuffers() {
    let vertexIndex = 0;
    const maxVertices = MAX_TRAJECTORY_LINES * 2;
    
    for (const [droneId, traj] of droneTrajectories) {
        if (!traj.waypoints || traj.waypoints.length < 2) continue;
        if (vertexIndex >= maxVertices) break;
        
        const points = traj.waypoints;
        const isActive = traj.isActive;
        const alpha = isActive ? 0.9 : 0.3;
        const r = isActive ? 1.0 : 0.5;
        const g = isActive ? 0.8 : 0.5;
        const b = isActive ? 0.2 : 0.5;
        
        const segments = Math.min(20, (points.length - 1) * 5);
        for (let i = 0; i < segments && vertexIndex < maxVertices; i++) {
            const t = i / (segments - 1);
            const totalIdx = t * (points.length - 1);
            const idx = Math.floor(totalIdx);
            const localT = totalIdx - idx;
            
            let pos;
            if (points.length === 2) {
                pos = lerp(points[0], points[1], localT);
            } else {
                const p0 = points[Math.max(0, idx - 1)];
                const p1 = points[idx];
                const p2 = points[Math.min(points.length - 1, idx + 1)];
                const p3 = points[Math.min(points.length - 1, idx + 2)];
                pos = catmullRom(p0, p1, p2, p3, localT);
            }
            
            trajectoryVertexData[vertexIndex * 6] = pos[0];
            trajectoryVertexData[vertexIndex * 6 + 1] = pos[1];
            trajectoryVertexData[vertexIndex * 6 + 2] = pos[2];
            trajectoryVertexData[vertexIndex * 6 + 3] = r;
            trajectoryVertexData[vertexIndex * 6 + 4] = g;
            trajectoryVertexData[vertexIndex * 6 + 5] = b;
            
            vertexIndex++;
        }
        
        if (vertexIndex < maxVertices) {
            trajectoryVertexData[vertexIndex * 6] = 0;
            trajectoryVertexData[vertexIndex * 6 + 1] = -1000;
            trajectoryVertexData[vertexIndex * 6 + 2] = 0;
            trajectoryVertexData[vertexIndex * 6 + 3] = 0;
            trajectoryVertexData[vertexIndex * 6 + 4] = 0;
            trajectoryVertexData[vertexIndex * 6 + 5] = 0;
            vertexIndex++;
        }
    }
    
    trajectoryVertexCount = vertexIndex;
    if (trajectoryVertexCount > 0) {
        device.queue.writeBuffer(trajectoryVertexBuffer, 0, trajectoryVertexData, 0, trajectoryVertexCount * 6);
    }
}

function runComputePass() {
    if (drones.length === 0) return;
    
    const commandEncoder = device.createCommandEncoder();
    
    const clearData = new Uint32Array([0]);
    device.queue.writeBuffer(collisionCountBuffer, 0, clearData);
    
    const computePass = commandEncoder.beginComputePass();
    
    const effectiveCount = Math.min(drones.length, MAX_DRONES);
    
    computePass.setPipeline(computeAABBPipeline);
    computePass.setBindGroup(0, computeBindGroup);
    computePass.dispatchWorkgroups(Math.ceil(effectiveCount / 128));
    
    computePass.setPipeline(computeCollisionPipeline);
    computePass.dispatchWorkgroups(Math.ceil(effectiveCount / 64));
    
    computePass.end();
    
    device.queue.submit([commandEncoder.finish()]);
}

function render() {
    const commandEncoder = device.createCommandEncoder();
    
    const textureView = context.getCurrentTexture().createView();
    
    const renderPass = commandEncoder.beginRenderPass({
        colorAttachments: [{
            view: textureView,
            clearValue: { r: 0.03, g: 0.03, b: 0.05, a: 1 },
            loadOp: 'clear',
            storeOp: 'store'
        }],
        depthStencilAttachment: {
            view: depthTextureView,
            depthClearValue: 1,
            depthLoadOp: 'clear',
            depthStoreOp: 'store'
        }
    });
    
    renderPass.setBindGroup(0, uniformBindGroup);
    
    renderPass.setPipeline(linePipeline);
    renderPass.setVertexBuffer(0, gridVertexBuffer);
    renderPass.draw(gridVertexCount);
    
    renderPass.setPipeline(renderPipeline);
    renderPass.setVertexBuffer(0, warehouseVertexBuffer);
    renderPass.setIndexBuffer(warehouseIndexBuffer, 'uint16');
    renderPass.drawIndexed(warehouseIndexCount);
    
    if (trajectoryVertexCount > 0) {
        renderPass.setPipeline(trajectoryPipeline);
        renderPass.setVertexBuffer(0, trajectoryVertexBuffer);
        for (let i = 0; i < trajectoryVertexCount; i++) {
            if (trajectoryVertexData[i * 6 + 1] < -999) {
                continue;
            }
            let stripLength = 1;
            while (i + stripLength < trajectoryVertexCount && 
                   trajectoryVertexData[(i + stripLength) * 6 + 1] > -999) {
                stripLength++;
            }
            renderPass.draw(stripLength, 1, i);
            i += stripLength;
        }
    }
    
    if (drones.length > 0) {
        renderPass.setPipeline(droneInstancedPipeline);
        renderPass.setVertexBuffer(0, droneVertexBuffer);
        renderPass.setVertexBuffer(1, droneColorBuffer);
        renderPass.setVertexBuffer(2, instanceBuffer);
        renderPass.draw(9, Math.min(drones.length, MAX_DRONES));
    }
    
    renderPass.end();
    
    device.queue.submit([commandEncoder.finish()]);
}

async function readCollisionResults() {
    if (drones.length === 0 || isReadingCollisions) {
        pendingCollisionRead = true;
        return;
    }
    
    const staging = stagingBuffers[currentStagingIndex];
    if (staging.busy) {
        pendingCollisionRead = true;
        return;
    }
    
    isReadingCollisions = true;
    staging.busy = true;
    currentStagingIndex = (currentStagingIndex + 1) % STAGING_BUFFER_COUNT;
    
    try {
        const commandEncoder = device.createCommandEncoder();
        commandEncoder.copyBufferToBuffer(collisionCountBuffer, 0, staging.count, 0, 4);
        commandEncoder.copyBufferToBuffer(collisionStorageBuffer, 0, staging.data, 0, MAX_COLLISIONS * 32);
        device.queue.submit([commandEncoder.finish()]);
        
        await device.queue.onSubmittedWorkDone();
        
        await staging.count.mapAsync(GPUMapMode.READ);
        const countArray = new Uint32Array(staging.count.getMappedRange());
        const collisionCount = Math.min(countArray[0], MAX_COLLISIONS);
        staging.count.unmap();
        
        if (collisionCount > 0) {
            await staging.data.mapAsync(GPUMapMode.READ);
            const collisionData = new Float32Array(staging.data.getMappedRange());
            
            const newCollisions = [];
            for (let i = 0; i < collisionCount; i++) {
                const offset = i * 8;
                newCollisions.push({
                    indexA: collisionData[offset],
                    indexB: collisionData[offset + 1],
                    distance: collisionData[offset + 2],
                    collisionPoint: {
                        x: collisionData[offset + 4],
                        y: collisionData[offset + 5],
                        z: collisionData[offset + 6]
                    }
                });
            }
            collisions = newCollisions;
            staging.data.unmap();
            
            sendCollisionFeedback();
        } else {
            collisions = [];
        }
        
        updateUI();
    } catch (e) {
        console.warn('Collision read error:', e);
    } finally {
        staging.busy = false;
        isReadingCollisions = false;
        
        if (pendingCollisionRead) {
            pendingCollisionRead = false;
            setTimeout(readCollisionResults, 50);
        }
    }
}

function sendCollisionFeedback() {
    const now = performance.now();
    if (now - lastCollisionFeedback < COLLISION_FEEDBACK_INTERVAL) return;
    if (collisions.length === 0 || !ws || ws.readyState !== WebSocket.OPEN) return;
    
    lastCollisionFeedback = now;
    
    const alerts = [];
    for (const col of collisions) {
        const droneA = drones[col.indexA];
        const droneB = drones[col.indexB];
        if (droneA && droneB) {
            alerts.push({
                drone_a_id: droneA.id,
                drone_b_id: droneB.id,
                collision_point: col.collisionPoint,
                distance: col.distance,
                timestamp: Date.now()
            });
        }
    }
    
    if (alerts.length > 0) {
        const feedback = {
            type: 'collision_feedback',
            reporter_id: 'frontend',
            alerts: alerts,
            timestamp: Date.now()
        };
        ws.send(JSON.stringify(feedback));
    }
}

function handleTrajectoryUpdate(data) {
    const updates = data.updates || [];
    
    for (const update of updates) {
        const droneId = update.drone_id;
        const waypoints = update.waypoints || [];
        const transitionDuration = update.transition_duration || 2.0;
        
        if (waypoints.length > 0) {
            droneTrajectories.set(droneId, {
                waypoints: waypoints.map(wp => [wp.position.x, wp.position.y, wp.position.z]),
                startTime: performance.now(),
                duration: transitionDuration * 1000,
                isActive: true
            });
        }
    }
    
    setTimeout(() => {
        for (const update of updates) {
            const traj = droneTrajectories.get(update.drone_id);
            if (traj) {
                traj.isActive = false;
            }
        }
    }, 5000);
}

function updateUI() {
    document.getElementById('drone-count').textContent = drones.length;
    document.getElementById('collision-count').textContent = collisions.length;
    
    const warning = document.getElementById('collision-warning');
    warning.style.display = collisions.length > 0 ? 'block' : 'none';
    
    const droneList = document.getElementById('drone-list');
    droneList.innerHTML = '';
    
    const collisionSet = new Set();
    for (const col of collisions) {
        if (drones[col.indexA]) collisionSet.add(drones[col.indexA].id);
        if (drones[col.indexB]) collisionSet.add(drones[col.indexB].id);
    }
    
    const avoidingCount = [...droneTrajectories.values()].filter(t => t.isActive).length;
    if (avoidingCount > 0) {
        const infoDiv = document.createElement('div');
        infoDiv.style.background = 'rgba(251, 191, 36, 0.2)';
        infoDiv.style.border = '1px solid #fbbf24';
        infoDiv.style.borderRadius = '4px';
        infoDiv.style.padding = '8px';
        infoDiv.style.marginBottom = '10px';
        infoDiv.style.color = '#fbbf24';
        infoDiv.style.fontSize = '12px';
        infoDiv.textContent = `🌀 ${avoidingCount} drones performing avoidance maneuvers`;
        droneList.appendChild(infoDiv);
    }
    
    const displayCount = Math.min(drones.length, 20);
    for (let i = 0; i < displayCount; i++) {
        const drone = drones[i];
        const div = document.createElement('div');
        div.className = 'drone-item';
        
        const isColliding = collisionSet.has(drone.id);
        const isAvoiding = droneTrajectories.has(drone.id) && droneTrajectories.get(drone.id).isActive;
        const batteryClass = drone.battery > 60 ? 'battery-high' : drone.battery > 30 ? 'battery-medium' : 'battery-low';
        
        let statusIcon = '';
        if (isColliding) statusIcon = '⚠️';
        else if (isAvoiding) statusIcon = '🌀';
        
        div.innerHTML = `
            <div class="drone-id" style="${isColliding ? 'color: #f87171;' : isAvoiding ? 'color: #fbbf24;' : ''}">
                ${drone.id} ${statusIcon}
            </div>
            <div style="margin-top: 4px; color: #667788;">
                Pos: (${drone.position.x.toFixed(1)}, ${drone.position.y.toFixed(1)}, ${drone.position.z.toFixed(1)})
            </div>
            <div class="battery-bar">
                <div class="battery-fill ${batteryClass}" style="width: ${drone.battery.toFixed(1)}%"></div>
            </div>
        `;
        droneList.appendChild(div);
    }
    
    if (drones.length > displayCount) {
        const moreDiv = document.createElement('div');
        moreDiv.style.textAlign = 'center';
        moreDiv.style.color = '#667788';
        moreDiv.style.padding = '8px';
        moreDiv.textContent = `... and ${drones.length - displayCount} more drones`;
        droneList.appendChild(moreDiv);
    }
}

function connectWebSocket() {
    const statusEl = document.getElementById('connection-status');
    
    try {
        ws = new WebSocket('ws://localhost:8765');
        
        ws.onopen = () => {
            statusEl.textContent = 'Connected';
            statusEl.className = 'status-connected';
        };
        
        ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                
                if (data.type === 'config') {
                    warehouseConfig = data.warehouse;
                    camera.target = [warehouseConfig.width / 2, warehouseConfig.height / 2, warehouseConfig.depth / 2];
                    createWarehouse();
                } else if (data.type === 'drone_batch') {
                    drones = data.drones;
                    for (let i = 0; i < drones.length; i++) {
                        droneMap.set(drones[i].id, i);
                    }
                } else if (data.type === 'trajectory_update') {
                    handleTrajectoryUpdate(data);
                }
            } catch (e) {
                console.error('Parse error:', e);
            }
        };
        
        ws.onclose = () => {
            statusEl.textContent = 'Disconnected';
            statusEl.className = 'status-disconnected';
            setTimeout(connectWebSocket, 2000);
        };
        
        ws.onerror = (e) => {
            console.error('WebSocket error:', e);
        };
    } catch (e) {
        console.error('Connection error:', e);
        statusEl.textContent = 'Disconnected';
        statusEl.className = 'status-disconnected';
        setTimeout(connectWebSocket, 2000);
    }
}

function setupControls() {
    canvas.addEventListener('mousedown', (e) => {
        controls.isDragging = true;
        controls.lastX = e.clientX;
        controls.lastY = e.clientY;
    });
    
    canvas.addEventListener('mousemove', (e) => {
        if (!controls.isDragging) return;
        
        const dx = e.clientX - controls.lastX;
        const dy = e.clientY - controls.lastY;
        
        controls.lastX = e.clientX;
        controls.lastY = e.clientY;
        
        if (e.shiftKey) {
            controls.panX -= dx * 0.2;
            controls.panY += dy * 0.2;
        } else {
            controls.yaw -= dx * 0.005;
            controls.pitch -= dy * 0.005;
            controls.pitch = Math.max(-Math.PI / 2 + 0.1, Math.min(Math.PI / 2 - 0.1, controls.pitch));
        }
    });
    
    canvas.addEventListener('mouseup', () => {
        controls.isDragging = false;
    });
    
    canvas.addEventListener('mouseleave', () => {
        controls.isDragging = false;
    });
    
    canvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        controls.distance += e.deltaY * 0.1;
        controls.distance = Math.max(50, Math.min(500, controls.distance));
    }, { passive: false });
    
    const keys = {};
    window.addEventListener('keydown', (e) => { keys[e.key.toLowerCase()] = true; });
    window.addEventListener('keyup', (e) => { keys[e.key.toLowerCase()] = false; });
    
    setInterval(() => {
        const speed = 1;
        if (keys['w']) controls.panY += speed;
        if (keys['s']) controls.panY -= speed;
        if (keys['a']) controls.panX -= speed;
        if (keys['d']) controls.panX += speed;
    }, 16);
}

let lastCollisionRead = 0;

function frame() {
    frameCount++;
    const now = performance.now();
    
    if (now - lastFpsTime >= 1000) {
        document.getElementById('fps').textContent = frameCount;
        frameCount = 0;
        lastFpsTime = now;
    }
    
    updateCamera();
    updateUniforms();
    updateDroneBuffers();
    updateTrajectoryBuffers();
    runComputePass();
    render();
    
    if (now - lastCollisionRead > 150 && !isReadingCollisions) {
        readCollisionResults();
        lastCollisionRead = now;
    }
    
    requestAnimationFrame(frame);
}

async function main() {
    try {
        await initWebGPU();
        createBuffers();
        createDroneGeometry();
        createWarehouse();
        await createPipelines();
        setupControls();
        connectWebSocket();
        frame();
    } catch (e) {
        console.error('Init error:', e);
        alert('Failed to initialize WebGPU: ' + e.message);
    }
}

main();
