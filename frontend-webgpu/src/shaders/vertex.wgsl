struct Uniforms {
    viewProj: mat4x4f,
    warehouseSize: vec3f,
    pad: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct VertexInput {
    @location(0) position: vec3f,
    @location(1) color: vec3f,
    @builtin(vertex_index) vertexIndex: u32,
};

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) color: vec3f,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.position = uniforms.viewProj * vec4f(input.position, 1.0);
    output.color = input.color;
    return output;
}

struct DroneVertexInput {
    @location(0) position: vec3f,
    @location(1) color: vec3f,
};

struct DroneInstanceInput {
    @location(2) offset: vec3f,
    @location(3) instanceColor: vec3f,
    @location(4) scale: f32,
};

struct DroneVertexOutput {
    @builtin(position) position: vec4f,
    @location(0) color: vec3f,
};

@vertex
fn vs_drone(vert: DroneVertexInput, inst: DroneInstanceInput) -> DroneVertexOutput {
    var output: DroneVertexOutput;
    let scaledPos = vert.position * inst.scale + inst.offset;
    output.position = uniforms.viewProj * vec4f(scaledPos, 1.0);
    output.color = inst.instanceColor;
    return output;
}
