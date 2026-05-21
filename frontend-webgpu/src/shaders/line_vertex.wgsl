struct Uniforms {
    viewProj: mat4x4f,
    warehouseSize: vec3f,
    pad: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct LineVertexInput {
    @location(0) position: vec3f,
    @location(1) color: vec3f,
};

struct LineVertexOutput {
    @builtin(position) position: vec4f,
    @location(0) color: vec3f,
};

@vertex
fn vs_line(input: LineVertexInput) -> LineVertexOutput {
    var output: LineVertexOutput;
    output.position = uniforms.viewProj * vec4f(input.position, 1.0);
    output.color = input.color;
    return output;
}

@fragment
fn fs_line(input: LineVertexOutput) -> @location(0) vec4f {
    return vec4f(input.color, 0.8);
}
