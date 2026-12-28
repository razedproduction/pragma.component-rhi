// Test shaders: one entry point per construct a provider refuses, compiled one by one. Never run.
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> output;
[[vk::binding(1, 0)]] SamplerState linear;

struct Push { uint value; };
[[vk::push_constant]] ConstantBuffer<Push> push;
[shader("compute")] [numthreads(1, 1, 1)]
void push_constant() { output[0] = push.value; }

[[vk::constant_id(0)]] const uint special = 1;
[shader("compute")] [numthreads(1, 1, 1)]
void specialization() { output[0] = special; }

[shader("compute")] [numthreads(1, 1, 1)]
void int64() { output[0] = uint((uint64_t(output[1]) * output[2]) >> 32); }

[shader("compute")] [numthreads(1, 1, 1)]
void int16() { output[0] = uint(uint16_t(output[1]) * uint16_t(3)); }

[shader("compute")] [numthreads(1, 1, 1)]
void float16() { output[0] = asuint(float(half(asfloat(output[1])) * half(3))); }

[shader("compute")] [numthreads(1, 1, 1)]
void float64() { output[0] = uint(double(output[1]) * 3.0lf); }

[shader("compute")] [numthreads(1, 1, 1)]
void subgroup() { output[0] = WaveActiveSum(output[1]); }

[[vk::binding(2, 0)]] Texture2D<float4> textures[4];
[shader("compute")] [numthreads(1, 1, 1)]
void descriptor_array() { output[0] = asuint(textures[output[1] & 3].Load(int3(0)).x); }

[[vk::binding(3, 0)]] Texture2D<float4> unbounded[];
[shader("compute")] [numthreads(1, 1, 1)]
void unbounded_array() { output[0] = asuint(unbounded[output[1]].Load(int3(0)).x); }

struct Address { uint* pointer; };
[[vk::binding(4, 0)]] ConstantBuffer<Address> address;
[shader("compute")] [numthreads(1, 1, 1)]
void physical_pointer() { output[0] = *address.pointer; }

[[vk::binding(5, 0)]] RWTexture2D<float4> formatless;
[shader("compute")] [numthreads(1, 1, 1)]
void formatless_image() { formatless[uint2(0)] = float4(output[1]); }

[[vk::binding(6, 0)]] Texture2DMSArray<float4> samples;
[shader("compute")] [numthreads(1, 1, 1)]
void multisampled() { uint w, h, n, s; samples.GetDimensions(w, h, n, s); output[0] = s; }

[[vk::binding(7, 0)]] Texture1D<float4> line;
[shader("compute")] [numthreads(1, 1, 1)]
void one_dimensional() { output[0] = asuint(line.SampleLevel(linear, 0.5, 0).x); }

[[vk::binding(8, 0)]] [vk::image_format("rgba8")] _Texture<float4, __ShapeCube, 1, 0, 0, 1, 0, 0, 0> cubes;
[shader("compute")] [numthreads(1, 1, 1)]
void storage_cube_array() { uint w, h, n; cubes.GetDimensions(w, h, n); output[0] = w; }

[[vk::binding(9, 0)]] [vk::image_format("r32ui")] RWTexture2D<uint> atomics;
[shader("compute")] [numthreads(1, 1, 1)]
void image_atomic() { uint old; InterlockedAdd(atomics[uint2(0)], 1, old); output[0] = old; }

[shader("vertex")]
float4 draw_parameters(uint i : SV_InstanceID, uint v : SV_VertexID) : SV_Position { return float4(i, v, 0, 1); }

[shader("vertex")]
float4 vertex_write(uint v : SV_VulkanVertexID) : SV_Position { output[v] = v; return float4(0); }

[shader("compute")] [numthreads(1, 1, 1)]
void loop_exit()
{
    for (uint i = 0; i < output[1]; i++)
    {
        if (output[i] == 0)
            continue;
        output[0] += output[i];
    }
}

[shader("fragment")] [earlydepthstencil]
float4 early_tests() : SV_Target { return float4(0); }
