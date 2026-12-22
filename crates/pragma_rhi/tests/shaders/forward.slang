// Test shader: a skinned forward pass with object ids, reduced from pragma.component-renderer.
struct View { column_major float4x4 view_proj; float exposure; };
[[vk::binding(0, 0)]] ConstantBuffer<View> view;
struct Material { float4 base_color; float4 params; };
[[vk::binding(0, 1)]] ConstantBuffer<Material> material;
[[vk::binding(1, 1)]] Texture2D<float4> albedo;
[[vk::binding(2, 1)]] SamplerState albedo_sampler;
struct Record { column_major float4x4 m; };
[[vk::binding(0, 2)]] StructuredBuffer<Record> records;

struct VertexOut
{
    float4 clip : SV_Position;
    [[vk::location(0)]] float3 position;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float2 uv;
    [[vk::location(3)]] nointerpolation uint object;
};

float4x4 skin(uint base, uint4 joints, float4 weights)
{
    return records[base + joints.x].m * weights.x + records[base + joints.y].m * weights.y
        + records[base + joints.z].m * weights.z + records[base + joints.w].m * weights.w;
}

float3 direction(float2 e)
{
    float z = 1 - abs(e.x) - abs(e.y);
    float2 xy = z < 0 ? (1 - abs(e.yx)) * select(e >= 0, float2(1), float2(-1)) : e;
    return normalize(float3(xy, z));
}

[shader("vertex")]
VertexOut vs_skin(
    uint instance : SV_VulkanInstanceID,
    [[vk::location(0)]] float4 position,
    [[vk::location(1)]] float2 normal,
    [[vk::location(2)]] float2 uv,
    [[vk::location(3)]] uint4 joints,
    [[vk::location(4)]] float4 weights)
{
    // The second record of an instance carries the object id and the first joint.
    float4x4 extra = records[2 * instance + 1].m;
    float4x4 bones = skin(asuint(extra[1][3]), joints, weights);
    float4 world = mul(records[2 * instance].m, float4(mul(bones, float4(position.xyz, 1)).xyz, 1));
    VertexOut o;
    o.clip = mul(view.view_proj, float4(world.xyz, 1));
    o.position = world.xyz;
    o.normal = normalize(mul((float3x3)bones, direction(normal)));
    o.uv = uv;
    o.object = asuint(extra[0][3]);
    return o;
}

struct Targets
{
    [[vk::location(0)]] float4 color : SV_Target0;
    [[vk::location(1)]] uint object : SV_Target1;
};

[shader("fragment")]
Targets fs_ids(VertexOut i)
{
    float4 base = material.base_color * albedo.Sample(albedo_sampler, i.uv);
    Targets o;
    o.object = i.object;
    float3 n = normalize(i.normal);
    float3 v = normalize(float3(0, 0, 4) - i.position);
    float facing = max(dot(v, n), 0);
    float3 lit = lerp(float3(0.04), base.rgb, 0.3 + 0.6 * facing) + pow(1 - facing, 5) * material.params.x;
    o.color = float4(lit / max(view.exposure, 1e-20), 1);
    return o;
}
