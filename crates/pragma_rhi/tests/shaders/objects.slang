// Test shader: the object benchmark's forward pass (tests/object_cost.rs). One object's data
// comes from a uniform range (vs_uniform) or from instance-rate vertex attributes (vs_instance).
struct Frame { column_major float4x4 view_proj; float4 light; };
[[vk::binding(0, 0)]] ConstantBuffer<Frame> frame;
struct Material { float4 base_color; float4 params; };
[[vk::binding(0, 1)]] ConstantBuffer<Material> material;
[[vk::binding(1, 1)]] Texture2D<float4> albedo;
[[vk::binding(2, 1)]] SamplerState albedo_sampler;
// The rows of an affine transform, then a tint.
struct Object { float4 row0; float4 row1; float4 row2; float4 tint; };
[[vk::binding(0, 2)]] ConstantBuffer<Object> object;

struct VertexIn
{
    [[vk::location(0)]] float3 position;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float4 tangent;
    [[vk::location(3)]] float2 uv;
};

struct VertexOut
{
    float4 clip : SV_Position;
    [[vk::location(0)]] float3 normal;
    [[vk::location(1)]] float4 tangent;
    [[vk::location(2)]] float2 uv;
    [[vk::location(3)]] float4 tint;
};

VertexOut transform(VertexIn v, Object o)
{
    float4 local = float4(v.position, 1);
    float3 world = float3(dot(o.row0, local), dot(o.row1, local), dot(o.row2, local));
    VertexOut r;
    r.clip = mul(frame.view_proj, float4(world, 1));
    r.normal = float3(dot(o.row0.xyz, v.normal), dot(o.row1.xyz, v.normal), dot(o.row2.xyz, v.normal));
    float3 t = v.tangent.xyz;
    r.tangent = float4(dot(o.row0.xyz, t), dot(o.row1.xyz, t), dot(o.row2.xyz, t), v.tangent.w);
    r.uv = v.uv;
    r.tint = o.tint;
    return r;
}

[shader("vertex")]
VertexOut vs_uniform(VertexIn v)
{
    return transform(v, object);
}

[shader("vertex")]
VertexOut vs_instance(
    VertexIn v,
    [[vk::location(4)]] float4 row0,
    [[vk::location(5)]] float4 row1,
    [[vk::location(6)]] float4 row2,
    [[vk::location(7)]] float4 tint)
{
    Object o;
    o.row0 = row0;
    o.row1 = row1;
    o.row2 = row2;
    o.tint = tint;
    return transform(v, o);
}

[shader("fragment")]
float4 fs_lit(VertexOut i) : SV_Target0
{
    float4 base = material.base_color * i.tint * albedo.Sample(albedo_sampler, i.uv);
    float light = saturate(dot(normalize(i.normal), frame.light.xyz));
    return float4(base.rgb * (frame.light.w + light), 1);
}

[shader("fragment")]
float4 fs_bump(VertexOut i) : SV_Target0
{
    float4 texel = albedo.Sample(albedo_sampler, i.uv);
    float3 n = normalize(i.normal);
    float3 t = normalize(i.tangent.xyz);
    float3 b = cross(n, t) * i.tangent.w;
    float3 bent = normalize(n + material.params.x * ((texel.r - 0.5) * t + (texel.g - 0.5) * b));
    float light = saturate(dot(bent, frame.light.xyz));
    float4 base = material.base_color * i.tint * texel;
    return float4(base.rgb * (frame.light.w + light) + material.params.y * pow(light, 8), 1);
}
