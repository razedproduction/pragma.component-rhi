struct Transform { column_major float4x4 matrixValue; float4 scale; };
[[vk::push_constant]] ConstantBuffer<Transform> fixture;
struct ColorOut { float4 position : SV_Position; float4 color : COLOR0; };
[shader("vertex")]
ColorOut colorVS(float3 p : POSITION, float4 c : COLOR0) {
    // Undo the fixture rotation before applying the host matrix and scale.
    float4 rotated = float4(p.y, -p.x, p.z, 1);
    return { mul(fixture.matrixValue, rotated) * fixture.scale, c };
}
[shader("fragment")]
float4 colorPS(ColorOut v) : SV_Target { return v.color; }
