// The twin of color.slang's colorVS with the transform in a uniform buffer instead of push
// constants, which the facade does not offer. colorVS and the closed profile stay the oracle.
// Reviewed for V5b part B (DECISIONS #59).
struct Transform { column_major float4x4 matrixValue; float4 scale; };
[[vk::binding(0, 0)]] ConstantBuffer<Transform> fixture;
struct ColorOut { float4 position : SV_Position; float4 color : COLOR0; };
[shader("vertex")]
ColorOut colorUniformVS(float3 p : POSITION, float4 c : COLOR0) {
    // Undo the fixture rotation before applying the host matrix and scale.
    float4 rotated = float4(p.y, -p.x, p.z, 1);
    return { mul(fixture.matrixValue, rotated) * fixture.scale, c };
}
