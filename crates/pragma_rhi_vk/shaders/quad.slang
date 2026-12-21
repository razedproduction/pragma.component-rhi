struct Quad { float4 position : SV_Position; float2 uv : TEXCOORD0; nointerpolation uint instance : TEXCOORD1; };
[shader("vertex")]
Quad quadVS(float2 p : POSITION, float2 uv : TEXCOORD0, uint i : SV_InstanceID) {
    float2 offset = float2(float(i)*0.5-0.25, float(i)*0.25-0.125);
    return { float4(p + offset, 0, 1), uv, i };
}
[[vk::binding(0)]] Texture2D<float4> checker;
[[vk::binding(1)]] SamplerState pointSampler;
[[vk::binding(2)]] SamplerState linearSampler;
[shader("fragment")]
float4 quadPS(Quad v) : SV_Target {
    float4 a = checker.Sample(pointSampler, v.uv);
    float4 b = checker.Sample(linearSampler, v.uv);
    return v.instance == 0 ? a : b;
}
