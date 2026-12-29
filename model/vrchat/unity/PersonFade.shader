// Lashes, the shade around the eyes, thinning hair: see-through, from both sides.
Shader "3D Person Maker/Person Fade"
{
    Properties
    {
        _Color ("Color", Color) = (1,1,1,1)
        _MainTex ("Picture", 2D) = "white" {}
        _Glossiness ("Smoothness", Range(0,1)) = 0.1
    }
    SubShader
    {
        Tags { "RenderType"="Transparent" "Queue"="Transparent-100" "VRCFallback"="DoubleSidedFade" }
        Cull Off ZWrite Off
        CGPROGRAM
        #pragma surface surf Standard alpha:fade
        #pragma target 3.0
        sampler2D _MainTex; half4 _Color; half _Glossiness;
        struct Input { float2 uv_MainTex; float side : VFACE; };
        void surf (Input IN, inout SurfaceOutputStandard o)
        {
            half4 c = tex2D(_MainTex, IN.uv_MainTex) * _Color;
            o.Albedo = c.rgb; o.Alpha = c.a; o.Metallic = 0; o.Smoothness = _Glossiness; o.Normal = half3(0, 0, IN.side < 0 ? -1 : 1);
        }
        ENDCG
    }
}
